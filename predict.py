from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import tensorflow as tf

from data import add_time_features, clean_dataframe_columns, load_dataset


def _to_string_series(s: pd.Series) -> pd.Series:
    """
    Convert pandas Series to string safely for TensorFlow string inputs.
    """
    return s.fillna("").astype(str)


def _make_features(
    df: pd.DataFrame,
    text_col: str,
    cat_cols: list[str],
    num_cols: list[str],
) -> Dict[str, np.ndarray]:
    """
    Convert dataframe into the exact feature dictionary format
    expected by the trained Keras model.
    """
    feats: Dict[str, np.ndarray] = {}

    # Text feature -> force unicode string dtype
    feats[text_col] = _to_string_series(df[text_col]).to_numpy(dtype=str).reshape(-1, 1)

    # Categorical features -> force unicode string dtype
    for c in cat_cols:
        feats[c] = _to_string_series(df[c]).to_numpy(dtype=str).reshape(-1, 1)

    # Numeric features -> force float32 dtype
    for c in num_cols:
        feats[c] = (
            pd.to_numeric(df[c], errors="coerce")
            .fillna(0.0)
            .astype("float32")
            .to_numpy()
            .reshape(-1, 1)
        )

    return feats


def main() -> None:
    """
    Load trained model, prepare inference dataset, generate CSAT predictions,
    and save prediction results to CSV.
    """
    # -----------------------------------------------------
    # Command-line arguments
    # -----------------------------------------------------
    ap = argparse.ArgumentParser(description="Run CSAT predictions on input CSV")
    ap.add_argument(
        "--model_dir",
        type=str,
        default="artifacts/best_model.keras",
        help="Path to trained Keras model file",
    )
    ap.add_argument(
        "--csv",
        type=str,
        default="data/eCommerce_Customer_support_data.csv",
        help="Path to input CSV file",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="predictions.csv",
        help="Path to output predictions CSV",
    )
    args = ap.parse_args()

    # -----------------------------------------------------
    # Validate model path
    # -----------------------------------------------------
    model_path = Path(args.model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # -----------------------------------------------------
    # Load trained model
    # -----------------------------------------------------
    model = tf.keras.models.load_model(model_path, compile=False)

    # -----------------------------------------------------
    # Load feature metadata
    # -----------------------------------------------------
    feature_info_path = Path("artifacts/feature_info.json")
    if not feature_info_path.exists():
        raise FileNotFoundError("artifacts/feature_info.json not found. Run train.py first.")

    meta = json.loads(feature_info_path.read_text(encoding="utf-8"))

    text_col = meta["text_col"]
    cat_cols = meta["categorical_cols"]
    num_cols = meta["numeric_cols"]
    classes = meta.get("classes", [1, 2, 3, 4, 5])

    # -----------------------------------------------------
    # Load input CSV
    # -----------------------------------------------------
    df = load_dataset(Path(args.csv))

    # Keep original unique id before time feature engineering
    if "Unique id" in df.columns:
        unique_ids = df["Unique id"].reset_index(drop=True).to_numpy()
    else:
        unique_ids = np.arange(len(df))

    # -----------------------------------------------------
    # Clean text and categorical columns like training
    # -----------------------------------------------------
    df = clean_dataframe_columns(
        df,
        text_col=text_col,
        categorical_cols=tuple(cat_cols),
    )

    # -----------------------------------------------------
    # Add engineered time-based features like training
    # -----------------------------------------------------
    df = add_time_features(
        df,
        (
            "order_date_time",
            "Issue_reported at",
            "issue_responded",
            "Survey_response_Date",
        ),
    )

    # -----------------------------------------------------
    # Ensure all expected columns exist
    # -----------------------------------------------------
    if text_col not in df.columns:
        df[text_col] = ""

    for c in cat_cols:
        if c not in df.columns:
            df[c] = ""

    for c in num_cols:
        if c not in df.columns:
            df[c] = 0.0

    df = df.reset_index(drop=True)

    # -----------------------------------------------------
    # Build model input features
    # -----------------------------------------------------
    x = _make_features(df, text_col, cat_cols, num_cols)

    # Optional debug check
    print("Feature dtypes:")
    for k, v in x.items():
        print(k, v.dtype, v.shape)

    # -----------------------------------------------------
    # Build TensorFlow dataset for inference
    # This avoids invalid dtype=object issues in direct predict(x)
    # -----------------------------------------------------
    ds = tf.data.Dataset.from_tensor_slices(x).batch(512)

    # -----------------------------------------------------
    # Predict
    # -----------------------------------------------------
    probs = model.predict(ds, verbose=0)

    # Validate prediction shape
    if probs.ndim != 2 or probs.shape[1] != 5:
        raise ValueError(f"Expected probs shape (N, 5), got {probs.shape}")

    # -----------------------------------------------------
    # Decode predicted class using metadata
    # -----------------------------------------------------
    pred_idx = probs.argmax(axis=1)
    pred_csat = np.array([classes[i] for i in pred_idx])

    print("len(df):", len(df))
    print("len(pred_csat):", len(pred_csat))
    print("probs.shape:", probs.shape)

    # -----------------------------------------------------
    # Build output dataframe
    # -----------------------------------------------------
    out_df = pd.DataFrame(
        {
            "Unique id": unique_ids[: len(pred_csat)],
            "predicted_csat": pred_csat,
            "p1": probs[:, 0],
            "p2": probs[:, 1],
            "p3": probs[:, 2],
            "p4": probs[:, 3],
            "p5": probs[:, 4],
        }
    )

    # -----------------------------------------------------
    # Save predictions
    # -----------------------------------------------------
    out_df.to_csv(args.out, index=False)

    print(f"Wrote predictions to: {args.out}")


if __name__ == "__main__":
    main()