from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from config import Config
from data import add_time_features, clean_dataframe_columns, load_dataset


ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "best_model.keras"   # can also switch to model_saved.keras if needed
META_PATH = ARTIFACTS_DIR / "feature_info.json"
DATA_PATH = Path("data/eCommerce_Customer_support_data.csv")


# =========================================================
# Helpers
# =========================================================

def _to_string_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str)


def _make_features(
    df: pd.DataFrame,
    *,
    text_col: str,
    categorical_cols: tuple[str, ...],
    numeric_cols: tuple[str, ...],
) -> Dict[str, np.ndarray]:
    feats: Dict[str, np.ndarray] = {}

    feats[text_col] = _to_string_series(df[text_col]).to_numpy().reshape(-1, 1)

    for c in categorical_cols:
        feats[c] = _to_string_series(df[c]).to_numpy().reshape(-1, 1)

    for c in numeric_cols:
        feats[c] = (
            pd.to_numeric(df[c], errors="coerce")
            .fillna(0.0)
            .astype("float32")
            .to_numpy()
            .reshape(-1, 1)
        )

    return feats


def make_tf_dataset(
    df: pd.DataFrame,
    *,
    text_col: str,
    categorical_cols: tuple[str, ...],
    numeric_cols: tuple[str, ...],
    target_col: str,
    batch_size: int,
    seed: int,
    is_training: bool,
) -> tf.data.Dataset:
    y = df[target_col].astype(int).to_numpy() - 1  # 1..5 -> 0..4

    x = _make_features(
        df,
        text_col=text_col,
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
    )

    ds = tf.data.Dataset.from_tensor_slices((x, y))

    if is_training:
        ds = ds.shuffle(
            buffer_size=min(20000, len(df)),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def stratified_train_val_test_split(
    df: pd.DataFrame,
    *,
    target_col: str,
    test_size: float,
    val_size: float,
    seed: int,
):
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[target_col],
    )

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        random_state=seed,
        stratify=train_val_df[target_col],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def print_class_distribution(df: pd.DataFrame, target_col: str, title: str) -> None:
    print(f"\n{title}")
    print(df[target_col].value_counts(dropna=False).sort_index())


def load_model_and_meta():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, meta


# =========================================================
# Main
# =========================================================

def main():
    cfg = Config()

    print("=" * 90)
    print("DeepCSAT test_v2 started")
    print("=" * 90)

    print(f"MODEL_PATH : {MODEL_PATH.resolve()}")
    print(f"META_PATH  : {META_PATH.resolve()}")
    print(f"DATA_PATH  : {DATA_PATH.resolve()}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not META_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {META_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    model, meta = load_model_and_meta()

    print("\nLoaded feature_info.json:")
    print(json.dumps(meta, indent=2))

    # -----------------------------------------------------
    # Load dataset exactly like train.py
    # -----------------------------------------------------
    df = load_dataset(cfg.data_path)

    df = clean_dataframe_columns(
        df,
        text_col=cfg.text_col,
        categorical_cols=cfg.categorical_cols,
    )

    df = add_time_features(df, cfg.datetime_cols)

    # -----------------------------------------------------
    # Clean and validate target
    # -----------------------------------------------------
    df[cfg.target_col] = pd.to_numeric(df[cfg.target_col], errors="coerce")
    df = df[df[cfg.target_col].isin([1, 2, 3, 4, 5])].copy()
    df[cfg.target_col] = df[cfg.target_col].astype(int)

    print_class_distribution(df, cfg.target_col, "Class distribution in full dataset:")

    # -----------------------------------------------------
    # Build numeric columns exactly like train.py
    # -----------------------------------------------------
    engineered_numeric = [
        c for c in df.columns
        if any(c.endswith(suf) for suf in ("__year", "__month", "__day", "__dow", "__hour"))
    ] + [c for c in df.columns if c.startswith("delta_")]

    numeric_cols = list(cfg.numeric_cols)
    for c in engineered_numeric:
        if c not in numeric_cols and c != cfg.target_col:
            numeric_cols.append(c)

    numeric_cols = tuple(numeric_cols)

    needed = set([cfg.text_col, cfg.target_col]) | set(cfg.categorical_cols) | set(numeric_cols)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset after preprocessing: {missing}")

    # -----------------------------------------------------
    # Recreate same stratified split as train.py
    # -----------------------------------------------------
    train_df, val_df, test_df = stratified_train_val_test_split(
        df,
        target_col=cfg.target_col,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        seed=cfg.seed,
    )

    print_class_distribution(train_df, cfg.target_col, "Class distribution in train split:")
    print_class_distribution(val_df, cfg.target_col, "Class distribution in validation split:")
    print_class_distribution(test_df, cfg.target_col, "Class distribution in test split:")

    # -----------------------------------------------------
    # Build TEST dataset using exact pipeline
    # -----------------------------------------------------
    test_ds = make_tf_dataset(
        test_df,
        text_col=cfg.text_col,
        categorical_cols=cfg.categorical_cols,
        numeric_cols=numeric_cols,
        target_col=cfg.target_col,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        is_training=False,
    )

    # -----------------------------------------------------
    # Predict on full test set
    # -----------------------------------------------------
    probs = model.predict(test_ds, verbose=0)
    pred_idx = np.argmax(probs, axis=1)
    pred_class = pred_idx + 1
    actual_class = test_df[cfg.target_col].astype(int).to_numpy()

    # -----------------------------------------------------
    # Summary outputs
    # -----------------------------------------------------
    print("\nPredicted class counts on recreated test split:")
    print(pd.Series(pred_class).value_counts().sort_index())

    print("\nActual vs Predicted crosstab:")
    print(pd.crosstab(
        pd.Series(actual_class, name="Actual"),
        pd.Series(pred_class, name="Predicted")
    ))

    unique_preds = sorted(pd.Series(pred_class).unique().tolist())
    print(f"\nUnique predicted classes found: {unique_preds}")

    # -----------------------------------------------------
    # Save detailed prediction file
    # -----------------------------------------------------
    results_df = test_df.copy().reset_index(drop=True)
    results_df["predicted_csat"] = pred_class
    results_df["p1"] = probs[:, 0]
    results_df["p2"] = probs[:, 1]
    results_df["p3"] = probs[:, 2]
    results_df["p4"] = probs[:, 3]
    results_df["p5"] = probs[:, 4]

    output_path = Path("test_results_v2.csv")
    results_df.to_csv(output_path, index=False)
    print(f"\nSaved detailed results to: {output_path.resolve()}")

    # -----------------------------------------------------
    # Show first few rows for inspection
    # -----------------------------------------------------
    cols_to_show = [cfg.target_col, "predicted_csat", "p1", "p2", "p3", "p4", "p5"]
    print("\nFirst 15 prediction rows:")
    print(results_df[cols_to_show].head(15))

    if len(unique_preds) == 1:
        print("\nWARNING: Recreated test pipeline still predicts only one class.")
        print("This now strongly suggests either:")
        print("1. wrong model artifact loaded")
        print("2. training/evaluation artifact mismatch")
        print("3. the model truly collapsed after save/load")
    else:
        print("\nGood sign: model predicts multiple classes on recreated test split.")


if __name__ == "__main__":
    main()