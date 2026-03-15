from __future__ import annotations

# =========================================================
# DeepCSAT - Multiclass Training Script
# =========================================================

import os
import sys
from pathlib import Path
from typing import Dict

# ---------------------------------------------------------
# Force UTF-8 so model artifacts and console output are safe
# ---------------------------------------------------------
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------------------------------
# Project imports
# ---------------------------------------------------------
from config import Config
from data import (
    add_time_features,
    clean_dataframe_columns,
    load_dataset,
    save_config,
    save_json,
)
from model import adapt_preprocessing, build_preprocessing_and_model


# =========================================================
# Helper functions
# =========================================================

def _to_string_series(s: pd.Series) -> pd.Series:
    """
    Convert a pandas series to string safely.
    Missing values become empty strings.
    """
    return s.fillna("").astype(str)


def _make_features(
    df: pd.DataFrame,
    *,
    text_col: str,
    categorical_cols: tuple[str, ...],
    numeric_cols: tuple[str, ...],
) -> Dict[str, np.ndarray]:
    """
    Convert dataframe columns into a dictionary of numpy arrays
    suitable for TensorFlow dictionary-input models.

    Output structure:
    {
        "Customer Remarks": array([...]).reshape(-1,1),
        "channel_name": array([...]).reshape(-1,1),
        ...
    }
    """
    feats: Dict[str, np.ndarray] = {}

    # Text feature
    feats[text_col] = _to_string_series(df[text_col]).to_numpy().reshape(-1, 1)

    # Categorical features
    for c in categorical_cols:
        feats[c] = _to_string_series(df[c]).to_numpy().reshape(-1, 1)

    # Numeric features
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
    """
    Build TensorFlow dataset.

    IMPORTANT:
    Raw CSAT labels in CSV are 1..5.
    For sparse categorical crossentropy, convert them to 0..4.
    """
    y = df[target_col].astype(int).to_numpy() - 1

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
    """
    Split dataframe into train / validation / test using stratification.

    Why stratify?
    - Keeps class balance similar across train/val/test.
    - Helps ensure classes 1..5 are present in all splits.
    """
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[target_col],
    )

    # Second split: train vs validation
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
    """
    Print class distribution for debugging / verification.
    """
    print(f"\n{title}")
    print(df[target_col].value_counts(dropna=False).sort_index())


def compute_balanced_class_weights(y_zero_based: np.ndarray) -> dict[int, float]:
    """
    Compute balanced class weights for labels 0..4.

    Example:
    class 0 -> weight
    class 1 -> weight
    ...
    """
    classes = np.unique(y_zero_based)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_zero_based,
    )
    return {int(c): float(w) for c, w in zip(classes, weights)}


def evaluate_and_save_reports(
    model: tf.keras.Model,
    test_df: pd.DataFrame,
    *,
    text_col: str,
    categorical_cols: tuple[str, ...],
    numeric_cols: tuple[str, ...],
    target_col: str,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> None:
    """
    Evaluate model on test set and save:
    - classification_report.json
    - confusion_matrix.json
    - classification_report.txt
    """
    test_ds = make_tf_dataset(
        test_df,
        text_col=text_col,
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
        target_col=target_col,
        batch_size=batch_size,
        seed=seed,
        is_training=False,
    )

    # Predict class probabilities
    probs = model.predict(test_ds, verbose=0)

    # Predicted indices 0..4
    y_pred_idx = np.argmax(probs, axis=1)

    # True indices 0..4
    y_true_idx = test_df[target_col].astype(int).to_numpy() - 1

    # Convert back to actual CSAT labels 1..5
    y_pred = y_pred_idx + 1
    y_true = y_true_idx + 1

    report = classification_report(y_true, y_pred, digits=4, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 4, 5]).tolist()

    save_json(out_dir / "classification_report.json", report)
    save_json(
        out_dir / "confusion_matrix.json",
        {"labels": [1, 2, 3, 4, 5], "matrix": cm},
    )

    txt_report = classification_report(y_true, y_pred, digits=4)
    (out_dir / "classification_report.txt").write_text(txt_report, encoding="utf-8")

    print("\nTest prediction class distribution:")
    print(pd.Series(y_pred).value_counts().sort_index())


# =========================================================
# Main training pipeline
# =========================================================

def main() -> None:
    """
    End-to-end training flow:
    1. Load data
    2. Clean text/categorical columns
    3. Add time-based engineered features
    4. Keep only valid CSAT labels 1..5
    5. Stratified split
    6. Build TF datasets
    7. Compute class weights
    8. Build and adapt preprocessing/model
    9. Train multiclass classifier
    10. Save model, metadata, history, and reports
    """
    cfg = Config()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 90)
    print("DeepCSAT multiclass training started")
    print("=" * 90)

    # -----------------------------------------------------
    # 1. Load dataset
    # -----------------------------------------------------
    df = load_dataset(cfg.data_path)

    print(f"\nLoaded dataset shape: {df.shape}")
    print(f"Dataset path: {cfg.data_path}")

    # -----------------------------------------------------
    # 2. Clean text + categorical columns
    # This helps avoid serialization/loading issues and
    # keeps text/categorical values consistent.
    # -----------------------------------------------------
    df = clean_dataframe_columns(
        df,
        text_col=cfg.text_col,
        categorical_cols=cfg.categorical_cols,
    )

    # -----------------------------------------------------
    # 3. Datetime feature engineering
    # Creates:
    # - year/month/day/hour features
    # - delta time features
    # Removes original datetime columns afterward.
    # -----------------------------------------------------
    df = add_time_features(df, cfg.datetime_cols)

    # -----------------------------------------------------
    # 4. Clean / validate target labels
    # Keep only CSAT labels 1,2,3,4,5
    # -----------------------------------------------------
    df[cfg.target_col] = pd.to_numeric(df[cfg.target_col], errors="coerce")
    df = df[df[cfg.target_col].isin([1, 2, 3, 4, 5])].copy()
    df[cfg.target_col] = df[cfg.target_col].astype(int)

    print("\nUnique target values after cleaning:")
    print(sorted(df[cfg.target_col].dropna().unique()))
    print_class_distribution(df, cfg.target_col, "Class distribution in full dataset:")

    # -----------------------------------------------------
    # 5. Build final numeric column list
    # Include original numeric columns + engineered numeric features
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

    # -----------------------------------------------------
    # 6. Ensure required columns exist after preprocessing
    # -----------------------------------------------------
    needed = set([cfg.text_col, cfg.target_col]) | set(cfg.categorical_cols) | set(numeric_cols)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV after preprocessing: {missing}")

    # -----------------------------------------------------
    # 7. Stratified split
    # -----------------------------------------------------
    train_df, val_df, test_df = stratified_train_val_test_split(
        df,
        target_col=cfg.target_col,
        test_size=cfg.test_size,
        val_size=cfg.val_size,
        seed=cfg.seed,
    )

    print_class_distribution(train_df, cfg.target_col, "Class distribution in train set:")
    print_class_distribution(val_df, cfg.target_col, "Class distribution in validation set:")
    print_class_distribution(test_df, cfg.target_col, "Class distribution in test set:")

    # -----------------------------------------------------
    # 8. Create TensorFlow datasets
    # -----------------------------------------------------
    train_ds = make_tf_dataset(
        train_df,
        text_col=cfg.text_col,
        categorical_cols=cfg.categorical_cols,
        numeric_cols=numeric_cols,
        target_col=cfg.target_col,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        is_training=True,
    )

    val_ds = make_tf_dataset(
        val_df,
        text_col=cfg.text_col,
        categorical_cols=cfg.categorical_cols,
        numeric_cols=numeric_cols,
        target_col=cfg.target_col,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        is_training=False,
    )

    # -----------------------------------------------------
    # 9. Class weights
    # Helps the model learn minority classes better.
    # -----------------------------------------------------
    y_train_zero_based = train_df[cfg.target_col].astype(int).to_numpy() - 1
    class_weight = compute_balanced_class_weights(y_train_zero_based)

    print("\nClass weights used for training:")
    print(class_weight)

    # -----------------------------------------------------
    # 10. Build 5-class model
    # IMPORTANT:
    # build_preprocessing_and_model() in model.py must use:
    # - Dense(5, activation='softmax')
    # - loss='sparse_categorical_crossentropy'
    # - metrics=['accuracy']
    # -----------------------------------------------------
    model, preprocess = build_preprocessing_and_model(
        text_col=cfg.text_col,
        categorical_cols=cfg.categorical_cols,
        numeric_cols=numeric_cols,
        max_tokens_text=cfg.max_tokens,
        text_seq_len=cfg.text_seq_len,
        cat_max_tokens=cfg.cat_max_tokens,
        text_embed_dim=cfg.text_embed_dim,
        cat_embed_dim=cfg.cat_embed_dim,
        hidden_units=cfg.hidden_units,
        dropout=cfg.dropout,
        learning_rate=cfg.learning_rate,
        num_classes=5,
    )

    # -----------------------------------------------------
    # 11. Adapt preprocessing layers only on train data
    # -----------------------------------------------------
    adapt_preprocessing(
        preprocess=preprocess,
        train_ds=train_ds,
        text_col=cfg.text_col,
        categorical_cols=cfg.categorical_cols,
        numeric_cols=numeric_cols,
    )

    # -----------------------------------------------------
    # 12. Training callbacks
    # -----------------------------------------------------
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(cfg.artifacts_dir / "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # -----------------------------------------------------
    # 13. Train multiclass model
    # -----------------------------------------------------
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=2,
    )

    # -----------------------------------------------------
    # 14. Save final model
    # -----------------------------------------------------
    model.save(cfg.artifacts_dir / "model_saved.keras")

    # -----------------------------------------------------
    # 15. Validation prediction distribution check
    # This confirms whether the model predicts multiple classes.
    # -----------------------------------------------------
    val_probs = model.predict(val_ds, verbose=0)
    val_pred_idx = np.argmax(val_probs, axis=1)
    val_pred_class = val_pred_idx + 1

    print("\nValidation predicted class distribution:")
    print(pd.Series(val_pred_class).value_counts().sort_index())

    # -----------------------------------------------------
    # 16. Save metadata for app/predict pipeline
    # -----------------------------------------------------
    feature_info = {
        "text_col": cfg.text_col,
        "categorical_cols": list(cfg.categorical_cols),
        "numeric_cols": list(numeric_cols),
        "target_col": cfg.target_col,
        "classes": [1, 2, 3, 4, 5],
        "label_mapping": {
            "raw_csat_to_model_index": {
                "1": 0,
                "2": 1,
                "3": 2,
                "4": 3,
                "5": 4,
            },
            "model_index_to_csat": {
                "0": 1,
                "1": 2,
                "2": 3,
                "3": 4,
                "4": 5,
            },
        },
    }

    save_config(cfg.artifacts_dir / "config.json", cfg)
    save_json(cfg.artifacts_dir / "feature_info.json", feature_info)

    # -----------------------------------------------------
    # 17. Save training history
    # -----------------------------------------------------
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    save_json(cfg.artifacts_dir / "train_history.json", hist)

    # -----------------------------------------------------
    # 18. Evaluate using best saved model
    # -----------------------------------------------------
    best_model = tf.keras.models.load_model(
        cfg.artifacts_dir / "best_model.keras",
        compile=False,
    )

    evaluate_and_save_reports(
        best_model,
        test_df,
        text_col=cfg.text_col,
        categorical_cols=cfg.categorical_cols,
        numeric_cols=numeric_cols,
        target_col=cfg.target_col,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        out_dir=cfg.artifacts_dir,
    )

    print("\nSaved artifacts to:", cfg.artifacts_dir.resolve())
    print("Best model :", (cfg.artifacts_dir / "best_model.keras").resolve())
    print("Final model:", (cfg.artifacts_dir / "model_saved.keras").resolve())
    print("Reports saved: classification_report.txt/json, confusion_matrix.json")
    print("\nDeepCSAT multiclass training completed successfully.")


if __name__ == "__main__":
    main()