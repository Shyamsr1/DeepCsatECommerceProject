from __future__ import annotations

# Standard library imports
import json                    # Used to save configuration and results in JSON format
import re                      # Regular expressions used for text cleaning
from dataclasses import asdict # Converts dataclass objects (Config) to dictionary
from pathlib import Path       # OS-independent file path handling
from typing import Dict, Tuple # Type hints for dictionaries and tuples

# Third-party libraries
import numpy as np
import pandas as pd


# ------------------------------------------------------------
# TEXT CLEANING UTILITIES
# ------------------------------------------------------------

def clean_text_value(x) -> str:
    """
    Convert any value to safe UTF-8 text.

    Purpose:
    - Removes problematic characters that may break
      TensorFlow TextVectorization / StringLookup layers.
    - Ensures model artifacts load correctly across systems.

    Steps performed:
    1. Handle missing values
    2. Convert value to string
    3. Remove invalid UTF-8 characters
    4. Remove null bytes
    5. Normalize whitespace
    """

    # If value is NaN / missing return empty string
    if pd.isna(x):
        return ""

    # Convert value to string
    x = str(x)

    # Safe UTF-8 cleanup
    # Removes characters that cannot be encoded properly
    x = x.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")

    # Remove null byte characters that sometimes appear in CSVs
    x = x.replace("\x00", " ")

    # Replace multiple spaces with a single space
    x = re.sub(r"\s+", " ", x)

    # Remove leading/trailing spaces
    return x.strip()


def clean_dataframe_columns(
    df: pd.DataFrame,
    *,
    text_col: str,
    categorical_cols: tuple[str, ...],
) -> pd.DataFrame:
    """
    Clean text and categorical columns in a dataframe.

    Why this is needed:
    - TensorFlow preprocessing layers (TextVectorization, StringLookup)
      store vocabulary internally.
    - If bad characters exist in the data, model reload can fail.
    - This cleaning ensures safe model saving/loading.

    Parameters
    ----------
    df : DataFrame
        Input dataset
    text_col : str
        Column containing customer remarks or textual content
    categorical_cols : tuple
        List of categorical feature columns

    Returns
    -------
    Cleaned DataFrame
    """

    # Create a copy to avoid modifying the original dataset
    out = df.copy()

    # Clean the text column if it exists
    if text_col in out.columns:
        out[text_col] = out[text_col].apply(clean_text_value)

    # Clean all categorical columns
    for c in categorical_cols:
        if c in out.columns:
            out[c] = out[c].apply(clean_text_value)

    return out


# ------------------------------------------------------------
# DATETIME FEATURE ENGINEERING
# ------------------------------------------------------------

def _safe_to_datetime(s: pd.Series) -> pd.Series:
    """
    Safely convert a pandas Series to datetime.

    Handles:
    - mixed formats
    - missing values
    - invalid values

    Invalid dates become NaT instead of crashing the program.
    """

    return pd.to_datetime(
        s,
        format="%d/%m/%Y %H:%M",   # Expected format in dataset
        errors="coerce"            # Invalid values become NaT
    )


def add_time_features(df: pd.DataFrame, datetime_cols: tuple[str, ...]) -> pd.DataFrame:
    """
    Perform datetime feature engineering.

    For each datetime column we extract:
    - year
    - month
    - day
    - day of week
    - hour

    Also creates useful time difference features such as:
    - issue response time
    - survey response delay
    - issue reporting delay after order
    """

    out = df.copy()

    # --------------------------------------------------------
    # Convert columns to datetime
    # --------------------------------------------------------

    for c in datetime_cols:
        if c in out.columns:
            out[c] = _safe_to_datetime(out[c])

    # --------------------------------------------------------
    # Extract datetime components
    # --------------------------------------------------------

    for c in datetime_cols:
        if c not in out.columns:
            continue

        out[f"{c}__year"] = out[c].dt.year.astype("float32")
        out[f"{c}__month"] = out[c].dt.month.astype("float32")
        out[f"{c}__day"] = out[c].dt.day.astype("float32")
        out[f"{c}__dow"] = out[c].dt.dayofweek.astype("float32")
        out[f"{c}__hour"] = out[c].dt.hour.astype("float32")

    # --------------------------------------------------------
    # Create time difference features (in minutes)
    # --------------------------------------------------------

    # Issue response time
    if "issue_responded" in out.columns and "Issue_reported at" in out.columns:
        delta = (
            out["issue_responded"] - out["Issue_reported at"]
        ).dt.total_seconds() / 60.0

        out["delta_issue_response_min"] = delta.astype("float32")

    # Survey response delay
    if "Survey_response_Date" in out.columns and "issue_responded" in out.columns:
        delta = (
            out["Survey_response_Date"] - out["issue_responded"]
        ).dt.total_seconds() / 60.0

        out["delta_survey_after_response_min"] = delta.astype("float32")

    # Time between order and issue reported
    if "Issue_reported at" in out.columns and "order_date_time" in out.columns:
        delta = (
            out["Issue_reported at"] - out["order_date_time"]
        ).dt.total_seconds() / 60.0

        out["delta_issue_after_order_min"] = delta.astype("float32")

    # --------------------------------------------------------
    # Remove original datetime columns
    # (We only keep engineered features)
    # --------------------------------------------------------

    for c in datetime_cols:
        if c in out.columns:
            out = out.drop(columns=[c])

    return out


# ------------------------------------------------------------
# DATA LOADING
# ------------------------------------------------------------

def load_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Load dataset safely with UTF-8 encoding.

    encoding_errors="ignore" prevents crashes when
    unexpected characters exist in the dataset.
    """

    df = pd.read_csv(
        csv_path,
        encoding="utf-8",
        encoding_errors="ignore",
    )

    return df


# ------------------------------------------------------------
# TRAIN / VALIDATION / TEST SPLIT
# ------------------------------------------------------------

def train_val_test_split(
    df: pd.DataFrame,
    target_col: str,
    seed: int,
    test_size: float,
    val_size: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into training, validation, and test sets.

    Steps:
    1. Shuffle dataset
    2. Split test set
    3. Split validation from training data
    4. Remove rows with missing target values
    """

    # Create reproducible random generator
    rng = np.random.default_rng(seed)

    # Shuffle row indices
    idx = np.arange(len(df))
    rng.shuffle(idx)

    n = len(df)

    # Determine test set size
    n_test = int(n * test_size)

    test_idx = idx[:n_test]
    train_idx = idx[n_test:]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Create validation set from training data
    n_train = len(train_df)
    n_val = int(n_train * val_size)

    val_df = train_df.iloc[:n_val].reset_index(drop=True)
    train_df = train_df.iloc[n_val:].reset_index(drop=True)

    # Remove rows where target label is missing
    train_df = train_df.dropna(subset=[target_col]).reset_index(drop=True)
    val_df = val_df.dropna(subset=[target_col]).reset_index(drop=True)
    test_df = test_df.dropna(subset=[target_col]).reset_index(drop=True)

    return train_df, val_df, test_df


# ------------------------------------------------------------
# JSON SAVING UTILITIES
# ------------------------------------------------------------

def save_json(path: Path, obj: Dict) -> None:
    """
    Save dictionary as JSON file.

    Used for:
    - model evaluation reports
    - confusion matrix
    - training history
    """

    # Ensure directory exists
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save JSON with UTF-8 encoding
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_config(path, cfg):
    """
    Save configuration dataclass as JSON.

    Converts Path objects to string so JSON can store them.
    """

    # Convert dataclass → dictionary
    cfg_dict = asdict(cfg)

    # Convert Path objects to string
    cfg_dict = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in cfg_dict.items()
    }

    # Save configuration file
    save_json(path, cfg_dict)