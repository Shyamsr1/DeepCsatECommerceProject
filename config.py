from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    # Input dataset path
    data_path: Path = BASE_DIR / "data" / "eCommerce_Customer_support_data.csv"

    # Folder where trained model and reports will be stored
    artifacts_dir: Path = BASE_DIR / "artifacts"

    # EDA output folders
    eda_dir: Path = BASE_DIR / "outputs" / "eda"
    eda_charts_dir: Path = BASE_DIR / "outputs" / "eda" / "charts"

    # --------------------------------------------------------
    # Target column
    # --------------------------------------------------------

    # Column to predict
    target_col: str = "CSAT Score"

    # --------------------------------------------------------
    # Text feature column
    # --------------------------------------------------------

    # Free-text complaint / remark column
    text_col: str = "Customer Remarks"

    # --------------------------------------------------------
    # Datetime columns
    # --------------------------------------------------------

    # These columns will be converted into engineered time features
    datetime_cols: tuple[str, ...] = (
        "order_date_time",
        "Issue_reported at",
        "issue_responded",
        "Survey_response_Date",
    )

    # --------------------------------------------------------
    # Numeric columns
    # --------------------------------------------------------

    # Continuous numeric input features
    numeric_cols: tuple[str, ...] = (
        "Item_price",
        "connected_handling_time",
    )

    # --------------------------------------------------------
    # Categorical columns
    # --------------------------------------------------------

    # String/categorical columns used by StringLookup + Embedding
    categorical_cols: tuple[str, ...] = (
        "channel_name",
        "category",
        "Sub-category",
        "Customer_City",
        "Product_category",
        "Agent_name",
        "Supervisor",
        "Manager",
        "Tenure Bucket",
        "Agent Shift",
    )

    # --------------------------------------------------------
    # Training settings
    # --------------------------------------------------------

    # Random seed for reproducibility
    seed: int = 42

    # Fraction of full dataset used for test set
    test_size: float = 0.15

    # Fraction of training set used as validation set
    val_size: float = 0.15

    # Batch size for TensorFlow datasets
    batch_size: int = 512

    # Number of training epochs
    epochs: int = 10

    # Optimizer learning rate
    learning_rate: float = 1e-3

    # --------------------------------------------------------
    # Text preprocessing settings
    # --------------------------------------------------------

    # Maximum vocabulary size for TextVectorization
    max_tokens: int = 40000

    # Maximum token sequence length for text input
    text_seq_len: int = 120

    # --------------------------------------------------------
    # Categorical preprocessing settings
    # --------------------------------------------------------

    # Maximum vocabulary size for StringLookup layers
    cat_max_tokens: int = 50000

    # --------------------------------------------------------
    # Model architecture settings
    # --------------------------------------------------------

    # Embedding dimension for text tokens
    text_embed_dim: int = 64

    # Embedding dimension for categorical features
    cat_embed_dim: int = 16

    # Dense hidden layer sizes
    hidden_units: tuple[int, ...] = (256, 128, 64)

    # Dropout rate for regularization
    dropout: float = 0.25

    # --------------------------------------------------------
    # Performance / evaluation settings
    # --------------------------------------------------------

    # Number of parallel calls used in tf.data pipeline
    num_parallel_calls: int = 4

    # Statistical significance level for hypothesis testing
    alpha: float = 0.05

    # --------------------------------------------------------
    # Saved model filenames
    # --------------------------------------------------------

    # Final saved model filename
    model_filename: str = "model_saved.keras"

    # Best checkpoint filename
    best_model_filename: str = "best_model.keras"