from __future__ import annotations

# Type hints
from typing import Dict, List, Tuple

# TensorFlow
import tensorflow as tf


# ------------------------------------------------------------
# PREPROCESSING LAYER BUILDERS
# ------------------------------------------------------------

def _build_text_vectorizer(max_tokens: int, seq_len: int) -> tf.keras.layers.TextVectorization:
    """
    Create a TextVectorization layer for the text column.

    Parameters
    ----------
    max_tokens : int
        Maximum vocabulary size for text data
    seq_len : int
        Maximum output token sequence length

    Returns
    -------
    TextVectorization layer
    """
    return tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",                         # Converts text into integer token IDs
        output_sequence_length=seq_len,            # Fixed sequence length for all samples
        standardize="lower_and_strip_punctuation", # Lowercase + remove punctuation
        split="whitespace",                        # Split text on spaces
    )


def _build_string_lookup(max_tokens: int) -> tf.keras.layers.StringLookup:
    """
    Create a StringLookup layer for categorical features.

    Parameters
    ----------
    max_tokens : int
        Maximum vocabulary size for a categorical column

    Returns
    -------
    StringLookup layer
    """
    return tf.keras.layers.StringLookup(
        max_tokens=max_tokens,
        output_mode="int",   # Output integer IDs to feed into embedding
        mask_token=None,     # No masking token used
        num_oov_indices=1,   # One out-of-vocabulary bucket
    )


# ------------------------------------------------------------
# MODEL BUILDING
# ------------------------------------------------------------

def build_preprocessing_and_model(
    *,
    text_col: str,
    categorical_cols: Tuple[str, ...],
    numeric_cols: Tuple[str, ...],
    max_tokens_text: int,
    text_seq_len: int,
    cat_max_tokens: int,
    text_embed_dim: int,
    cat_embed_dim: int,
    hidden_units: Tuple[int, ...],
    dropout: float,
    learning_rate: float,
    num_classes: int,
) -> Tuple[tf.keras.Model, Dict]:
    """
    Build the full DeepCSAT ANN model with preprocessing layers.

    Returns
    -------
    model : tf.keras.Model
        Compiled Keras model
    preprocess : dict
        Dictionary containing preprocessing layers
        so they can be adapted on training data
    """

    # Dictionary to hold all model inputs
    inputs: Dict[str, tf.keras.Input] = {}

    # --------------------------------------------------------
    # TEXT INPUT PIPELINE
    # --------------------------------------------------------

    # Create input layer for customer remarks / text column
    inputs[text_col] = tf.keras.Input(shape=(1,), name=text_col, dtype=tf.string)

    # Text vectorizer converts raw text → token IDs
    text_vec = _build_text_vectorizer(max_tokens_text, text_seq_len)
    text_ids = text_vec(inputs[text_col])

    # Text embedding converts token IDs → dense vector representation
    text_emb = tf.keras.layers.Embedding(
        input_dim=max_tokens_text + 2,   # small safety buffer
        output_dim=text_embed_dim
    )(text_ids)

    # Pool token embeddings into one fixed-size text representation
    text_pool = tf.keras.layers.GlobalAveragePooling1D()(text_emb)

    # --------------------------------------------------------
    # CATEGORICAL INPUT PIPELINE
    # --------------------------------------------------------

    cat_reprs: List[tf.Tensor] = []   # stores embedded categorical representations
    cat_lookups: Dict[str, tf.keras.layers.StringLookup] = {}

    for c in categorical_cols:
        # Input layer for one categorical column
        inputs[c] = tf.keras.Input(shape=(1,), name=c, dtype=tf.string)

        # Convert string category → integer ID
        lookup = _build_string_lookup(cat_max_tokens)
        cat_lookups[c] = lookup
        ids = lookup(inputs[c])

        # Convert category ID → dense embedding vector
        emb = tf.keras.layers.Embedding(
            input_dim=cat_max_tokens + 2,   # small safety buffer
            output_dim=cat_embed_dim
        )(ids)

        # Flatten embedding output to shape (cat_embed_dim,)
        emb = tf.keras.layers.Reshape((cat_embed_dim,))(emb)

        # Store processed categorical feature
        cat_reprs.append(emb)

    # --------------------------------------------------------
    # NUMERIC INPUT PIPELINE
    # --------------------------------------------------------

    num_norms: Dict[str, tf.keras.layers.Normalization] = {}
    num_reprs: List[tf.Tensor] = []

    for c in numeric_cols:
        # Input layer for one numeric feature
        inputs[c] = tf.keras.Input(shape=(1,), name=c, dtype=tf.float32)

        # Normalization layer standardizes numeric values
        norm = tf.keras.layers.Normalization(axis=None)
        num_norms[c] = norm

        # Append normalized numeric feature
        num_reprs.append(norm(inputs[c]))

    # --------------------------------------------------------
    # FEATURE CONCATENATION
    # --------------------------------------------------------

    # Combine text, categorical, and numeric representations
    feats = [text_pool] + cat_reprs + num_reprs
    x = tf.keras.layers.Concatenate()(feats)

    # --------------------------------------------------------
    # ANN CLASSIFICATION HEAD
    # --------------------------------------------------------

    for u in hidden_units:
        x = tf.keras.layers.Dense(u, activation="relu")(x)
        x = tf.keras.layers.Dropout(dropout)(x)

    # Final softmax output for CSAT classes
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="csat_probs"
    )(x)

    # Create full model
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="deepcsat_ann")

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Store preprocessing layers so they can be adapted later
    preprocess = {
        "text_vectorizer": text_vec,
        "cat_lookups": cat_lookups,
        "num_norms": num_norms,
    }

    return model, preprocess


# ------------------------------------------------------------
# ADAPT PREPROCESSING LAYERS
# ------------------------------------------------------------

def adapt_preprocessing(
    preprocess: Dict,
    train_ds: tf.data.Dataset,
    text_col: str,
    categorical_cols: Tuple[str, ...],
    numeric_cols: Tuple[str, ...],
) -> None:
    """
    Adapt preprocessing layers on training data only.

    Parameters
    ----------
    preprocess : dict
        Dictionary containing preprocessing layers
    train_ds : tf.data.Dataset
        Training dataset yielding (features_dict, y)
    text_col : str
        Name of text feature column
    categorical_cols : tuple
        Categorical feature names
    numeric_cols : tuple
        Numeric feature names
    """

    # --------------------------------------------------------
    # Adapt text vectorizer vocabulary
    # --------------------------------------------------------

    text_vec: tf.keras.layers.TextVectorization = preprocess["text_vectorizer"]
    text_data = train_ds.map(
        lambda x, y: x[text_col],
        num_parallel_calls=tf.data.AUTOTUNE
    ).prefetch(tf.data.AUTOTUNE)
    text_vec.adapt(text_data)

    # --------------------------------------------------------
    # Adapt categorical lookup vocabularies
    # --------------------------------------------------------

    for c in categorical_cols:
        lookup: tf.keras.layers.StringLookup = preprocess["cat_lookups"][c]
        cat_data = train_ds.map(
            lambda x, y: x[c],
            num_parallel_calls=tf.data.AUTOTUNE
        ).prefetch(tf.data.AUTOTUNE)
        lookup.adapt(cat_data)

    # --------------------------------------------------------
    # Adapt numeric normalization statistics
    # --------------------------------------------------------

    for c in numeric_cols:
        norm: tf.keras.layers.Normalization = preprocess["num_norms"][c]
        num_data = train_ds.map(
            lambda x, y: x[c],
            num_parallel_calls=tf.data.AUTOTUNE
        ).prefetch(tf.data.AUTOTUNE)
        norm.adapt(num_data)