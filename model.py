"""
model.py -- LSTM model architecture for AI Music Generation

Defines a three-layer LSTM network with embedding input and dense output.
The model predicts the next music token from a sequence of preceding tokens.

Architecture:
    Input(SEQUENCE_LENGTH)
    -> Embedding(vocab_size, 64)
    -> LSTM(256) -> Dropout(0.3)
    -> LSTM(256) -> Dropout(0.3)
    -> LSTM(256) -> Dropout(0.3)
    -> Dense(256, relu) -> BatchNormalization
    -> Dense(vocab_size, softmax)
"""

import os
import glob
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dropout,
    Dense,
    BatchNormalization,
)
from tensorflow.keras.optimizers import Adam

from config import (
    SEQUENCE_LENGTH,
    EMBEDDING_DIM,
    LSTM_UNITS,
    NUM_LSTM_LAYERS,
    DROPOUT_RATE,
    LEARNING_RATE,
    CHECKPOINT_DIR,
    IN_COLAB,
)
from utils import get_vocab_size


# =======================================================================
# Model Construction
# =======================================================================

def build_model(vocab_size=None):
    """
    Build and compile the LSTM music-generation model.

    The model takes integer-encoded token sequences and outputs a probability
    distribution over the full vocabulary for the next token prediction.

    Args:
        vocab_size: int or None. Number of unique tokens in the vocabulary.
                    If None, defaults to utils.get_vocab_size() (388).

    Returns:
        A compiled tf.keras.Model ready for training.
    """
    if vocab_size is None:
        vocab_size = get_vocab_size()  # 388

    print(f"[model] Building LSTM model  |  vocab={vocab_size}  "
          f"seq_len={SEQUENCE_LENGTH}  embed={EMBEDDING_DIM}  "
          f"lstm_units={LSTM_UNITS}  layers={NUM_LSTM_LAYERS}")

    model = Sequential(name="music_lstm")

    # -- Embedding layer ----------------------------------------------
    # Maps each integer token to a dense vector of size EMBEDDING_DIM.
    model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=EMBEDDING_DIM,
            input_length=SEQUENCE_LENGTH,
            name="token_embedding",
        )
    )

    # -- Stacked LSTM layers ------------------------------------------
    # First LSTM -- returns full sequence so the next LSTM can consume it.
    model.add(
        LSTM(
            LSTM_UNITS,
            return_sequences=True,
            name="lstm_1",
        )
    )
    model.add(Dropout(DROPOUT_RATE, name="dropout_1"))

    # Second LSTM -- also returns sequences for the third layer.
    model.add(
        LSTM(
            LSTM_UNITS,
            return_sequences=True,
            name="lstm_2",
        )
    )
    model.add(Dropout(DROPOUT_RATE, name="dropout_2"))

    # Third LSTM -- returns only the last time-step output.
    model.add(
        LSTM(
            LSTM_UNITS,
            return_sequences=False,
            name="lstm_3",
        )
    )
    model.add(Dropout(DROPOUT_RATE, name="dropout_3"))

    # -- Dense head ---------------------------------------------------
    model.add(Dense(256, activation="relu", name="dense_hidden"))
    model.add(BatchNormalization(name="batch_norm"))
    model.add(Dense(vocab_size, activation="softmax", name="output"))

    # -- Compile ------------------------------------------------------
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Print a readable summary
    model.summary()

    return model


# =======================================================================
# Checkpoint Loading
# =======================================================================

def _find_latest_checkpoint(checkpoint_dir):
    """
    Locate the most-recently modified checkpoint file in *checkpoint_dir*.

    Searches for ``*.keras`` first, then falls back to ``*.h5``.

    Args:
        checkpoint_dir: str, path to the directory containing checkpoints.

    Returns:
        str -- absolute path to the newest checkpoint file.

    Raises:
        FileNotFoundError: if no checkpoint files are found.
    """
    patterns = [
        os.path.join(checkpoint_dir, "*.keras"),
        os.path.join(checkpoint_dir, "*.h5"),
    ]

    candidates = []
    for pattern in patterns:
        candidates.extend(glob.glob(pattern))

    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint files (*.keras, *.h5) found in {checkpoint_dir}"
        )

    # Sort by modification time, newest first
    latest = max(candidates, key=os.path.getmtime)
    return latest


def load_trained_model(checkpoint_path=None):
    """
    Load a previously trained model from a checkpoint file.

    Args:
        checkpoint_path: str or None. Explicit path to a ``.keras`` or
                         ``.h5`` file. If None, the latest checkpoint in
                         ``config.CHECKPOINT_DIR`` is used automatically.

    Returns:
        A compiled tf.keras.Model loaded from the checkpoint.

    Raises:
        FileNotFoundError: if no checkpoint can be located.
    """
    if checkpoint_path is None:
        checkpoint_path = _find_latest_checkpoint(CHECKPOINT_DIR)
        print(f"[model] Auto-detected latest checkpoint: {checkpoint_path}")
    else:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

    model = load_model(checkpoint_path)
    print(f"[model] [OK] Model loaded from {checkpoint_path}")
    model.summary()
    return model


# =======================================================================
# Standalone Test
# =======================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  AI Music Generation -- Model Architecture Test")
    print("=" * 60)

    # Build the model and display its summary
    model = build_model()

    # Quick sanity check: pass a dummy batch through the model
    import numpy as np

    vocab_size = get_vocab_size()
    dummy_input = np.random.randint(0, vocab_size, size=(4, SEQUENCE_LENGTH))
    dummy_output = model.predict(dummy_input, verbose=0)

    print(f"\n[model] Sanity check:")
    print(f"  Input shape:  {dummy_input.shape}   (batch=4, seq_len={SEQUENCE_LENGTH})")
    print(f"  Output shape: {dummy_output.shape}  (batch=4, vocab={vocab_size})")
    print(f"  Output sums:  {dummy_output.sum(axis=1)}")  # should be ~[1, 1, 1, 1]
    print(f"  Total params: {model.count_params():,}")
    print("[model] [OK] Model builds and runs correctly.")
