"""
train.py -- Training script for the AI Music Generation LSTM model

Handles:
  * Loading pre-processed token sequences from disk
  * Building (or resuming) the LSTM model
  * Configuring callbacks: checkpointing, early stopping, LR scheduling,
    TensorBoard logging
  * Running model.fit() with validation split
  * Plotting training curves and saving the final model

Usage:
    python train.py                          # defaults from config.py
    python train.py --epochs 50 --batch-size 128
    python train.py --resume checkpoints/best_model.keras
    python train.py --max-files 10           # quick test with few MIDI files
"""

import os
import re
import glob
import pickle
import argparse
import datetime
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    TensorBoard,
)

from config import (
    SEQUENCES_FILE,
    CHECKPOINT_DIR,
    OUTPUT_DIR,
    BATCH_SIZE,
    EPOCHS,
    VALIDATION_SPLIT,
    EARLY_STOP_PATIENCE,
    LR_REDUCE_PATIENCE,
    LR_REDUCE_FACTOR,
    IN_COLAB,
)
from model import build_model, load_trained_model
from utils import plot_training_history


# =======================================================================
# Data Loading
# =======================================================================

def load_training_data(sequences_file=None):
    """
    Load pre-processed training sequences from a pickle file.

    The pickle file is expected to contain a tuple ``(X, y)`` where:
      - X: np.ndarray of shape (num_samples, SEQUENCE_LENGTH) -- input sequences
      - y: np.ndarray of shape (num_samples,) -- next-token labels

    Args:
        sequences_file: str or None. Path to the pickle file.
                        Defaults to ``config.SEQUENCES_FILE``.

    Returns:
        X: np.ndarray, input sequences.
        y: np.ndarray, target labels.

    Raises:
        FileNotFoundError: if the sequences file does not exist.
    """
    if sequences_file is None:
        sequences_file = SEQUENCES_FILE

    if not os.path.isfile(sequences_file):
        raise FileNotFoundError(
            f"Training data not found: {sequences_file}\n"
            "Run the preprocessing step first to generate note sequences."
        )

    print(f"[train] Loading training data from {sequences_file} ...")
    with open(sequences_file, "rb") as f:
        data = pickle.load(f)

    # Handle both dict format {"X": ..., "y": ...} and tuple format (X, y)
    if isinstance(data, dict):
        X = data["X"]
        y = data["y"]
    elif isinstance(data, (tuple, list)):
        X, y = data
    else:
        raise ValueError(f"Unexpected data format in pickle: {type(data)}")

    # Ensure numpy arrays
    X = np.asarray(X)
    y = np.asarray(y)

    print(f"[train] [OK] Data loaded")
    print(f"  X shape: {X.shape}  (samples x sequence_length)")
    print(f"  y shape: {y.shape}  (samples,)")
    print(f"  X dtype: {X.dtype}   y dtype: {y.dtype}")
    print(f"  Unique labels: {len(np.unique(y))}")
    print(f"  Memory: X ? {X.nbytes / 1e6:.1f} MB  |  y ? {y.nbytes / 1e6:.1f} MB")

    return X, y


# =======================================================================
# Auto-Resume Helpers
# =======================================================================

def _find_latest_epoch_checkpoint(checkpoint_dir):
    """
    Scan checkpoint_dir for per-epoch checkpoint files matching the
    pattern ``model_epoch_NNN.keras`` and return the path to the latest
    one along with the parsed epoch number.

    Returns:
        (checkpoint_path, epoch_number) if a checkpoint is found,
        (None, 0) otherwise.
    """
    pattern = os.path.join(checkpoint_dir, "model_epoch_*.keras")
    checkpoint_files = glob.glob(pattern)
    if not checkpoint_files:
        return None, 0

    # Extract epoch numbers and find the maximum
    epoch_re = re.compile(r"model_epoch_(\d+)\.keras$")
    best_path = None
    best_epoch = 0
    for fpath in checkpoint_files:
        fname = os.path.basename(fpath)
        match = epoch_re.search(fname)
        if match:
            epoch_num = int(match.group(1))
            if epoch_num > best_epoch:
                best_epoch = epoch_num
                best_path = fpath

    if best_path is None:
        return None, 0

    return best_path, best_epoch


# =======================================================================
# Callback Factory
# =======================================================================

def _build_callbacks(checkpoint_dir):
    """
    Create the list of Keras callbacks used during training.

    Callbacks:
      1. ModelCheckpoint -- save *best* model (lowest val_loss).
      2. ModelCheckpoint -- save model at the end of every epoch.
      3. EarlyStopping   -- stop when val_loss stops improving.
      4. ReduceLROnPlateau -- halve LR on val_loss plateau.
      5. TensorBoard      -- log scalars for live monitoring.

    Args:
        checkpoint_dir: str, directory where checkpoints are written.

    Returns:
        list of tf.keras.callbacks.Callback instances.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    callbacks = []

    # 1 -- Best-model checkpoint (save_best_only) ---------------------
    best_path = os.path.join(checkpoint_dir, "best_model.keras")
    callbacks.append(
        ModelCheckpoint(
            filepath=best_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        )
    )

    # 2 -- Per-epoch checkpoint ---------------------------------------
    epoch_path = os.path.join(checkpoint_dir, "model_epoch_{epoch:03d}.keras")
    callbacks.append(
        ModelCheckpoint(
            filepath=epoch_path,
            save_best_only=False,
            verbose=0,
        )
    )

    # 3 -- Early stopping ---------------------------------------------
    callbacks.append(
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        )
    )

    # 4 -- Learning-rate reducer --------------------------------------
    callbacks.append(
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=LR_REDUCE_FACTOR,
            patience=LR_REDUCE_PATIENCE,
            min_lr=1e-6,
            verbose=1,
        )
    )

    # 5 -- TensorBoard logging ----------------------------------------
    log_dir = os.path.join(
        checkpoint_dir,
        "logs",
        datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
    )
    callbacks.append(
        TensorBoard(
            log_dir=log_dir,
            histogram_freq=0,
            write_graph=False,
            update_freq="epoch",
        )
    )

    print(f"[train] Callbacks configured:")
    print(f"  * Best checkpoint  -> {best_path}")
    print(f"  * Epoch checkpoint -> {epoch_path}")
    print(f"  * Early stopping   -> patience {EARLY_STOP_PATIENCE}")
    print(f"  * LR reducer       -> factor {LR_REDUCE_FACTOR}, patience {LR_REDUCE_PATIENCE}")
    print(f"  * TensorBoard logs -> {log_dir}")

    return callbacks


# =======================================================================
# Training Loop
# =======================================================================

def train_model(X, y, resume_from=None, epochs=None, batch_size=None):
    """
    Build (or resume) and train the LSTM model.

    If no explicit ``resume_from`` checkpoint is given, the function
    automatically scans CHECKPOINT_DIR for per-epoch checkpoints
    (``model_epoch_NNN.keras``) and resumes from the latest one.

    Args:
        X: np.ndarray, input sequences of shape (samples, SEQUENCE_LENGTH).
        y: np.ndarray, target labels of shape (samples,).
        resume_from: str or None. Path to an existing checkpoint to resume
                     training from. If None the latest epoch checkpoint is
                     auto-detected (or a fresh model is built if none exist).
        epochs: int or None. Number of epochs. Defaults to ``config.EPOCHS``.
        batch_size: int or None. Batch size. Defaults to ``config.BATCH_SIZE``.

    Returns:
        model: the trained tf.keras.Model.
        history: the tf.keras.callbacks.History object.
    """
    epochs = epochs if epochs is not None else EPOCHS
    batch_size = batch_size if batch_size is not None else BATCH_SIZE

    initial_epoch = 0

    # -- Build or resume model ----------------------------------------
    initial_epoch = 0
    if resume_from is None:
        # Auto-detect latest checkpoint
        checkpoints = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, "model_epoch_*.keras")))
        if checkpoints:
            resume_from = checkpoints[-1]
            print(f"[train] Auto-detected latest checkpoint: {resume_from}")

    if resume_from is not None:
        print(f"[train] Resuming from checkpoint: {resume_from}")
        model = load_trained_model(checkpoint_path=resume_from)
        # Parse the epoch number
        match = re.search(r'model_epoch_(\d+)', resume_from)
        if match:
            initial_epoch = int(match.group(1))
            print(f"[train] Continuing from epoch {initial_epoch}")
    else:
        print("[train] Building a new model from scratch ...")
        model = build_model()

    # -- Callbacks ----------------------------------------------------
    callbacks = _build_callbacks(CHECKPOINT_DIR)

    # -- Training -----------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"  Starting training")
    print(f"  Epochs:           {epochs}")
    print(f"  Initial epoch:    {initial_epoch}")
    print(f"  Batch size:       {batch_size}")
    print(f"  Validation split: {VALIDATION_SPLIT}")
    print(f"  Training samples: {len(X):,}")
    print(f"{'=' * 60}\n")

    history = model.fit(
        X,
        y,
        batch_size=batch_size,
        epochs=epochs,
        initial_epoch=initial_epoch,
        validation_split=VALIDATION_SPLIT,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    # -- Post-training ------------------------------------------------
    # Plot loss / accuracy curves
    plot_save_path = os.path.join(OUTPUT_DIR, "training_history.png")
    plot_training_history(history, save_path=plot_save_path)

    # Save the final model (in addition to the best/epoch checkpoints)
    final_path = os.path.join(CHECKPOINT_DIR, "final_model.keras")
    model.save(final_path)
    print(f"[train] [OK] Final model saved -> {final_path}")

    # Print best metrics from history
    best_epoch = int(np.argmin(history.history["val_loss"]))
    best_val_loss = history.history["val_loss"][best_epoch]
    best_val_acc = history.history.get("val_accuracy", [None])[best_epoch]
    print(f"\n[train] Best validation loss: {best_val_loss:.4f} at epoch {best_epoch + 1}")
    if best_val_acc is not None:
        print(f"[train] Best validation accuracy: {best_val_acc:.4f}")

    return model, history


# =======================================================================
# CLI Entry-Point
# =======================================================================

def parse_args():
    """Parse command-line arguments for the training script."""
    parser = argparse.ArgumentParser(
        description="Train the AI Music Generation LSTM model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  python train.py                          # use defaults from config.py
  python train.py --epochs 50              # override epoch count
  python train.py --batch-size 128         # override batch size
  python train.py --resume checkpoints/best_model.keras
  python train.py --max-files 10           # preprocess only 10 MIDI files first
""",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"Number of training epochs (default: {EPOCHS} from config)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Training batch size (default: {BATCH_SIZE} from config)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint file (.keras / .h5) to resume training from",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help=(
            "If provided, re-run preprocessing with at most this many MIDI "
            "files before training (useful for quick debugging)"
        ),
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("=" * 60)
    print("  AI Music Generation -- Training Pipeline")
    print("=" * 60)

    # -- Optional: re-preprocess with limited files -------------------
    if args.max_files is not None:
        print(f"\n[train] --max-files={args.max_files}: "
              "re-preprocessing with limited MIDI files ...")
        try:
            # Dynamically patch config before importing preprocess
            import config
            config.MAX_FILES = args.max_files

            from preprocess import preprocess_pipeline
            preprocess_pipeline()
        except ImportError:
            print("[train] ? preprocess module not found -- skipping. "
                  "Make sure preprocess.py exists and defines preprocess_pipeline().")
        except Exception as e:
            print(f"[train] ? Preprocessing failed: {e}")
            print("[train]   Continuing with existing data if available ...")

    # -- Load data ----------------------------------------------------
    X, y = load_training_data()

    # -- Train --------------------------------------------------------
    model, history = train_model(
        X,
        y,
        resume_from=args.resume,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    print("\n[train] [OK] Training complete.")
