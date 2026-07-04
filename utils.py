"""
utils.py -- Shared utilities for AI Music Generation
Token mapping, temperature sampling, plotting, and helper functions.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from config import PROCESSED_DIR, TOKEN_MAP_FILE


# =========================================================================
# Token Vocabulary Builder
# =========================================================================

def build_token_vocabulary():
    """
    Build the full vocabulary of event-based music tokens.
    
    Token types:
        NOTE_ON_{pitch}    -- Note onset, pitch 0-127
        NOTE_OFF_{pitch}   -- Note release, pitch 0-127
        TIME_SHIFT_{step}  -- Time advance in 10ms steps (1-100 = 0.01s-1.0s)
        VELOCITY_{bin}     -- Dynamics, quantized to 32 bins
    
    Returns:
        token_to_int: dict mapping token string -> integer index
        int_to_token: dict mapping integer index -> token string
    """
    tokens = []

    # NOTE_ON and NOTE_OFF for all 128 MIDI pitches
    for pitch in range(128):
        tokens.append(f"NOTE_ON_{pitch}")
        tokens.append(f"NOTE_OFF_{pitch}")

    # TIME_SHIFT tokens (10ms resolution, up to 1 second)
    for step in range(1, 101):
        tokens.append(f"TIME_SHIFT_{step}")

    # VELOCITY tokens (32 bins)
    for vel_bin in range(32):
        tokens.append(f"VELOCITY_{vel_bin}")

    # Build bidirectional mappings
    token_to_int = {token: i for i, token in enumerate(tokens)}
    int_to_token = {i: token for i, token in enumerate(tokens)}

    return token_to_int, int_to_token


def save_token_map(token_to_int):
    """Save token-to-integer mapping as JSON."""
    os.makedirs(os.path.dirname(TOKEN_MAP_FILE), exist_ok=True)
    with open(TOKEN_MAP_FILE, "w") as f:
        json.dump(token_to_int, f, indent=2)
    print(f"[utils] Token map saved -> {TOKEN_MAP_FILE} ({len(token_to_int)} tokens)")


def load_token_map():
    """Load token-to-integer mapping from JSON."""
    with open(TOKEN_MAP_FILE, "r") as f:
        token_to_int = json.load(f)
    int_to_token = {int(v): k for k, v in token_to_int.items()}
    print(f"[utils] Token map loaded <- {TOKEN_MAP_FILE} ({len(token_to_int)} tokens)")
    return token_to_int, int_to_token


def get_vocab_size():
    """Return the total vocabulary size."""
    # 128 NOTE_ON + 128 NOTE_OFF + 100 TIME_SHIFT + 32 VELOCITY = 388
    return 128 * 2 + 100 + 32


# =========================================================================
# Temperature-Based Sampling
# =========================================================================

def sample_with_temperature(predictions, temperature=1.0):
    """
    Sample an index from a probability distribution with temperature scaling.
    
    Args:
        predictions: numpy array of probabilities (model output after softmax)
        temperature: float controlling randomness
            < 0.5 -- very conservative, repetitive
            0.7-1.0 -- balanced creativity and structure
            > 1.5 -- chaotic, non-musical
    
    Returns:
        Sampled token index (integer)
    """
    predictions = np.asarray(predictions).astype("float64")

    # Clip to avoid log(0)
    predictions = np.clip(predictions, 1e-10, 1.0)

    # Apply temperature scaling in log space
    log_preds = np.log(predictions) / temperature
    
    # Stable softmax
    log_preds = log_preds - np.max(log_preds)
    exp_preds = np.exp(log_preds)
    probabilities = exp_preds / np.sum(exp_preds)

    # Sample from the distribution
    return np.random.choice(len(probabilities), p=probabilities)


# =========================================================================
# MIDI Helper Functions
# =========================================================================

def velocity_to_bin(velocity, num_bins=32):
    """Quantize MIDI velocity (0-127) into bins."""
    return min(int(velocity * num_bins / 128), num_bins - 1)


def bin_to_velocity(vel_bin, num_bins=32):
    """Convert velocity bin back to MIDI velocity."""
    return int((vel_bin + 0.5) * 128 / num_bins)


def time_to_shift_tokens(time_seconds):
    """
    Convert a time duration (seconds) into a list of TIME_SHIFT tokens.
    Each token represents 10ms. Durations > 1s are split into multiple tokens.
    
    Args:
        time_seconds: float, time in seconds
    
    Returns:
        List of TIME_SHIFT token strings
    """
    tokens = []
    # Convert to 10ms steps
    total_steps = int(round(time_seconds * 100))

    if total_steps <= 0:
        return tokens

    while total_steps > 0:
        step = min(total_steps, 100)  # Max 100 steps (1 second) per token
        tokens.append(f"TIME_SHIFT_{step}")
        total_steps -= step

    return tokens


def shift_tokens_to_time(shift_tokens):
    """Convert a list of TIME_SHIFT tokens back to time in seconds."""
    total_steps = 0
    for token in shift_tokens:
        if token.startswith("TIME_SHIFT_"):
            steps = int(token.split("_")[-1])
            total_steps += steps
    return total_steps / 100.0


# =========================================================================
# Plotting Utilities
# =========================================================================

def plot_training_history(history, save_path=None):
    """
    Plot training and validation loss curves.
    
    Args:
        history: Keras History object or dict with 'loss' and 'val_loss' keys
        save_path: Optional path to save the plot image
    """
    if hasattr(history, "history"):
        history = history.history

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    axes[0].plot(history["loss"], label="Training Loss", color="#4A90D9", linewidth=2)
    if "val_loss" in history:
        axes[0].plot(history["val_loss"], label="Validation Loss", color="#E74C3C", linewidth=2)
    axes[0].set_title("Model Loss", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy plot (if available)
    if "accuracy" in history:
        axes[1].plot(history["accuracy"], label="Training Accuracy", color="#4A90D9", linewidth=2)
        if "val_accuracy" in history:
            axes[1].plot(history["val_accuracy"], label="Validation Accuracy", color="#E74C3C", linewidth=2)
        axes[1].set_title("Model Accuracy", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "No accuracy metric recorded",
                     ha="center", va="center", fontsize=12, color="#999")
        axes[1].set_title("Model Accuracy", fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[utils] Training plot saved -> {save_path}")
    
    plt.show()


def plot_note_distribution(token_sequence, token_to_int=None, save_path=None):
    """
    Plot the distribution of note pitches in a token sequence.
    
    Args:
        token_sequence: list of token strings or integer indices
        token_to_int: optional mapping for converting strings to ints
        save_path: optional path to save the plot
    """
    pitches = []
    for token in token_sequence:
        if isinstance(token, int):
            # Need int_to_token map
            continue
        if isinstance(token, str) and token.startswith("NOTE_ON_"):
            pitch = int(token.split("_")[-1])
            pitches.append(pitch)

    if not pitches:
        print("[utils] No NOTE_ON tokens found for distribution plot.")
        return

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.hist(pitches, bins=range(0, 129), color="#4A90D9", alpha=0.8, edgecolor="#2C5F8A")
    ax.set_title("Note Pitch Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("MIDI Pitch")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 127)
    ax.grid(True, alpha=0.3, axis="y")

    # Add piano note labels for reference
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    for octave in range(1, 9):
        c_pitch = 12 * octave
        if c_pitch < 128:
            ax.axvline(x=c_pitch, color="#ccc", linestyle="--", alpha=0.5)
            ax.text(c_pitch, ax.get_ylim()[1] * 0.95, f"C{octave}",
                    ha="center", fontsize=8, color="#666")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[utils] Note distribution plot saved -> {save_path}")

    plt.show()


def print_sequence_stats(token_sequence):
    """Print statistics about a token sequence."""
    note_on = sum(1 for t in token_sequence if isinstance(t, str) and t.startswith("NOTE_ON_"))
    note_off = sum(1 for t in token_sequence if isinstance(t, str) and t.startswith("NOTE_OFF_"))
    time_shift = sum(1 for t in token_sequence if isinstance(t, str) and t.startswith("TIME_SHIFT_"))
    velocity = sum(1 for t in token_sequence if isinstance(t, str) and t.startswith("VELOCITY_"))

    total = len(token_sequence)
    print(f"\n{'-' * 40}")
    print(f"  Token Sequence Statistics")
    print(f"{'-' * 40}")
    print(f"  Total tokens:    {total:,}")
    print(f"  NOTE_ON:         {note_on:,} ({100*note_on/max(total,1):.1f}%)")
    print(f"  NOTE_OFF:        {note_off:,} ({100*note_off/max(total,1):.1f}%)")
    print(f"  TIME_SHIFT:      {time_shift:,} ({100*time_shift/max(total,1):.1f}%)")
    print(f"  VELOCITY:        {velocity:,} ({100*velocity/max(total,1):.1f}%)")
    print(f"{'-' * 40}\n")
