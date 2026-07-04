"""
preprocess.py -- MIDI preprocessing pipeline for AI Music Generation

Converts MIDI files into event-based token sequences, builds a vocabulary,
creates fixed-length training samples, and saves everything to disk.

Token vocabulary (388 tokens):
    NOTE_ON_{0-127}     128 tokens -- note onset at MIDI pitch
    NOTE_OFF_{0-127}    128 tokens -- note release at MIDI pitch
    TIME_SHIFT_{1-100}  100 tokens -- time advance in 10ms steps (max 1s each)
    VELOCITY_{0-31}      32 tokens -- dynamics quantized to 32 bins

Usage:
    python preprocess.py                        # Full preprocessing
    python preprocess.py --max-files 10         # Quick test with 10 files
    python preprocess.py --no-augment           # Skip transposition augmentation
    python preprocess.py --verify               # Just load & print stats
"""

import argparse
import os
import pickle
import sys
import warnings

import numpy as np

# tqdm is optional but strongly recommended
try:
    from tqdm import tqdm
except ImportError:
    # Minimal fallback: a pass-through wrapper
    def tqdm(iterable, **kwargs):
        desc = kwargs.get("desc", "")
        total = kwargs.get("total", None)
        for i, item in enumerate(iterable):
            if total:
                print(f"\r  {desc}: {i+1}/{total}", end="", flush=True)
            yield item
        if total:
            print()

from config import (
    DATA_DIR,
    MAESTRO_DIR,
    PROCESSED_DIR,
    SEQUENCES_FILE,
    TOKEN_MAP_FILE,
    SEQUENCE_LENGTH,
    VELOCITY_BINS,
    TRANSPOSE_AUGMENT,
    MAX_FILES,
    IN_COLAB,
)
from utils import (
    build_token_vocabulary,
    save_token_map,
    load_token_map,
    get_vocab_size,
    velocity_to_bin,
    time_to_shift_tokens,
    print_sequence_stats,
)
from download_dataset import get_midi_files


# =======================================================================
# MIDI -> Token Conversion
# =======================================================================

def midi_to_tokens(midi_path):
    """
    Convert a MIDI file into a flat list of event-based tokens.

    Algorithm:
        1. Load the MIDI with pretty_midi.
        2. Collect every note from every instrument into a unified event list
           with two entries per note: (time, 'note_on', pitch, velocity) and
           (time + duration, 'note_off', pitch).
        3. Sort events chronologically (ties broken: note_off before note_on
           so held notes are released before new onsets at the same instant).
        4. Walk through the sorted events, inserting TIME_SHIFT tokens for
           any gap since the previous event, then VELOCITY + NOTE_ON or
           NOTE_OFF tokens.

    This approach naturally handles polyphonic and multi-instrument MIDI.

    Args:
        midi_path: Path to a .mid / .midi file.

    Returns:
        List of token strings, e.g.
        ["VELOCITY_20", "NOTE_ON_60", "TIME_SHIFT_50", "NOTE_OFF_60", ...]

    Raises:
        Exception: Propagates pretty_midi parsing errors for the caller to
                   handle (corrupt/unreadable files).
    """
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(midi_path)

    # -- 1. Collect raw events ----------------------------------------
    # Each event is a tuple for sorting:
    #   (time, event_type_order, pitch, velocity)
    #
    # event_type_order: 0 = note_off, 1 = note_on
    # Sorting by (time, type_order) ensures that at the same timestamp
    # note_offs are processed before note_ons, preventing spurious
    # double-activations of the same pitch.
    events = []

    for instrument in pm.instruments:
        # Skip drum tracks -- they use a different MIDI channel semantic
        if instrument.is_drum:
            continue

        for note in instrument.notes:
            pitch = note.pitch
            velocity = note.velocity

            # Validate pitch range
            if not (0 <= pitch <= 127):
                continue

            # note_on event
            events.append((note.start, 1, "note_on", pitch, velocity))
            # note_off event
            events.append((note.end, 0, "note_off", pitch, 0))

    if not events:
        return []

    # -- 2. Sort chronologically --------------------------------------
    # Primary: time, Secondary: type_order (off=0 before on=1)
    events.sort(key=lambda e: (e[0], e[1]))

    # -- 3. Walk through events and emit tokens -----------------------
    tokens = []
    current_time = 0.0

    for time, _order, event_type, pitch, velocity in events:
        # Time gap since last event -> TIME_SHIFT tokens
        dt = time - current_time
        if dt > 0.0:
            shift_tokens = time_to_shift_tokens(dt)
            tokens.extend(shift_tokens)
            current_time = time

        if event_type == "note_on":
            # Emit velocity then note-on
            vel_bin = velocity_to_bin(velocity, num_bins=VELOCITY_BINS)
            tokens.append(f"VELOCITY_{vel_bin}")
            tokens.append(f"NOTE_ON_{pitch}")
        else:
            tokens.append(f"NOTE_OFF_{pitch}")

    return tokens


# =======================================================================
# Data Augmentation -- Transposition
# =======================================================================

def transpose_tokens(tokens, semitones):
    """
    Transpose all NOTE_ON and NOTE_OFF tokens by *semitones*.

    Notes that would fall outside the valid MIDI range (0-127) after
    transposition are discarded, along with their paired VELOCITY token
    (for NOTE_ON) or standalone (for NOTE_OFF), to keep the token stream
    semantically consistent.

    Args:
        tokens: List of token strings.
        semitones: Integer number of semitones to shift (positive = up,
                   negative = down).  semitones=0 returns a copy.

    Returns:
        New list of token strings with transposed pitches.
    """
    if semitones == 0:
        return list(tokens)  # shallow copy, no mutation

    transposed = []
    skip_next_note_on = False  # Flag: drop the next NOTE_ON because its VELOCITY was kept

    i = 0
    while i < len(tokens):
        token = tokens[i]

        if token.startswith("NOTE_ON_"):
            pitch = int(token.split("_")[-1]) + semitones
            if 0 <= pitch <= 127:
                transposed.append(f"NOTE_ON_{pitch}")
            else:
                # Out of range -- also remove the preceding VELOCITY token
                # (it was already appended; pop it)
                if transposed and transposed[-1].startswith("VELOCITY_"):
                    transposed.pop()

        elif token.startswith("NOTE_OFF_"):
            pitch = int(token.split("_")[-1]) + semitones
            if 0 <= pitch <= 127:
                transposed.append(f"NOTE_OFF_{pitch}")
            # else: silently discard (no paired token to worry about)

        else:
            # TIME_SHIFT_* and VELOCITY_* pass through unchanged
            transposed.append(token)

        i += 1

    return transposed


# =======================================================================
# Training Sequence Builder
# =======================================================================

def create_training_sequences(all_tokens, token_to_int, sequence_length=None):
    """
    Create fixed-length input/target pairs from a flat token stream.

    Uses a sliding window of size *sequence_length*.  For each position *i*:
        input  = tokens[i : i + sequence_length]
        target = tokens[i + sequence_length]

    Args:
        all_tokens: List of token strings (the entire corpus concatenated).
        token_to_int: Dict mapping token string -> integer index.
        sequence_length: Window size (defaults to config.SEQUENCE_LENGTH).

    Returns:
        X: numpy int32 array of shape (N, sequence_length)
        y: numpy int32 array of shape (N,)
    """
    if sequence_length is None:
        sequence_length = SEQUENCE_LENGTH

    # Convert all tokens to integer indices, skipping any unknown tokens
    token_ints = []
    unknown_count = 0
    for t in all_tokens:
        idx = token_to_int.get(t)
        if idx is not None:
            token_ints.append(idx)
        else:
            unknown_count += 1

    if unknown_count > 0:
        print(f"[preprocess] WARNING: {unknown_count:,} unknown tokens skipped "
              f"during sequence creation.")

    total_tokens = len(token_ints)
    num_sequences = total_tokens - sequence_length

    if num_sequences <= 0:
        print(f"[preprocess] WARNING: Not enough tokens ({total_tokens:,}) "
              f"to create sequences of length {sequence_length}.")
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    print(f"[preprocess] Building {num_sequences:,} training sequences "
          f"(window={sequence_length}) ...")

    # Pre-allocate arrays for efficiency
    X = np.zeros((num_sequences, sequence_length), dtype=np.int32)
    y = np.zeros(num_sequences, dtype=np.int32)

    for i in tqdm(range(num_sequences), desc="  Sequencing", unit="seq",
                  disable=(num_sequences < 1000)):
        X[i] = token_ints[i : i + sequence_length]
        y[i] = token_ints[i + sequence_length]

    return X, y


# =======================================================================
# Full Preprocessing Pipeline
# =======================================================================

def preprocess_dataset(max_files=None, augment=True):
    """
    End-to-end preprocessing: MIDI files -> token sequences -> numpy arrays.

    Pipeline:
        1. Discover MIDI files (via download_dataset.get_midi_files).
        2. Convert each file to tokens with midi_to_tokens().
        3. Optionally augment via transposition to all 12 keys.
        4. Build / load the token vocabulary.
        5. Create sliding-window training sequences.
        6. Save X, y arrays and token map to disk.

    Args:
        max_files: Limit the number of MIDI files to process (None = all).
                   Useful for quick debugging runs.
        augment: If True AND config.TRANSPOSE_AUGMENT is True, transpose
                 each piece to all 12 keys (12x data).

    Returns:
        X: numpy int32 array, shape (N, SEQUENCE_LENGTH)
        y: numpy int32 array, shape (N,)
    """
    # -- 1. Discover MIDI files ---------------------------------------
    print("[preprocess] Discovering MIDI files ...")
    try:
        midi_paths = get_midi_files()
    except FileNotFoundError as e:
        print(f"[preprocess] ERROR: {e}")
        print("[preprocess] Please run download_dataset.py first.")
        sys.exit(1)

    if not midi_paths:
        print("[preprocess] ERROR: No MIDI files found in MAESTRO directory.")
        sys.exit(1)

    # Apply file limit
    effective_max = max_files if max_files is not None else MAX_FILES
    if effective_max is not None:
        midi_paths = midi_paths[:effective_max]

    print(f"[preprocess] Processing {len(midi_paths)} MIDI files ...")

    # -- 2. Tokenize each file ----------------------------------------
    all_tokens = []
    files_succeeded = 0
    files_failed = 0

    for midi_path in tqdm(midi_paths, desc="  Tokenizing", unit="file"):
        try:
            tokens = midi_to_tokens(midi_path)
            if not tokens:
                warnings.warn(f"No tokens extracted from {os.path.basename(midi_path)}")
                files_failed += 1
                continue

            # -- 3. Optional transposition augmentation ---------------
            if augment and TRANSPOSE_AUGMENT:
                # Transpose to all 12 keys (including original at semitones=0)
                for semitones in range(12):
                    transposed = transpose_tokens(tokens, semitones)
                    if transposed:
                        all_tokens.extend(transposed)
            else:
                all_tokens.extend(tokens)

            files_succeeded += 1

        except Exception as e:
            # Graceful per-file error handling -- skip corrupt MIDI files
            files_failed += 1
            warnings.warn(
                f"Skipping {os.path.basename(midi_path)}: {type(e).__name__}: {e}"
            )
            continue

    print(f"\n[preprocess] Tokenization complete:")
    print(f"  Succeeded: {files_succeeded}  |  Failed: {files_failed}")
    print(f"  Total tokens: {len(all_tokens):,}")

    if not all_tokens:
        print("[preprocess] ERROR: No tokens were generated. Nothing to save.")
        sys.exit(1)

    # Print token statistics
    print_sequence_stats(all_tokens)

    # -- 4. Build vocabulary ------------------------------------------
    print("[preprocess] Building token vocabulary ...")
    token_to_int, int_to_token = build_token_vocabulary()
    vocab_size = get_vocab_size()
    print(f"[preprocess] Vocabulary size: {vocab_size}")

    # Save the token mapping for later use during training/generation
    save_token_map(token_to_int)

    # -- 5. Create training sequences ---------------------------------
    X, y = create_training_sequences(all_tokens, token_to_int, SEQUENCE_LENGTH)

    if X.size == 0:
        print("[preprocess] ERROR: Could not create any training sequences.")
        sys.exit(1)

    print(f"[preprocess] Training data shapes:")
    print(f"  X (inputs):  {X.shape}  dtype={X.dtype}")
    print(f"  y (targets): {y.shape}  dtype={y.dtype}")

    # -- 6. Save to disk ----------------------------------------------
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print(f"[preprocess] Saving sequences to {SEQUENCES_FILE} ...")
    with open(SEQUENCES_FILE, "wb") as f:
        pickle.dump({"X": X, "y": y}, f, protocol=pickle.HIGHEST_PROTOCOL)

    file_size_mb = os.path.getsize(SEQUENCES_FILE) / (1024 * 1024)
    print(f"[preprocess] Saved: {file_size_mb:.1f} MB")

    print()
    print("=" * 55)
    print("  Preprocessing Complete")
    print("=" * 55)
    print(f"  MIDI files processed: {files_succeeded}")
    print(f"  Total tokens:         {len(all_tokens):,}")
    print(f"  Training sequences:   {X.shape[0]:,}")
    print(f"  Sequence length:      {SEQUENCE_LENGTH}")
    print(f"  Vocabulary size:      {vocab_size}")
    print(f"  Augmentation:         {'12-key transposition' if (augment and TRANSPOSE_AUGMENT) else 'None'}")
    print(f"  Sequences file:       {SEQUENCES_FILE}")
    print(f"  Token map file:       {TOKEN_MAP_FILE}")
    print("=" * 55)
    print()

    return X, y


# =======================================================================
# Verification Utility
# =======================================================================

def verify_preprocessed_data():
    """
    Load and display statistics for previously preprocessed data.

    Reads the saved pickle and token map without reprocessing.
    Useful for quick sanity checks.
    """
    print("[verify] Loading preprocessed data ...")

    if not os.path.isfile(SEQUENCES_FILE):
        print(f"[verify] ERROR: Sequences file not found: {SEQUENCES_FILE}")
        print("[verify] Run preprocessing first:  python preprocess.py")
        return

    if not os.path.isfile(TOKEN_MAP_FILE):
        print(f"[verify] ERROR: Token map not found: {TOKEN_MAP_FILE}")
        return

    # Load sequences
    with open(SEQUENCES_FILE, "rb") as f:
        data = pickle.load(f)

    X = data["X"]
    y = data["y"]

    # Load token map
    token_to_int, int_to_token = load_token_map()

    file_size_mb = os.path.getsize(SEQUENCES_FILE) / (1024 * 1024)

    print()
    print("=" * 55)
    print("  Preprocessed Data -- Verification")
    print("=" * 55)
    print(f"  File:              {SEQUENCES_FILE}")
    print(f"  File size:         {file_size_mb:.1f} MB")
    print(f"  X shape:           {X.shape}")
    print(f"  y shape:           {y.shape}")
    print(f"  X dtype:           {X.dtype}")
    print(f"  Vocabulary size:   {len(token_to_int)}")
    print(f"  Sequence length:   {X.shape[1] if X.ndim == 2 else 'N/A'}")
    print(f"  Unique targets:    {len(np.unique(y))}")
    print()

    # Show a sample sequence decoded back to tokens
    if X.shape[0] > 0:
        sample_idx = 0
        sample_input = X[sample_idx]
        sample_target = y[sample_idx]

        print("  Sample sequence (first 10 tokens of input[0]):")
        sample_tokens = [int_to_token.get(int(idx), f"UNK_{idx}") for idx in sample_input[:10]]
        for j, tok in enumerate(sample_tokens):
            print(f"    [{j:2d}] {tok}")
        target_token = int_to_token.get(int(sample_target), f"UNK_{sample_target}")
        print(f"  Target: {target_token}")

    print("=" * 55)


# =======================================================================
# CLI Entry Point
# =======================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess MAESTRO MIDI files into training sequences.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python preprocess.py                     # Process all files with augmentation
  python preprocess.py --max-files 10      # Quick test with 10 files
  python preprocess.py --no-augment        # Skip 12-key transposition
  python preprocess.py --verify            # Inspect saved data (no reprocessing)
        """,
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Limit the number of MIDI files to process (default: all).",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable transposition augmentation (speeds up preprocessing).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Load and display stats for previously preprocessed data.",
    )

    args = parser.parse_args()

    print(f"[preprocess] Environment: {'Google Colab' if IN_COLAB else 'Local'}")
    print(f"[preprocess] Processed data dir: {PROCESSED_DIR}")
    print()

    if args.verify:
        verify_preprocessed_data()
    else:
        X, y = preprocess_dataset(
            max_files=args.max_files,
            augment=not args.no_augment,
        )
