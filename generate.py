"""
generate.py -- Generate new music from a trained LSTM model

Takes a trained model checkpoint and produces novel MIDI compositions by
autoregressively sampling tokens with temperature-controlled randomness.
The generated token stream is then converted back into a standard MIDI file.
"""

import os
import pickle
import argparse
import numpy as np
from datetime import datetime

from config import (
    SEQUENCE_LENGTH, SEQUENCES_FILE, OUTPUT_DIR,
    NUM_NOTES_TO_GENERATE, TEMPERATURE, DEFAULT_TEMPO, IN_COLAB,
)
from utils import (
    sample_with_temperature, load_token_map, bin_to_velocity,
    print_sequence_stats,
)


# =======================================================================
# Token Generation
# =======================================================================

def generate_music(model, token_to_int, int_to_token, seed_sequence=None,
                   num_notes=None, temperature=None):
    """
    Generate a sequence of music tokens from a trained model.

    Uses autoregressive generation with a sliding window: at each step,
    the model predicts the next token distribution, a token is sampled
    via temperature scaling, and the window advances by one position.

    Args:
        model: Trained Keras model that accepts (1, SEQUENCE_LENGTH) input
               and outputs a probability distribution over the vocabulary.
        token_to_int: dict mapping token strings -> integer indices.
        int_to_token: dict mapping integer indices -> token strings.
        seed_sequence: Optional numpy array of integer-encoded tokens
                       with shape (SEQUENCE_LENGTH,). If None, a random
                       seed is drawn from the training data.
        num_notes: Number of tokens to generate. Defaults to
                   config.NUM_NOTES_TO_GENERATE (500).
        temperature: Sampling temperature (float). Lower values produce
                     more conservative output; higher values add variety.
                     Defaults to config.TEMPERATURE (0.85).

    Returns:
        List[str]: Generated token strings, e.g.
                   ["VELOCITY_20", "NOTE_ON_60", "TIME_SHIFT_10", ...].
    """
    # Apply defaults from config
    if num_notes is None:
        num_notes = NUM_NOTES_TO_GENERATE
    if temperature is None:
        temperature = TEMPERATURE

    # -- Load a seed sequence from training data if none provided ------
    if seed_sequence is None:
        print("[generate] No seed provided -- loading training data for a random seed...")
        if not os.path.exists(SEQUENCES_FILE):
            raise FileNotFoundError(
                f"Training sequences not found at {SEQUENCES_FILE}. "
                "Run preprocessing first (python preprocess.py)."
            )
        with open(SEQUENCES_FILE, "rb") as f:
            data = pickle.load(f)

        # The pickle stores {"X": ..., "y": ...} dict or (X, y) tuple
        if isinstance(data, dict):
            X = data["X"]
        elif isinstance(data, tuple):
            X = data[0]
        elif isinstance(data, list):
            X = np.array(data)
        else:
            X = data

        # Pick a random row as seed
        seed_idx = np.random.randint(0, len(X))
        seed_sequence = X[seed_idx]
        print(f"[generate] Using random seed (index {seed_idx}) "
              f"with {len(seed_sequence)} tokens")

    # -- Autoregressive generation loop --------------------------------
    # Import tqdm with a fallback for environments without it
    try:
        from tqdm import tqdm
    except ImportError:
        # Minimal fallback that mimics the tqdm interface
        def tqdm(iterable, **kwargs):
            total = kwargs.get("total", None)
            desc = kwargs.get("desc", "")
            for i, item in enumerate(iterable):
                if total and (i % max(total // 20, 1) == 0):
                    print(f"\r{desc} {i}/{total}", end="", flush=True)
                yield item
            print()  # newline at end

    generated_tokens = []
    current_sequence = seed_sequence.copy()  # shape: (SEQUENCE_LENGTH,)

    print(f"[generate] Generating {num_notes} tokens at temperature={temperature:.2f}...")

    for i in tqdm(range(num_notes), desc="Generating", unit="token"):
        # Reshape for model input: (1, SEQUENCE_LENGTH)
        input_seq = np.reshape(current_sequence, (1, len(current_sequence)))

        # Predict next token probabilities
        predictions = model.predict(input_seq, verbose=0)[0]

        # Sample with temperature
        next_index = sample_with_temperature(predictions, temperature)

        # Append the decoded token string
        generated_tokens.append(int_to_token[next_index])

        # Slide window: drop the oldest token, append the new one
        current_sequence = np.append(current_sequence[1:], next_index)

    print(f"[generate] [OK] Generated {len(generated_tokens)} tokens")
    print_sequence_stats(generated_tokens)
    return generated_tokens


# =======================================================================
# Token-to-MIDI Conversion
# =======================================================================

def tokens_to_midi(tokens, output_path, tempo=None):
    """
    Convert a list of event tokens back into a MIDI file.

    Walks through the token stream chronologically, maintaining a virtual
    clock and a table of currently-sounding notes. Produces a standard
    MIDI file written to *output_path*.

    Token semantics:
        TIME_SHIFT_{n}  -- advance the clock by n x 10 ms
        VELOCITY_{b}    -- set the current velocity from bin b
        NOTE_ON_{p}     -- start a note at pitch p
        NOTE_OFF_{p}    -- end the note at pitch p

    Args:
        tokens: List[str] of token strings produced by generate_music().
        output_path: Filesystem path for the resulting .mid file.
        tempo: BPM for the MIDI file. Defaults to config.DEFAULT_TEMPO.

    Returns:
        pretty_midi.PrettyMIDI: The constructed MIDI object.
    """
    import pretty_midi

    if tempo is None:
        tempo = DEFAULT_TEMPO

    # Create MIDI object and a piano instrument
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    piano = pretty_midi.Instrument(program=0, name="AI Piano")

    # -- State variables -----------------------------------------------
    current_time = 0.0       # virtual playback clock (seconds)
    current_velocity = 80    # MIDI velocity for upcoming notes (0-127)
    # Dict of currently-sounding notes: pitch -> (start_time, velocity)
    active_notes = {}

    for token in tokens:
        if token.startswith("TIME_SHIFT_"):
            # Advance clock by n x 10 ms
            steps = int(token.split("_")[-1])
            current_time += steps * 0.01

        elif token.startswith("VELOCITY_"):
            # Update velocity for subsequent NOTE_ON events
            vel_bin = int(token.split("_")[-1])
            current_velocity = bin_to_velocity(vel_bin)

        elif token.startswith("NOTE_ON_"):
            pitch = int(token.split("_")[-1])
            # If this pitch is already active, close the old note first
            # to prevent overlapping notes on the same pitch
            if pitch in active_notes:
                start_time, velocity = active_notes.pop(pitch)
                # Ensure note has minimum duration (10 ms)
                end_time = max(current_time, start_time + 0.01)
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=start_time,
                    end=end_time,
                )
                piano.notes.append(note)
            # Record the new note-on
            active_notes[pitch] = (current_time, current_velocity)

        elif token.startswith("NOTE_OFF_"):
            pitch = int(token.split("_")[-1])
            if pitch in active_notes:
                start_time, velocity = active_notes.pop(pitch)
                # Ensure note has minimum duration
                end_time = max(current_time, start_time + 0.01)
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=start_time,
                    end=end_time,
                )
                piano.notes.append(note)
            # else: NOTE_OFF without matching NOTE_ON -- silently skip

    # -- Close any notes still ringing at the end ----------------------
    for pitch, (start_time, velocity) in active_notes.items():
        end_time = max(current_time + 0.5, start_time + 0.01)
        note = pretty_midi.Note(
            velocity=velocity,
            pitch=pitch,
            start=start_time,
            end=end_time,
        )
        piano.notes.append(note)

    # Sort notes by start time for a clean MIDI file
    piano.notes.sort(key=lambda n: n.start)
    midi.instruments.append(piano)

    # -- Save and report -----------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    midi.write(output_path)

    total_duration = midi.get_end_time()
    num_notes = len(piano.notes)
    print(f"\n{'-' * 50}")
    print(f"  MIDI Summary")
    print(f"{'-' * 50}")
    print(f"  Output file:   {output_path}")
    print(f"  Notes:         {num_notes}")
    print(f"  Duration:      {total_duration:.1f}s "
          f"({int(total_duration // 60)}m {total_duration % 60:.1f}s)")
    print(f"  Tempo:         {tempo} BPM")
    print(f"{'-' * 50}\n")

    return midi


# =======================================================================
# High-Level Generation Pipeline
# =======================================================================

def run_generation(temperature=None, num_notes=None, output_name=None,
                   seed_index=None):
    """
    End-to-end generation: load model -> generate tokens -> write MIDI.

    This is the main entry point called by the CLI and by main.py. It
    orchestrates model loading, token generation, and MIDI conversion.

    Args:
        temperature: Sampling temperature (float). Defaults to config value.
        num_notes: Number of tokens to generate. Defaults to config value.
        output_name: Filename for the output MIDI (placed in OUTPUT_DIR).
                     Defaults to 'generated_{timestamp}.mid'.
        seed_index: Optional integer index into the training data to use
                    as the seed sequence. If None, a random seed is chosen.

    Returns:
        str: Absolute path to the generated MIDI file.
    """
    # -- Lazy import to avoid crashing if TensorFlow is absent ---------
    from model import load_trained_model

    print("[generate] Loading trained model...")
    model = load_trained_model()
    print("[generate] [OK] Model loaded")

    # Load the token vocabulary
    token_to_int, int_to_token = load_token_map()

    # -- Optionally select a specific seed -----------------------------
    seed_sequence = None
    if seed_index is not None:
        print(f"[generate] Loading seed at index {seed_index}...")
        with open(SEQUENCES_FILE, "rb") as f:
            data = pickle.load(f)
        X = data[0] if isinstance(data, tuple) else data
        if seed_index < 0 or seed_index >= len(X):
            raise IndexError(
                f"seed_index {seed_index} is out of range "
                f"(dataset has {len(X)} sequences)"
            )
        seed_sequence = X[seed_index]

    # -- Generate ------------------------------------------------------
    generated_tokens = generate_music(
        model, token_to_int, int_to_token,
        seed_sequence=seed_sequence,
        num_notes=num_notes,
        temperature=temperature,
    )

    # -- Build output path ---------------------------------------------
    if output_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = f"generated_{timestamp}.mid"

    # Ensure the filename lives inside OUTPUT_DIR
    if not os.path.isabs(output_name):
        output_path = os.path.join(OUTPUT_DIR, output_name)
    else:
        output_path = output_name

    # -- Convert to MIDI -----------------------------------------------
    tokens_to_midi(generated_tokens, output_path)

    print(f"[generate] [OK] MIDI saved -> {output_path}")
    return output_path


# =======================================================================
# CLI Entry Point
# =======================================================================

def parse_args():
    """Parse command-line arguments for standalone generation."""
    parser = argparse.ArgumentParser(
        description="Generate music from a trained LSTM model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python generate.py\n"
            "  python generate.py --temperature 0.7 --num-notes 300\n"
            "  python generate.py --output my_song.mid --seed-index 42\n"
        ),
    )
    parser.add_argument(
        "--temperature", type=float, default=0.85,
        help="Sampling temperature (default: 0.85). "
             "Lower = safer; higher = more creative.",
    )
    parser.add_argument(
        "--num-notes", type=int, default=500,
        help="Number of tokens to generate (default: 500, ~2 min of music).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output MIDI filename (saved in output/ directory).",
    )
    parser.add_argument(
        "--seed-index", type=int, default=None,
        help="Index into training data to use as seed sequence.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_path = run_generation(
        temperature=args.temperature,
        num_notes=args.num_notes,
        output_name=args.output,
        seed_index=args.seed_index,
    )
    print(f"\n[OK] Generation complete! File: {output_path}")
