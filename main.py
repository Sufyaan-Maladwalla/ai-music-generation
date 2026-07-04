"""
main.py -- End-to-end CLI orchestrator for AI Music Generation

Unified entry point for every stage of the pipeline:
    download   -- fetch the MAESTRO dataset
    preprocess -- tokenize MIDI files into training sequences
    train      -- train the LSTM model
    generate   -- produce new music from a trained checkpoint
    convert    -- render a MIDI file to WAV audio
    play       -- play a MIDI file through system audio
    all        -- run the full pipeline end-to-end

Each subcommand lazily imports its module so that missing optional
dependencies (e.g. TensorFlow, pygame) only cause errors when the
relevant command is actually invoked.
"""

import argparse
import os
import sys
import time


# =======================================================================
# Banner
# =======================================================================

BANNER_LINES = [
    "+==========================================+",
    "|       ~  AI Music Generation  ~          |",
    "|     LSTM-Powered Music Composer          |",
    "+==========================================+",
]


def print_banner():
    """Display the project banner (ASCII-safe for all terminals)."""
    try:
        # Try the Unicode box-drawing version first
        lines = [
            "+" + "=" * 42 + "+",
            "|       \u266b  AI Music Generation  \u266b          |",
            "|     LSTM-Powered Music Composer          |",
            "+" + "=" * 42 + "+",
        ]
        print()
        for line in lines:
            print(line)
        print()
    except UnicodeEncodeError:
        # Pure ASCII fallback for restrictive encodings
        print()
        print("+==========================================+")
        print("|       ~  AI Music Generation  ~          |")
        print("|     LSTM-Powered Music Composer          |")
        print("+==========================================+")
        print()


# =======================================================================
# Subcommand Handlers
# =======================================================================

def cmd_download(args):
    """Download the MAESTRO dataset."""
    import download_dataset
    print("[main] Downloading MAESTRO dataset...")
    download_dataset.download_maestro()
    print("[main] [OK] Download complete")


def cmd_preprocess(args):
    """Preprocess MIDI files into token sequences."""
    import preprocess

    kwargs = {}
    if args.max_files is not None:
        kwargs["max_files"] = args.max_files

    print("[main] Preprocessing MIDI files...")
    preprocess.preprocess_dataset(
        augment=not args.no_augment,
        **kwargs,
    )
    print("[main] [OK] Preprocessing complete")


def cmd_train(args):
    """Train the LSTM model."""
    import train

    kwargs = {}
    if args.epochs is not None:
        kwargs['epochs'] = args.epochs
    if args.batch_size is not None:
        kwargs['batch_size'] = args.batch_size

    print('[main] Loading training data...')
    X, y = train.load_training_data()

    print('[main] Training model...')
    train.train_model(X, y, **kwargs)
    print('[main] [OK] Training complete')


def cmd_generate(args):
    """Generate new music from a trained model."""
    import generate

    output_path = generate.run_generation(
        temperature=args.temperature,
        num_notes=args.num_notes,
        output_name=args.output,
    )
    print(f"[main] [OK] Generated MIDI -> {output_path}")
    return output_path


def cmd_convert(args):
    """Convert a MIDI file to WAV audio."""
    import convert_to_audio

    if not args.input:
        print("[main] [ERROR] Please specify --input <midi_file>")
        sys.exit(1)

    result = convert_to_audio.midi_to_wav(args.input, wav_path=args.output)
    if result:
        print(f"[main] [OK] WAV saved -> {result}")
    else:
        print("[main] [ERROR] Conversion failed")
        sys.exit(1)


def cmd_play(args):
    """Play a MIDI file through system audio."""
    import convert_to_audio

    if not args.input:
        print("[main] [ERROR] Please specify --input <midi_file>")
        sys.exit(1)

    convert_to_audio.play_midi(args.input)


def cmd_all(args):
    """Run the full pipeline: download -> preprocess -> train -> generate."""
    steps = [
        ("1/4", "Download",   cmd_download),
        ("2/4", "Preprocess", cmd_preprocess),
        ("3/4", "Train",      cmd_train),
        ("4/4", "Generate",   cmd_generate),
    ]

    total_start = time.time()

    for step_num, step_name, step_fn in steps:
        print()
        print("=" * 60)
        print(f"  [{step_num}]  {step_name}")
        print("=" * 60)
        step_start = time.time()

        step_fn(args)

        elapsed = time.time() - step_start
        print(f"  +-- {step_name} finished in {elapsed:.1f}s")

    total_elapsed = time.time() - total_start
    print()
    print("=" * 60)
    print(f"  [OK] Full pipeline complete in {total_elapsed:.1f}s "
          f"({total_elapsed / 60:.1f} min)")
    print("=" * 60)


# =======================================================================
# Argument Parser
# =======================================================================

def build_parser():
    """Build the argparse parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="ai-music",
        description="AI Music Generation -- LSTM-Powered Music Composer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Quick start:\n"
            "  python main.py all                    "
            "  # Full pipeline\n"
            "  python main.py generate --temperature 0.7  "
            "  # Creative generation\n"
            "  python main.py convert --input output/generated.mid  "
            "  # MIDI -> WAV\n"
        ),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        title="commands",
        description="Use 'python main.py <command> --help' for details.",
    )

    # -- download ------------------------------------------------------
    subparsers.add_parser(
        "download",
        help="Download the MAESTRO MIDI dataset",
    )

    # -- preprocess ----------------------------------------------------
    sp_pre = subparsers.add_parser(
        "preprocess",
        help="Preprocess MIDI files into token sequences",
    )
    sp_pre.add_argument(
        "--max-files", type=int, default=None,
        help="Maximum number of MIDI files to process (default: all).",
    )
    sp_pre.add_argument(
        "--no-augment", action="store_true",
        help="Disable data augmentation (transposition to all keys).",
    )

    # -- train ---------------------------------------------------------
    sp_train = subparsers.add_parser(
        "train",
        help="Train the LSTM model",
    )
    sp_train.add_argument(
        "--epochs", type=int, default=None,
        help="Number of training epochs (default: from config).",
    )
    sp_train.add_argument(
        "--batch-size", type=int, default=None,
        help="Training batch size (default: from config).",
    )
    sp_train.add_argument(
        "--resume", action="store_true",
        help="Resume training from the latest checkpoint.",
    )

    # -- generate ------------------------------------------------------
    sp_gen = subparsers.add_parser(
        "generate",
        help="Generate new music from a trained model",
    )
    sp_gen.add_argument(
        "--temperature", type=float, default=0.85,
        help="Sampling temperature (default: 0.85).",
    )
    sp_gen.add_argument(
        "--num-notes", type=int, default=500,
        help="Number of tokens to generate (default: 500).",
    )
    sp_gen.add_argument(
        "--output", type=str, default=None,
        help="Output MIDI filename.",
    )

    # -- convert -------------------------------------------------------
    sp_conv = subparsers.add_parser(
        "convert",
        help="Convert a MIDI file to WAV audio",
    )
    sp_conv.add_argument(
        "--input", type=str, required=True,
        help="Path to the input MIDI file.",
    )
    sp_conv.add_argument(
        "--output", type=str, default=None,
        help="Path for the output WAV file.",
    )

    # -- play ----------------------------------------------------------
    sp_play = subparsers.add_parser(
        "play",
        help="Play a MIDI file through system audio",
    )
    sp_play.add_argument(
        "--input", type=str, required=True,
        help="Path to the MIDI file to play.",
    )

    # -- all ------------------------------------------------------------
    sp_all = subparsers.add_parser(
        "all",
        help="Run the full pipeline: download -> preprocess -> train -> generate",
    )
    # Inherit common flags so 'all' can pass them through
    sp_all.add_argument(
        "--max-files", type=int, default=None,
        help="Maximum MIDI files to preprocess.",
    )
    sp_all.add_argument(
        "--no-augment", action="store_true",
        help="Disable data augmentation.",
    )
    sp_all.add_argument(
        "--epochs", type=int, default=None,
        help="Training epochs.",
    )
    sp_all.add_argument(
        "--batch-size", type=int, default=None,
        help="Training batch size.",
    )
    sp_all.add_argument(
        "--resume", action="store_true",
        help="Resume training from checkpoint.",
    )
    sp_all.add_argument(
        "--temperature", type=float, default=0.85,
        help="Generation sampling temperature.",
    )
    sp_all.add_argument(
        "--num-notes", type=int, default=500,
        help="Tokens to generate.",
    )
    sp_all.add_argument(
        "--output", type=str, default=None,
        help="Output MIDI filename.",
    )

    return parser


# =======================================================================
# Main
# =======================================================================

def main():
    """Parse arguments, print config, and dispatch to the right handler."""
    print_banner()

    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Print current configuration before any action
    import config
    config.print_config()
    print()

    # Dispatch table
    dispatch = {
        "download":   cmd_download,
        "preprocess": cmd_preprocess,
        "train":      cmd_train,
        "generate":   cmd_generate,
        "convert":    cmd_convert,
        "play":       cmd_play,
        "all":        cmd_all,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        print(f"[main] Unknown command: {args.command}")
        parser.print_help()
        sys.exit(1)

    handler(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[main] Interrupted by user. Exiting gracefully...")
        sys.exit(0)
    except FileNotFoundError as e:
        print(f"\n[main] [ERROR] File not found: {e}")
        print("[main]   Have you run the previous pipeline steps?")
        sys.exit(1)
    except ImportError as e:
        print(f"\n[main] [ERROR] Missing dependency: {e}")
        print("[main]   Install with: pip install -r requirements.txt")
        sys.exit(1)
