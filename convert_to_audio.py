"""
convert_to_audio.py -- Convert MIDI files to WAV audio and play them back

Provides three capabilities:
    1. MIDI -> WAV conversion via FluidSynth (midi2audio or CLI fallback)
    2. Direct MIDI playback via pygame
    3. Soundfont download assistance

Requires a SoundFont (.sf2) file for WAV conversion. The default path is
configured in config.SOUNDFONT_PATH.
"""

import os
import subprocess
import argparse

from config import OUTPUT_DIR, SOUNDFONT_PATH, BASE_DIR, IN_COLAB


# =====================================================================
# MIDI -> WAV Conversion
# =====================================================================

def midi_to_wav(midi_path, wav_path=None, soundfont_path=None):
    """
    Convert a MIDI file to WAV audio.

    Attempts two methods in order:
        1. midi2audio Python library (wraps FluidSynth)
        2. Direct fluidsynth CLI invocation

    Args:
        midi_path: Path to the source .mid file.
        wav_path: Path for the output .wav file. If None, the MIDI
                  filename is reused with a .wav extension, placed in
                  config.OUTPUT_DIR.
        soundfont_path: Path to a .sf2 SoundFont file. Defaults to
                        config.SOUNDFONT_PATH.

    Returns:
        str: Path to the generated WAV file on success, or None on failure.
    """
    # -- Resolve defaults ----------------------------------------------
    if soundfont_path is None:
        soundfont_path = SOUNDFONT_PATH

    if wav_path is None:
        midi_basename = os.path.splitext(os.path.basename(midi_path))[0]
        wav_path = os.path.join(OUTPUT_DIR, f"{midi_basename}.wav")

    os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)

    # -- Validate inputs ----------------------------------------------
    if not os.path.exists(midi_path):
        print(f"[convert] [ERROR] MIDI file not found: {midi_path}")
        return None

    if not os.path.exists(soundfont_path):
        print(f"[convert] [ERROR] SoundFont not found: {soundfont_path}")
        print("[convert]   Run: python convert_to_audio.py --download-soundfont")
        return None

    # -- Method 1: midi2audio library ----------------------------------
    try:
        from midi2audio import FluidSynth

        print(f"[convert] Converting via midi2audio (FluidSynth)...")
        print(f"[convert]   MIDI:      {midi_path}")
        print(f"[convert]   SoundFont: {soundfont_path}")
        print(f"[convert]   Output:    {wav_path}")

        fs = FluidSynth(soundfont_path)
        fs.midi_to_audio(midi_path, wav_path)

        if os.path.exists(wav_path):
            size_mb = os.path.getsize(wav_path) / (1024 * 1024)
            print(f"[convert] [OK] WAV saved -> {wav_path} ({size_mb:.1f} MB)")
            return wav_path
        else:
            print("[convert] [ERROR] midi2audio ran but WAV file was not created")
            raise RuntimeError("midi2audio produced no output")

    except ImportError:
        print("[convert] midi2audio not installed, trying CLI fallback...")
    except Exception as e:
        print(f"[convert] midi2audio failed: {e}")
        print("[convert] Trying CLI fallback...")

    # -- Method 2: direct FluidSynth CLI -------------------------------
    try:
        print(f"[convert] Converting via fluidsynth CLI...")
        cmd = [
            "fluidsynth",
            "-ni",                    # non-interactive, no shell
            soundfont_path,
            midi_path,
            "-F", wav_path,           # render to file
            "-r", "44100",            # sample rate
        ]
        print(f"[convert]   Command: {' '.join(cmd)}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode == 0 and os.path.exists(wav_path):
            size_mb = os.path.getsize(wav_path) / (1024 * 1024)
            print(f"[convert] [OK] WAV saved -> {wav_path} ({size_mb:.1f} MB)")
            return wav_path
        else:
            print(f"[convert] [ERROR] fluidsynth exited with code {result.returncode}")
            if result.stderr:
                print(f"[convert]   stderr: {result.stderr.strip()}")
            raise RuntimeError("fluidsynth CLI failed")

    except FileNotFoundError:
        print("[convert] [ERROR] fluidsynth CLI not found on PATH")
    except subprocess.TimeoutExpired:
        print("[convert] [ERROR] fluidsynth timed out after 120 seconds")
    except Exception as e:
        print(f"[convert] [ERROR] fluidsynth CLI failed: {e}")

    # -- Both methods failed -------------------------------------------
    print()
    print("=" * 60)
    print("  FluidSynth is required for MIDI -> WAV conversion.")
    print("=" * 60)
    print()
    print("  Install options:")
    print()
    print("  * pip install midi2audio")
    print()
    print("  * Windows:  choco install fluidsynth")
    print("              scoop install fluidsynth")
    print("  * macOS:    brew install fluid-synth")
    print("  * Ubuntu:   sudo apt-get install fluidsynth")
    print("  * Colab:    !apt-get install -y fluidsynth")
    print()
    print("  You also need a SoundFont (.sf2) file. See:")
    print("    python convert_to_audio.py --download-soundfont")
    print()
    return None


# =====================================================================
# MIDI Playback
# =====================================================================

def play_midi(midi_path):
    """
    Play a MIDI file through the system audio output.

    Uses pygame.mixer for playback. Falls back to a helpful error
    message if pygame is not installed or audio is unavailable
    (e.g. headless server, Colab).

    Args:
        midi_path: Path to the .mid file to play.

    Returns:
        bool: True if playback completed, False otherwise.
    """
    if not os.path.exists(midi_path):
        print(f"[play] [ERROR] File not found: {midi_path}")
        return False

    # Colab / headless environments have no audio device
    if IN_COLAB:
        print("[play] Direct MIDI playback is not supported in Google Colab.")
        print("[play] Convert to WAV first, then use IPython.display.Audio():")
        print(f'         from IPython.display import Audio, display')
        print(f'         display(Audio("{midi_path.replace(".mid", ".wav")}"))')
        return False

    try:
        import pygame

        print(f"[play] Playing: {midi_path}")
        print("[play] Press Ctrl+C to stop.")

        pygame.mixer.init()
        pygame.mixer.music.load(midi_path)
        pygame.mixer.music.play()

        # Block until playback finishes or user interrupts
        try:
            while pygame.mixer.music.get_busy():
                pygame.time.wait(100)
        except KeyboardInterrupt:
            pygame.mixer.music.stop()
            print("\n[play] Playback stopped by user.")

        pygame.mixer.quit()
        print("[play] [OK] Playback complete")
        return True

    except ImportError:
        print("[play] [ERROR] pygame is not installed.")
        print("[play]   Install with: pip install pygame")
        return False
    except Exception as e:
        print(f"[play] [ERROR] Playback failed: {e}")
        print("[play]   This may happen on headless systems without audio.")
        print("[play]   Try converting to WAV instead:")
        print(f"[play]     python convert_to_audio.py --input {midi_path}")
        return False


# =====================================================================
# SoundFont Download Helper
# =====================================================================

def download_soundfont(output_dir=None):
    """
    Check for a SoundFont file and provide download instructions.

    A SoundFont (.sf2) is required for high-quality MIDI -> WAV rendering.
    This function checks whether one exists at config.SOUNDFONT_PATH and,
    if not, prints clear download instructions.

    Args:
        output_dir: Directory to place the SoundFont in. Defaults to
                    the 'soundfonts/' subdirectory under BASE_DIR.

    Returns:
        str | None: Path to the SoundFont if it exists, else None.
    """
    if output_dir is None:
        output_dir = os.path.join(BASE_DIR, "soundfonts")

    sf_path = os.path.join(output_dir, "FluidR3_GM.sf2")

    # Check default config path and the explicit path
    for path in [SOUNDFONT_PATH, sf_path]:
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"[soundfont] [OK] SoundFont found: {path} ({size_mb:.1f} MB)")
            return path

    # -- Not found -- print instructions --------------------------------
    os.makedirs(output_dir, exist_ok=True)

    print()
    print("=" * 60)
    print("  SoundFont (.sf2) Required")
    print("=" * 60)
    print()
    print("  A SoundFont file is needed to render MIDI as audio.")
    print("  We recommend FluidR3_GM.sf2 (141 MB, General MIDI).")
    print()
    print("  Download options:")
    print()
    print("  1. FluidR3_GM (recommended):")
    print("     https://member.keymusician.com/Member/FluidR3_GM/")
    print(f"     Save to: {sf_path}")
    print()
    print("  2. MuseScore GeneralUser GS:")
    print("     https://ftp.osuosl.org/pub/musescore/soundfont/")
    print("            MuseScore_General/MuseScore_General.sf2")
    print()
    print("  3. Via package manager:")
    print("     * Ubuntu: sudo apt-get install fluid-soundfont-gm")
    print("       Then: cp /usr/share/sounds/sf2/FluidR3_GM.sf2"
          f" {output_dir}/")
    print("     * macOS:  brew install fluid-synth  (includes a soundfont)")
    print()
    print("  4. Google Colab (quick start):")
    print("     !apt-get install -y fluid-soundfont-gm")
    print("     !cp /usr/share/sounds/sf2/FluidR3_GM.sf2"
          f" {output_dir}/")
    print()
    print(f"  Expected path: {SOUNDFONT_PATH}")
    print()
    return None


# =====================================================================
# CLI Entry Point
# =====================================================================

def parse_args():
    """Parse command-line arguments for audio conversion."""
    parser = argparse.ArgumentParser(
        description="Convert MIDI to WAV audio or play MIDI files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python convert_to_audio.py --input output/generated.mid\n"
            "  python convert_to_audio.py --input output/generated.mid "
            "--output my_song.wav\n"
            "  python convert_to_audio.py --play --input output/generated.mid\n"
            "  python convert_to_audio.py --download-soundfont\n"
        ),
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to the input MIDI file.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path for the output WAV file "
             "(default: same name with .wav extension).",
    )
    parser.add_argument(
        "--play", action="store_true",
        help="Play the MIDI file instead of converting.",
    )
    parser.add_argument(
        "--download-soundfont", action="store_true",
        help="Show instructions for downloading a SoundFont.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.download_soundfont:
        download_soundfont()

    elif args.play:
        if not args.input:
            print("[convert] [ERROR] Please specify --input <midi_file>")
        else:
            play_midi(args.input)

    elif args.input:
        result = midi_to_wav(args.input, wav_path=args.output)
        if result:
            print(f"\n[OK] Conversion complete! File: {result}")
        else:
            print("\n[ERROR] Conversion failed. See messages above for help.")

    else:
        print("[convert] No action specified. Use --help for usage info.")
