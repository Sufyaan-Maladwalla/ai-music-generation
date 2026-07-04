"""
app.py -- Flask web server for AI Music Generation
Provides a beautiful web interface to generate, play, and visualize AI-composed music.
"""

import os
import sys
import json
import glob
import time
import threading
from datetime import datetime

from flask import Flask, render_template, request, jsonify, send_file, url_for

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config

app = Flask(__name__)
app.config["SECRET_KEY"] = "ai-music-gen-2024"

# Track generation status
generation_status = {"running": False, "progress": "", "error": None}


# =========================================================================
# Routes
# =========================================================================

@app.route("/")
def index():
    """Serve the main page."""
    # Gather existing generated files
    tracks = get_generated_tracks()
    model_ready = check_model_exists()
    return render_template(
        "index.html",
        tracks=tracks,
        model_ready=model_ready,
        config={
            "temperature": config.TEMPERATURE,
            "num_notes": config.NUM_NOTES_TO_GENERATE,
            "sequence_length": config.SEQUENCE_LENGTH,
            "lstm_units": config.LSTM_UNITS,
            "num_layers": config.NUM_LSTM_LAYERS,
            "embedding_dim": config.EMBEDDING_DIM,
            "dropout": config.DROPOUT_RATE,
            "vocab_size": 388,
            "dataset": "MAESTRO v3.0.0",
        },
    )


@app.route("/api/generate", methods=["POST"])
def api_generate():
    """Generate new music via API."""
    global generation_status

    if generation_status["running"]:
        return jsonify({"error": "Generation already in progress"}), 409

    data = request.get_json() or {}
    temperature = float(data.get("temperature", config.TEMPERATURE))
    num_notes = int(data.get("num_notes", config.NUM_NOTES_TO_GENERATE))

    # Clamp values
    temperature = max(0.1, min(2.0, temperature))
    num_notes = max(50, min(2000, num_notes))

    generation_status = {"running": True, "progress": "Starting...", "error": None}

    def run_generation():
        global generation_status
        try:
            generation_status["progress"] = "Loading model..."
            from generate import run_generation as gen_music

            generation_status["progress"] = "Generating music..."
            output_path = gen_music(
                temperature=temperature,
                num_notes=num_notes,
            )
            generation_status["progress"] = "Converting to audio..."

            # Try to convert to WAV
            wav_path = None
            try:
                from convert_to_audio import midi_to_wav
                wav_path = midi_to_wav(output_path)
            except Exception:
                pass  # WAV conversion is optional

            generation_status["progress"] = "Done!"
            generation_status["result"] = {
                "midi_path": output_path,
                "wav_path": wav_path,
                "filename": os.path.basename(output_path),
            }
        except Exception as e:
            generation_status["error"] = str(e)
        finally:
            generation_status["running"] = False

    thread = threading.Thread(target=run_generation, daemon=True)
    thread.start()

    return jsonify({"status": "started"})


@app.route("/api/status")
def api_status():
    """Check generation status."""
    return jsonify(generation_status)


@app.route("/api/tracks")
def api_tracks():
    """List all generated tracks."""
    return jsonify(get_generated_tracks())


@app.route("/api/download/<filename>")
def api_download(filename):
    """Download a generated file."""
    # Security: only allow files from output directory
    safe_name = os.path.basename(filename)
    file_path = os.path.join(config.OUTPUT_DIR, safe_name)

    if not os.path.exists(file_path):
        return jsonify({"error": "File not found"}), 404

    return send_file(file_path, as_attachment=True)


@app.route("/api/play/<filename>")
def api_play(filename):
    """Stream an audio file for playback."""
    safe_name = os.path.basename(filename)
    file_path = os.path.join(config.OUTPUT_DIR, safe_name)

    if not os.path.exists(file_path):
        return jsonify({"error": "File not found"}), 404

    mimetype = "audio/midi" if safe_name.endswith(".mid") else "audio/wav"
    return send_file(file_path, mimetype=mimetype)


# =========================================================================
# Helpers
# =========================================================================

def get_generated_tracks():
    """Get list of generated tracks with metadata."""
    tracks = []
    midi_files = sorted(
        glob.glob(os.path.join(config.OUTPUT_DIR, "*.mid")),
        key=os.path.getmtime,
        reverse=True,
    )
    for midi_path in midi_files:
        basename = os.path.basename(midi_path)
        wav_name = basename.replace(".mid", ".wav")
        wav_path = os.path.join(config.OUTPUT_DIR, wav_name)

        # Get file info
        stat = os.stat(midi_path)
        try:
            import pretty_midi
            pm = pretty_midi.PrettyMIDI(midi_path)
            duration = pm.get_end_time()
            num_notes = sum(len(inst.notes) for inst in pm.instruments)
        except Exception:
            duration = 0
            num_notes = 0

        tracks.append({
            "name": basename,
            "midi_url": f"/api/play/{basename}",
            "wav_url": f"/api/play/{wav_name}" if os.path.exists(wav_path) else None,
            "download_url": f"/api/download/{basename}",
            "duration": f"{int(duration // 60)}:{int(duration % 60):02d}",
            "duration_sec": round(duration, 1),
            "notes": num_notes,
            "size_kb": round(stat.st_size / 1024, 1),
            "created": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
        })

    return tracks


def check_model_exists():
    """Check if a trained model checkpoint exists."""
    patterns = [
        os.path.join(config.CHECKPOINT_DIR, "best_model.keras"),
        os.path.join(config.CHECKPOINT_DIR, "*.keras"),
        os.path.join(config.CHECKPOINT_DIR, "*.h5"),
    ]
    for pattern in patterns:
        if glob.glob(pattern):
            return True
    return False


# =========================================================================
# Main
# =========================================================================

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  AI Music Generation - Web Interface")
    print("=" * 50)
    print(f"  Open in browser: http://localhost:5000")
    print(f"  Model ready: {check_model_exists()}")
    print(f"  Generated tracks: {len(get_generated_tracks())}")
    print("=" * 50 + "\n")

    app.run(debug=True, host="0.0.0.0", port=5000)
