"""
config.py -- Central configuration for AI Music Generation
All hyperparameters, paths, and environment detection in one place.
"""

import os

# --- Environment Detection -------------------------------------------
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# --- Mount Google Drive (Colab only) ---------------------------------
def mount_drive():
    """Mount Google Drive if running on Colab."""
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
        print('[config] Google Drive mounted successfully')
    except Exception as e:
        print(f'[config] Warning: Could not mount Google Drive: {e}')
        print('[config] Checkpoints will be saved locally (may be lost on restart)')

if IN_COLAB:
    mount_drive()
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DRIVE_DIR = None

DATA_DIR = os.path.join(BASE_DIR, "data")
MAESTRO_DIR = os.path.join(DATA_DIR, "maestro-v3.0.0")

# When on Colab, save checkpoints/processed/output to Google Drive
if DRIVE_DIR:
    PROCESSED_DIR = os.path.join(DRIVE_DIR, "processed")
    CHECKPOINT_DIR = os.path.join(DRIVE_DIR, "checkpoints")
    OUTPUT_DIR = os.path.join(DRIVE_DIR, "output")
else:
    PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
    CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# --- Processed Data Files --------------------------------------------
SEQUENCES_FILE = os.path.join(PROCESSED_DIR, "note_sequences.pkl")
TOKEN_MAP_FILE = os.path.join(PROCESSED_DIR, "token_map.json")

# --- MAESTRO Dataset -------------------------------------------------
MAESTRO_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
MAESTRO_CSV_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.csv"

# --- Preprocessing Hyperparameters -----------------------------------
SEQUENCE_LENGTH = 50           # Number of tokens in each training sequence
TIME_SHIFT_BINS = 100          # Quantize time shifts to 10ms bins (0.01s - 1.0s)
VELOCITY_BINS = 32             # Quantize MIDI velocity (0-127) into 32 bins
TRANSPOSE_AUGMENT = True       # Augment data by transposing to all 12 keys
MAX_FILES = None               # None = use all files; set integer for quick testing

# --- Model Hyperparameters -------------------------------------------
EMBEDDING_DIM = 64             # Dimension of learned note embeddings
LSTM_UNITS = 256               # Units per LSTM layer
NUM_LSTM_LAYERS = 3            # Number of stacked LSTM layers
DROPOUT_RATE = 0.3             # Dropout between LSTM layers

# --- Training Hyperparameters ----------------------------------------
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.1         # 10% for validation
EARLY_STOP_PATIENCE = 15       # Stop if val_loss doesn't improve for 15 epochs
LR_REDUCE_PATIENCE = 5        # Halve LR if val_loss plateaus for 5 epochs
LR_REDUCE_FACTOR = 0.5

# --- Generation Hyperparameters --------------------------------------
TEMPERATURE = 0.85             # Sampling temperature (0.7-1.0 recommended)
NUM_NOTES_TO_GENERATE = 500    # ~2 minutes of music
SEED_LENGTH = SEQUENCE_LENGTH  # Use SEQUENCE_LENGTH tokens as seed

# --- Audio Conversion ------------------------------------------------
SOUNDFONT_PATH = os.path.join(BASE_DIR, "soundfonts", "FluidR3_GM.sf2")
DEFAULT_TEMPO = 120            # BPM for generated MIDI

# --- Create directories on import ------------------------------------
for dir_path in [DATA_DIR, PROCESSED_DIR, CHECKPOINT_DIR, OUTPUT_DIR]:
    os.makedirs(dir_path, exist_ok=True)


def print_config():
    """Print current configuration for verification."""
    print("=" * 60)
    print("AI Music Generation -- Configuration")
    print("=" * 60)
    print(f"  Environment:       {'Google Colab' if IN_COLAB else 'Local'}")
    print(f"  Base directory:    {BASE_DIR}")
    print(f"  Data directory:    {DATA_DIR}")
    print(f"  Sequence length:   {SEQUENCE_LENGTH}")
    print(f"  LSTM units:        {LSTM_UNITS} x {NUM_LSTM_LAYERS} layers")
    print(f"  Embedding dim:     {EMBEDDING_DIM}")
    print(f"  Dropout:           {DROPOUT_RATE}")
    print(f"  Batch size:        {BATCH_SIZE}")
    print(f"  Epochs:            {EPOCHS}")
    print(f"  Learning rate:     {LEARNING_RATE}")
    print(f"  Temperature:       {TEMPERATURE}")
    print(f"  Notes to generate: {NUM_NOTES_TO_GENERATE}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
