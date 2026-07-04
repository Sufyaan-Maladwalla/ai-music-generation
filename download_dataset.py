"""
download_dataset.py -- Download the MAESTRO v3.0.0 dataset (MIDI only)

Downloads the ~57MB MIDI-only zip from Google's Magenta storage,
extracts it, and fetches the companion CSV for train/val/test splits.

Usage:
    python download_dataset.py
"""

import csv
import glob
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

from config import DATA_DIR, MAESTRO_DIR, MAESTRO_URL, MAESTRO_CSV_URL, IN_COLAB

# tqdm is optional but strongly recommended -- falls back to a simple counter
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# =======================================================================
# Download Helpers
# =======================================================================

class _DownloadProgressBar:
    """Hook-based progress reporter for urllib.request.urlretrieve."""

    def __init__(self, desc="Downloading"):
        self.pbar = None
        self.desc = desc

    def __call__(self, block_num, block_size, total_size):
        if tqdm is not None:
            # Initialise on the first callback
            if self.pbar is None:
                self.pbar = tqdm(
                    total=total_size if total_size > 0 else None,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=self.desc,
                )
            downloaded = block_num * block_size
            self.pbar.update(block_size)
            if total_size > 0 and downloaded >= total_size:
                self.pbar.close()
        else:
            # Minimal fallback: print a dot every ~1 MB
            if block_num % max(1, (1024 * 1024 // block_size)) == 0:
                downloaded_mb = (block_num * block_size) / (1024 * 1024)
                if total_size > 0:
                    pct = min(100, downloaded_mb / (total_size / (1024 * 1024)) * 100)
                    print(f"\r  {self.desc}: {downloaded_mb:.1f} MB / "
                          f"{total_size / (1024 * 1024):.1f} MB ({pct:.0f}%)",
                          end="", flush=True)
                else:
                    print(f"\r  {self.desc}: {downloaded_mb:.1f} MB", end="", flush=True)


def _safe_download(url, dest_path, desc="Downloading"):
    """
    Download *url* to *dest_path* with progress reporting.

    Downloads to a temporary file first and renames on success so a
    partial file is never left behind if the connection drops.
    """
    tmp_fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(dest_path))
    os.close(tmp_fd)

    try:
        urllib.request.urlretrieve(url, tmp_path, _DownloadProgressBar(desc))
        print()  # newline after progress bar
        shutil.move(tmp_path, dest_path)
    except Exception:
        # Clean up the partial temp file on failure
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


# =======================================================================
# Core Functions
# =======================================================================

def download_maestro(data_dir=None):
    """
    Download and extract the MAESTRO v3.0.0 MIDI-only dataset.

    Steps:
        1. Skip entirely if MAESTRO_DIR already exists.
        2. Download the MIDI zip (~57 MB) from Google storage.
        3. Extract the zip into DATA_DIR.
        4. Download the CSV metadata (train/validation/test splits).
        5. Print a summary of how many MIDI files were found.

    Args:
        data_dir: Override directory to download into (defaults to config.DATA_DIR).

    Raises:
        RuntimeError: If the zip is corrupt or extraction fails.
        urllib.error.URLError: If the network is unreachable.
    """
    target_data_dir = data_dir if data_dir is not None else DATA_DIR
    maestro_dir = os.path.join(target_data_dir, "maestro-v3.0.0")

    # -- 1. Check for existing dataset --------------------------------
    if os.path.isdir(maestro_dir):
        midi_count = len(glob.glob(os.path.join(maestro_dir, "**", "*.mid*"), recursive=True))
        print(f"[download] MAESTRO directory already exists: {maestro_dir}")
        print(f"[download] Found {midi_count} MIDI files -- skipping download.")
        return

    os.makedirs(target_data_dir, exist_ok=True)
    zip_path = os.path.join(target_data_dir, "maestro-v3.0.0-midi.zip")

    # -- 2. Download the MIDI zip -------------------------------------
    print(f"[download] Downloading MAESTRO v3.0.0 MIDI-only zip (~57 MB)...")
    print(f"[download] URL: {MAESTRO_URL}")
    try:
        _safe_download(MAESTRO_URL, zip_path, desc="maestro-v3.0.0-midi.zip")
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Network error while downloading MAESTRO dataset: {e}\n"
            "Check your internet connection and try again."
        ) from e

    # -- 3. Extract the zip -------------------------------------------
    print(f"[download] Extracting to {target_data_dir} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Quick corruption check
            bad_file = zf.testzip()
            if bad_file is not None:
                raise zipfile.BadZipFile(f"Corrupt entry in zip: {bad_file}")
            zf.extractall(target_data_dir)
    except zipfile.BadZipFile as e:
        # Remove the corrupt download so the user can retry
        if os.path.exists(zip_path):
            os.remove(zip_path)
        raise RuntimeError(
            f"Downloaded zip is corrupt: {e}\n"
            "The partial file has been removed -- please re-run the script."
        ) from e

    # Clean up the zip to save disk space
    os.remove(zip_path)
    print(f"[download] Extraction complete -- zip removed to save space.")

    # -- 4. Download CSV metadata -------------------------------------
    csv_path = os.path.join(maestro_dir, "maestro-v3.0.0.csv")
    if not os.path.isfile(csv_path):
        print(f"[download] Downloading CSV metadata for train/val/test splits ...")
        try:
            _safe_download(MAESTRO_CSV_URL, csv_path, desc="maestro-v3.0.0.csv")
        except urllib.error.URLError as e:
            print(f"[download] WARNING: Could not download CSV metadata: {e}")
            print("[download] You can still use all MIDI files without splits.")

    # -- 5. Print summary ---------------------------------------------
    midi_files = glob.glob(os.path.join(maestro_dir, "**", "*.mid*"), recursive=True)
    total_size_mb = sum(os.path.getsize(f) for f in midi_files) / (1024 * 1024)

    print()
    print("=" * 55)
    print("  MAESTRO v3.0.0 -- Download Summary")
    print("=" * 55)
    print(f"  Location:     {maestro_dir}")
    print(f"  MIDI files:   {len(midi_files)}")
    print(f"  Total size:   {total_size_mb:.1f} MB")
    print(f"  CSV metadata: {'[OK]' if os.path.isfile(csv_path) else '[FAIL]'}")
    print("=" * 55)
    print()


def get_midi_files(split=None):
    """
    Return a list of absolute paths to MIDI files in the MAESTRO dataset.

    Args:
        split: Optional string -- one of 'train', 'validation', 'test'.
               If None, all MIDI files are returned via recursive glob.

    Returns:
        List of absolute file paths (str).

    Raises:
        FileNotFoundError: If MAESTRO_DIR does not exist (dataset not downloaded).
        ValueError: If an invalid split name is provided.
    """
    if not os.path.isdir(MAESTRO_DIR):
        raise FileNotFoundError(
            f"MAESTRO directory not found: {MAESTRO_DIR}\n"
            "Run download_maestro() first, or `python download_dataset.py`."
        )

    # -- Return all files (no split filtering) ------------------------
    if split is None:
        midi_files = (
            glob.glob(os.path.join(MAESTRO_DIR, "**", "*.midi"), recursive=True)
            + glob.glob(os.path.join(MAESTRO_DIR, "**", "*.mid"), recursive=True)
        )
        # Deduplicate (in case a file matches both patterns) and sort
        midi_files = sorted(set(os.path.abspath(f) for f in midi_files))
        return midi_files

    # -- Filter by split using CSV metadata ---------------------------
    valid_splits = {"train", "validation", "test"}
    if split not in valid_splits:
        raise ValueError(
            f"Invalid split '{split}'. Choose from: {valid_splits}"
        )

    csv_path = os.path.join(MAESTRO_DIR, "maestro-v3.0.0.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"CSV metadata not found: {csv_path}\n"
            "Re-run download_maestro() to fetch the CSV, or pass split=None "
            "to return all files without filtering."
        )

    midi_files = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split") == split:
                # The CSV stores relative paths like "2004/file.midi"
                midi_path = os.path.join(MAESTRO_DIR, row["midi_filename"])
                midi_path = os.path.abspath(midi_path)
                if os.path.isfile(midi_path):
                    midi_files.append(midi_path)
                else:
                    # Some filenames may have .midi vs .mid mismatch
                    alt_path = midi_path.replace(".midi", ".mid")
                    if os.path.isfile(alt_path):
                        midi_files.append(alt_path)

    return sorted(midi_files)


# =======================================================================
# Standalone entry point
# =======================================================================

if __name__ == "__main__":
    print(f"[download] Environment: {'Google Colab' if IN_COLAB else 'Local'}")
    print(f"[download] Data directory: {DATA_DIR}")
    print()

    download_maestro()

    # Quick verification
    for split_name in ("train", "validation", "test"):
        try:
            files = get_midi_files(split=split_name)
            print(f"  {split_name:>12s} split: {len(files)} files")
        except FileNotFoundError:
            print(f"  {split_name:>12s} split: (CSV not available)")

    all_files = get_midi_files()
    print(f"\n  {'total':>12s}:       {len(all_files)} MIDI files")
