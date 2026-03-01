"""
config.py — Shared configuration for StringSync dataset pipeline.
"""

import os
from pathlib import Path

# ── Root paths ────────────────────────────────────────────────────────────────
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT   = WORKSPACE_ROOT / "string_performance_dataset"

# ── Sub-directories ───────────────────────────────────────────────────────────
AUDIO_DIR      = DATASET_ROOT / "audio"
VIDEO_DIR      = DATASET_ROOT / "video"
SCORES_DIR     = DATASET_ROOT / "scores"
METADATA_DIR   = DATASET_ROOT / "metadata"
RAW_DIR        = DATASET_ROOT / "raw_downloads"
LOGS_DIR       = DATASET_ROOT / "logs"

# Per-source raw download locations
URMP_RAW       = RAW_DIR / "urmp"
MAESTRO_RAW    = RAW_DIR / "maestro"
MUSICXML_RAW   = RAW_DIR / "musicxml_scores"

# ── Instruments of interest ───────────────────────────────────────────────────
INSTRUMENTS = ["violin", "viola", "cello", "double_bass"]

# URMP instrument name → canonical name mapping
URMP_INSTRUMENT_MAP = {
    "vn": "violin",
    "va": "viola",
    "vc": "cello",
    "db": "double_bass",
    "violin": "violin",
    "viola": "viola",
    "cello": "cello",
    "double_bass": "double_bass",
    "doublebass": "double_bass",
}

# ── Quality filtering thresholds ──────────────────────────────────────────────
MIN_DURATION_SECONDS = 20       # discard recordings shorter than this
MAX_SILENCE_RATIO    = 0.80     # discard if >80 % of frames are silent

# ── Metadata CSV ──────────────────────────────────────────────────────────────
METADATA_CSV = METADATA_DIR / "performance_metadata.csv"

# ── URMP download ─────────────────────────────────────────────────────────────
# Sample zip (~small, one example piece) - publicly available without registration.
# Full 12.5 GB dataset requires Google Forms: https://goo.gl/forms/xSvMzlwl3IWijvcp2
URMP_ZENODO_URL = (
    "https://labsites.rochester.edu/air/datasets/URMP_sample.zip"
)

# ── MAESTRO reference structure ───────────────────────────────────────────────
# v3.0.0 JSON manifest (lightweight, no audio needed for structure reference)
MAESTRO_JSON_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/"
    "v3.0.0/maestro-v3.0.0.json"
)

# ── Public-domain MusicXML sources ───────────────────────────────────────────
# Each entry: (url, instrument, composer, piece)
# Verified sources from the music21 Bach chorale corpus (.mxl = compressed MusicXML).
# download_musicxml.py auto-extracts the inner XML from each .mxl zip.
MUSICXML_SOURCES = [
    # Supplemental entries (main list lives in download_musicxml.py CURATED_SCORES)
    (
        "https://raw.githubusercontent.com/cuthbertLab/music21/master/"
        "music21/corpus/bach/bwv309.mxl",
        "violin",
        "Bach",
        "BWV309",
    ),
    (
        "https://raw.githubusercontent.com/cuthbertLab/music21/master/"
        "music21/corpus/bach/bwv310.mxl",
        "viola",
        "Bach",
        "BWV310",
    ),
    (
        "https://raw.githubusercontent.com/cuthbertLab/music21/master/"
        "music21/corpus/bach/bwv311.mxl",
        "cello",
        "Bach",
        "BWV311",
    ),
    (
        "https://raw.githubusercontent.com/cuthbertLab/music21/master/"
        "music21/corpus/bach/bwv312.mxl",
        "double_bass",
        "Bach",
        "BWV312",
    ),
]
