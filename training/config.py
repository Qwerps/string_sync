"""
config.py – Centralised configuration for the StringSync training pipeline.
All paths, thresholds, and hyperparameters live here.
"""

from pathlib import Path

# ─── Reproducibility ────────────────────────────────────────────────────────
SEED = 42

# ─── Paths ──────────────────────────────────────────────────────────────────
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
URMP_DIR       = WORKSPACE_ROOT / "string_performance_dataset" / "Dataset" / "Dataset"
OUTPUT_DIR     = WORKSPACE_ROOT / "training" / "outputs"
MODELS_DIR     = OUTPUT_DIR / "models"
FEATURES_DIR   = OUTPUT_DIR / "features"
LOGS_DIR       = OUTPUT_DIR / "logs"

# ─── Instrument Mapping (URMP abbrev → canonical name) ──────────────────────
STRING_INSTRUMENTS: dict[str, str] = {
    "vn": "violin",
    "va": "viola",
    "vc": "cello",
    "db": "double_bass",
}

# ─── Error Thresholds ────────────────────────────────────────────────────────
# Raised to be robust to natural MIDI-alignment / expressive-performance drift.
# A professional performer may deviate up to ~100¢ / 150ms from score; these
# thresholds target clearly wrong notes as played by students.
PITCH_MINOR_CENTS    = 50.0    # cents: minor pitch deviation (warning)
PITCH_MAJOR_CENTS    = 120.0   # cents: major pitch error — >1 semitone clearly off
RHYTHM_ERROR_MS      = 180.0   # ms  : onset timing error — >180ms from beat
DURATION_ERROR_RATIO = 0.45    # frac: |dur_perf - dur_score| / dur_score
VIBRATO_TRANSIENT_MS = 40.0    # ms  : ignore pitch deviations shorter than this

# ─── Split Ratios ────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# ─── Synthetic Error Injection ───────────────────────────────────────────────
# For each "correct" note, with probability ERROR_INJECTION_RATE we create a
# corresponding "error" copy by perturbing the deviation metrics.
ERROR_INJECTION_RATE = 0.50   # fraction of extra error samples to generate
PITCH_ERROR_RATE     = 0.40   # share of injected errors → pitch
RHYTHM_ERROR_RATE    = 0.40   # share of injected errors → rhythm
DURATION_ERROR_RATE  = 0.20   # share of injected errors → duration

# Injection magnitudes (beyond the threshold so the error is unambiguous)
PITCH_ERROR_CENTS_MIN   = 200.0   # ≥ this added to pitch_dev_cents  (>>120)
PITCH_ERROR_CENTS_MAX   = 500.0
RHYTHM_ERROR_MS_MIN     = 250.0   # ≥ this added to onset_dev_ms     (>>180)
RHYTHM_ERROR_MS_MAX     = 800.0
DURATION_ERROR_RATIO_MIN = 0.60   # fractional deviation added        (>>0.45)
DURATION_ERROR_RATIO_MAX = 1.50

# ─── Training Hyperparameters ────────────────────────────────────────────────
BATCH_SIZE    = 32
LEARNING_RATE = 5e-5   # lowered from 1e-4 for more stable convergence
WEIGHT_DECAY  = 1e-5
MAX_EPOCHS    = 100
PATIENCE      = 10      # early stopping patience

DROPOUT = 0.3

# Model A – Note-level FFN
MODEL_A_HIDDEN_DIMS  = [128, 64, 32]
MODEL_A_INPUT_DIM    = 24   # annotation + audio features (see step2_features.py)

# Model B – Sequence BiLSTM
MODEL_B_NOTE_DIM     = 9    # features per note step
MODEL_B_HIDDEN_DIM   = 64
MODEL_B_LSTM_LAYERS  = 2

# ─── Audio / Librosa ─────────────────────────────────────────────────────────
SAMPLE_RATE   = 44100
N_MFCC        = 13
N_FFT         = 2048
HOP_LENGTH    = 512
MIN_NOTE_SECS = 0.02   # minimum note window for audio extraction (20 ms)
CONTEXT_SECS  = 0.05   # extra context added around note onset
