"""
inference.py – StringSync model inference for the API endpoint.

This module loads the trained Model A (NoteErrorClassifier) and Model B
(SequenceQualityEvaluator), accepts an uploaded audio file + score file,
extracts features, runs inference, and returns the structured result dict
that matches the frontend response contract.
"""

from __future__ import annotations

import logging
import math
import warnings
from pathlib import Path
from typing import List, Optional

import librosa
import numpy as np
import soundfile as sf
import torch

from training.config import (
    DROPOUT,
    HOP_LENGTH,
    MIN_NOTE_SECS,
    MODEL_A_HIDDEN_DIMS,
    MODEL_A_INPUT_DIM,
    MODEL_B_HIDDEN_DIM,
    MODEL_B_LSTM_LAYERS,
    MODEL_B_NOTE_DIM,
    MODELS_DIR,
    N_MFCC,
    PITCH_MAJOR_CENTS,
    RHYTHM_ERROR_MS,
    DURATION_ERROR_RATIO,
    VIBRATO_TRANSIENT_MS,
)
from training.models import NoteErrorClassifier, SequenceQualityEvaluator
from training.step2_features import build_feature_vector
from training.utils import (
    align_notes_dtw,
    extract_audio_features,
    extract_f0_window,
    parse_midi_score,
    pitch_deviation_cents,
)

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Process audio at the SAME sample rate used during training (44100 Hz).
# Normalisation stats (feature_mean/std) were computed from URMP WAV files at
# their native 44100 Hz; MFCC / spectral-centroid values are NOT
# sample-rate-invariant, so running at a different SR would put those features
# outside the training distribution.  Speed comes second to correctness.
TARGET_SR = 44100   # Must match SAMPLE_RATE in training/config.py

# Fmin / fmax covering all four string instruments
FMIN_HZ = 40.0   # below open G-string of double bass (~49 Hz)
FMAX_HZ = 1760.0  # above top E of violin on high positions


# ─────────────────────────────────────────────────────────────────────────────
# Model loading (cached on first call)
# ─────────────────────────────────────────────────────────────────────────────

_model_a: Optional[NoteErrorClassifier] = None
_model_b: Optional[SequenceQualityEvaluator] = None
_feat_mean: Optional[np.ndarray] = None
_feat_std: Optional[np.ndarray] = None
_thresholds: Optional[np.ndarray] = None   # per-label decision thresholds, shape (4,)
_dev_gates: Optional[np.ndarray] = None    # (pitch_cents, onset_ms, dur_ratio) suppression gates
_temperature: float = 1.0                  # sigmoid temperature (>1 = softer, <1 = sharper)


def _load_models() -> None:
    global _model_a, _model_b, _feat_mean, _feat_std, _thresholds, _dev_gates, _temperature

    if _model_a is not None:
        return  # already loaded

    logger.info("Loading StringSync models from %s …", MODELS_DIR)

    # ── Ensure reproducible inference ─────────────────────────────────────
    import random as _random
    from training.config import SEED
    _random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    # ── Normalization stats ────────────────────────────────────────────
    _feat_mean = np.load(str(MODELS_DIR / "feature_mean.npy"))
    _feat_std  = np.load(str(MODELS_DIR / "feature_std.npy"))
    _feat_std  = np.where(_feat_std < 1e-8, 1.0, _feat_std)   # avoid division by zero

    # ── Per-label decision thresholds (from val-set optimisation in step4) ──
    thresh_path = MODELS_DIR / "thresholds.npy"
    if thresh_path.exists():
        _thresholds = np.load(str(thresh_path)).astype(np.float32)
        logger.info("Loaded per-label thresholds: %s", _thresholds.round(3).tolist())
    else:
        _thresholds = np.full(4, 0.5, dtype=np.float32)
        logger.warning(
            "thresholds.npy not found — using default 0.5. "
            "Run step4_evaluate (run_training.py) to generate optimised thresholds."
        )

    # ── Feature gates (suppress predictions below labelling threshold) ────
    gates_path = MODELS_DIR / "dev_gates.npy"
    if gates_path.exists():
        _dev_gates = np.load(str(gates_path)).astype(np.float32)
        logger.info(
            "Loaded dev_gates: pitch>%.0f¢, onset>%.0fms, dur_ratio>%.2f",
            *_dev_gates
        )
    else:
        # Fall back to hard-coded config thresholds — same values step4 uses
        from training.config import PITCH_MAJOR_CENTS, RHYTHM_ERROR_MS, DURATION_ERROR_RATIO
        _dev_gates = np.array(
            [PITCH_MAJOR_CENTS, RHYTHM_ERROR_MS, DURATION_ERROR_RATIO],
            dtype=np.float32,
        )
        logger.warning(
            "dev_gates.npy not found — using config defaults %s. "
            "Run step4_evaluate (run_training.py) to generate saved gates.",
            _dev_gates.tolist(),
        )

    # ── Sigmoid temperature for probability calibration ───────────────────
    temp_path = MODELS_DIR / "temperature.npy"
    if temp_path.exists():
        _temperature = float(np.load(str(temp_path)).flat[0])
        logger.info("Loaded calibration temperature: T=%.4f", _temperature)
    else:
        _temperature = 1.0
        logger.info("temperature.npy not found — using T=1.0 (uncalibrated).")

    # ── Model A ───────────────────────────────────────────────────────
    _model_a = NoteErrorClassifier(
        input_dim=MODEL_A_INPUT_DIM,
        hidden_dims=MODEL_A_HIDDEN_DIMS,
        dropout=DROPOUT,
    ).to(DEVICE)
    ckpt_a = torch.load(
        str(MODELS_DIR / "model_a_best.pt"),
        map_location=DEVICE,
        weights_only=True,
    )
    _model_a.load_state_dict(ckpt_a)
    _model_a.eval()

    # ── Model B ───────────────────────────────────────────────────────
    _model_b = SequenceQualityEvaluator(
        input_dim=MODEL_B_NOTE_DIM,
        hidden_dim=MODEL_B_HIDDEN_DIM,
        num_layers=MODEL_B_LSTM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)
    ckpt_b = torch.load(
        str(MODELS_DIR / "model_b_best.pt"),
        map_location=DEVICE,
        weights_only=True,
    )
    _model_b.load_state_dict(ckpt_b)
    _model_b.eval()

    logger.info("Models loaded successfully (device=%s)", DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# Audio note detection
# ─────────────────────────────────────────────────────────────────────────────

def _run_pyin(audio: np.ndarray, sr: int) -> tuple:
    """
    Run pyin ONCE and return (f0, voiced_flag, frame_times).
    Shared by both note detection and F0 frame extraction to avoid
    running the expensive pyin algorithm twice.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, voiced_flag, _ = librosa.pyin(
            audio, fmin=FMIN_HZ, fmax=FMAX_HZ, sr=sr, hop_length=HOP_LENGTH
        )
    frame_times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=HOP_LENGTH)
    return f0, voiced_flag, frame_times


def _detect_notes(audio: np.ndarray, sr: int,
                  f0: np.ndarray, voiced_flag: np.ndarray,
                  frame_times: np.ndarray) -> np.ndarray:
    """
    Detect performed note events using pre-computed pyin output.
    Returns ndarray of shape (N, 3): onset_sec, freq_hz, duration_sec
    """
    if len(audio) < sr * 0.1:
        return np.empty((0, 3), dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onset_frames = librosa.onset.onset_detect(
            y=audio,
            sr=sr,
            units="frames",
            hop_length=HOP_LENGTH,
            backtrack=True,
            wait=2,
        )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=HOP_LENGTH)

    if len(onset_times) == 0:
        return np.empty((0, 3), dtype=float)

    notes = []
    valid = voiced_flag & ~np.isnan(f0)
    for i, onset_t in enumerate(onset_times):
        end_t    = float(onset_times[i + 1]) if i + 1 < len(onset_times) else float(onset_t) + 1.0
        duration = float(max(end_t - onset_t, MIN_NOTE_SECS))

        mask = (frame_times >= onset_t) & (frame_times < end_t) & valid
        win  = f0[mask]
        freq = float(np.nanmedian(win)) if win.size > 0 else 0.0

        if freq > 20.0:
            notes.append([float(onset_t), freq, duration])

    return np.array(notes, dtype=float) if notes else np.empty((0, 3), dtype=float)


def _build_f0_frames(f0: np.ndarray, voiced_flag: np.ndarray,
                     frame_times: np.ndarray) -> np.ndarray:
    """
    Build frame-level F0 array of shape (M, 2): time_sec, freq_hz.
    Unvoiced frames are set to 0.
    """
    f0_clean = np.where(voiced_flag & ~np.isnan(f0), f0, 0.0)
    return np.column_stack([frame_times, f0_clean]).astype(float)


# ─────────────────────────────────────────────────────────────────────────────
# Score parsing
# ─────────────────────────────────────────────────────────────────────────────

def _parse_score(score_path: str) -> List[tuple]:
    """
    Parse a score file (MusicXML or MIDI) using music21.
    Returns a flat list of (onset_sec, midi_pitch, duration_sec) for the
    first non-empty part.
    """
    parts = parse_midi_score(Path(score_path))
    if not parts:
        return []
    # Use first non-empty part
    for idx in sorted(parts.keys()):
        if parts[idx]:
            return parts[idx]
    return []


# ─────────────────────────────────────────────────────────────────────────────
# Issue message generation
# ─────────────────────────────────────────────────────────────────────────────

_PITCH_MESSAGES = [
    "Pitch deviation detected — note played {dev:.0f}¢ {dir}.",
    "Intonation issue — {dev:.0f}¢ {dir} of target pitch.",
    "Pitch consistently {dir} by ~{dev:.0f}¢.",
]

_RHYTHM_MESSAGES = [
    "Onset timing lag of ~{dev:.0f}ms from the beat.",
    "Rhythm offset — entry {dir} by {dev:.0f}ms.",
    "Note attacked {dir} by ~{dev:.0f}ms.",
]

_DUR_MESSAGES = [
    "Note duration short by ~{pct:.0f}% of target.",
    "Sustained note cut short — only {hold:.0f}% of expected length reached.",
    "Note duration exceeded target by ~{pct:.0f}%.",
]


def _onset_to_bar(onset_sec: float, bpm: float = 80.0, beats_per_bar: int = 4) -> int:
    """Estimate bar number (1-based) from onset time and tempo."""
    sec_per_bar = (60.0 / bpm) * beats_per_bar
    return int(onset_sec / sec_per_bar) + 1


def _make_issue_message(error_type: str, note_idx: int, onset_sec: float,
                        pitch_dev: float, onset_dev_ms: float, dur_dev: float) -> str:
    bar = _onset_to_bar(onset_sec)
    loc = f"Bar {bar}"

    if error_type == "pitch":
        dev = abs(pitch_dev)
        direction = "sharp" if pitch_dev > 0 else "flat"
        return f"{loc}: Pitch deviation detected — note played {dev:.0f}¢ {direction} of target."

    elif error_type == "rhythm":
        dev = abs(onset_dev_ms)
        direction = "early" if onset_dev_ms < 0 else "late"
        return f"{loc}: Onset timing {direction} by ~{dev:.0f}ms from the beat."

    else:  # duration
        pct = abs(dur_dev) * 100
        if dur_dev < 0:
            return f"{loc}: Note cut short — only {100 - pct:.0f}% of expected duration reached."
        else:
            return f"{loc}: Note held {pct:.0f}% longer than the score duration."


# ─────────────────────────────────────────────────────────────────────────────
# Main inference entry point
# ─────────────────────────────────────────────────────────────────────────────

def analyze(audio_path: str, score_path: str, instrument: str) -> dict:
    """
    Run the full StringSync inference pipeline.

    Parameters
    ----------
    audio_path  : Path to the uploaded audio file (WAV/FLAC/MP3).
    score_path  : Path to the uploaded score file (MusicXML / MIDI).
    instrument  : Canonical instrument name ('violin', 'viola', etc.).

    Returns
    -------
    dict matching the frontend response contract:
        overall_score, pitch_accuracy, rhythm_accuracy, duration_accuracy,
        issues, timeline
    """
    _load_models()

    # ── 1. Load audio ──────────────────────────────────────────────────
    try:
        audio, sr = sf.read(str(audio_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio[:, 0]   # mono
    except Exception as exc:
        logger.error("Cannot read audio file: %s", exc)
        raise ValueError(f"Cannot read audio file: {exc}") from exc

    # Downsample to TARGET_SR — halves processing time vs 44100Hz
    if sr != TARGET_SR:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    # ── 2. Run pyin ONCE — shared by note detection and F0 frames ──────
    logger.info("Running pitch analysis on audio (%ds @ %dHz)…", int(len(audio) / sr), sr)
    f0, voiced_flag, frame_times = _run_pyin(audio, sr)

    # ── 3. Detect performed notes (reuses pyin output) ─────────────────
    perf_notes = _detect_notes(audio, sr, f0, voiced_flag, frame_times)

    if perf_notes.shape[0] < 3:
        raise ValueError(
            "Could not detect enough notes in the audio file. "
            "Please ensure the file contains a clear solo string performance."
        )

    # ── 4. Build F0 frames array (reuses pyin output — no second pyin call)
    f0_frames = _build_f0_frames(f0, voiced_flag, frame_times)

    # ── 5. Parse score ──────────────────────────────────────────────────
    logger.info("Parsing score file…")
    score_notes = _parse_score(score_path)

    if not score_notes:
        raise ValueError(
            "Could not extract notes from the score file. "
            "Please upload a valid MusicXML or MIDI score."
        )

    # ── 5. DTW alignment ──────────────────────────────────────────────
    perf_onsets  = [float(n[0]) for n in perf_notes]
    score_onsets = [sn[0] for sn in score_notes]
    alignment    = align_notes_dtw(perf_onsets, score_onsets)

    if not alignment:
        alignment = list(zip(range(len(perf_notes)), range(len(score_notes))))

    # ── 6. Build feature vectors ──────────────────────────────────────
    note_features: List[np.ndarray] = []
    raw_deviations: List[dict] = []

    for pi, si in alignment:
        if pi >= len(perf_notes) or si >= len(score_notes):
            continue

        perf_onset    = float(perf_notes[pi, 0])
        perf_freq_hz  = float(perf_notes[pi, 1])
        perf_duration = float(perf_notes[pi, 2])
        prev_onset    = float(perf_notes[pi - 1, 0]) if pi > 0 else perf_onset

        score_onset, score_midi, score_duration = score_notes[si]

        f0_mean, f0_std, voiced_frac = extract_f0_window(f0_frames, perf_onset, perf_duration)
        audio_feats = extract_audio_features(audio, sr, perf_onset, perf_duration)

        feat = build_feature_vector(
            perf_onset=perf_onset,
            perf_freq_hz=perf_freq_hz,
            perf_duration=perf_duration,
            prev_onset=prev_onset,
            score_onset=score_onset,
            score_midi=score_midi,
            score_duration=score_duration,
            f0_mean=f0_mean,
            f0_std=f0_std,
            voiced_frac=voiced_frac,
            audio_feats=audio_feats,
        )

        note_features.append(feat)
        raw_deviations.append({
            "onset_sec":   perf_onset,
            "pitch_dev":   float(feat[6]),
            "onset_dev":   float(feat[7]),
            "dur_dev":     float(feat[8]),
        })

    if not note_features:
        raise ValueError("Could not extract features from the audio/score pair.")

    n_notes = len(note_features)   # defined early — used in post-processing and metrics

    # ── 7. Normalize ─────────────────────────────────────────────────
    feat_matrix = np.stack(note_features, axis=0).astype(np.float32)   # (N, 24)
    feat_norm   = (feat_matrix - _feat_mean) / _feat_std

    # ── 9. Model A — note-level error classification ──────────────────
    with torch.no_grad():
        x_a    = torch.tensor(feat_norm, dtype=torch.float32, device=DEVICE)
        logits = _model_a(x_a)                                 # (N, 4)
        # Temperature-scaled sigmoid: T>1 softens (more uncertain),
        # T<1 sharpens (more confident).  Loaded from temperature.npy.
        probs  = torch.sigmoid(logits / _temperature).cpu().numpy()   # (N, 4)

    # Per-label decision thresholds (val-optimised, loaded from thresholds.npy)
    preds = (probs >= _thresholds[None, :]).astype(int)   # (N, 4)

    # ── 9a. Feature gate — suppress predictions where raw deviation is
    #         below the labelling threshold.  Notes that small are labelled
    #         "correct" by construction, so any model prediction of "error"
    #         in that zone is a guaranteed false positive (DTW/pyin noise).
    #         dev_gates = (pitch_cents_min, onset_ms_min, dur_ratio_min)
    raw_feats = feat_matrix   # un-normalised, shape (N, 24)
    gate_spec = [
        (0, 6, float(_dev_gates[0])),   # pitch_error gated by pitch_dev_cents
        (1, 7, float(_dev_gates[1])),   # rhythm_error gated by onset_dev_ms
        (2, 8, float(_dev_gates[2])),   # duration_error gated by dur_dev_ratio
    ]
    for label_idx, feat_idx, gate_val in gate_spec:
        below_gate = np.abs(raw_feats[:, feat_idx]) < gate_val
        preds[below_gate, label_idx] = 0   # suppress below-threshold prediction

    # ── 10. Model B — sequence quality score ──────────────────────────
    seq_feats = feat_matrix[:, :MODEL_B_NOTE_DIM].astype(np.float32)
    mean9 = _feat_mean[:MODEL_B_NOTE_DIM]
    std9  = _feat_std[:MODEL_B_NOTE_DIM]
    seq_norm = (seq_feats - mean9) / np.where(std9 < 1e-8, 1.0, std9)

    with torch.no_grad():
        x_b     = torch.tensor(seq_norm, dtype=torch.float32, device=DEVICE)
        quality = float(_model_b(x_b).cpu().item())

    # ── 9b. Musical sanity — post-process predictions ──────────────────
    #   (i) Suppress pitch errors on very short notes: sub-40 ms notes are
    #       typically vibrato transients or badly-segmented onset splits;
    #       they are not musically meaningful pitch errors.
    #   (ii) Temporal consistency: an isolated single-note error prediction
    #       (both immediate neighbours are "correct") is likely a false
    #       positive from pyin/DTW noise — suppress it.
    for i in range(n_notes):
        # (i) vibrato / transient suppression
        # raw_feats[i, 1] = log10(perf_duration_sec)  (see feature layout)
        dur_sec = 10.0 ** float(raw_feats[i, 1])
        if dur_sec * 1000.0 < VIBRATO_TRANSIENT_MS:
            preds[i, 0] = 0   # suppress pitch error for sub-vibrato-threshold notes

    # (ii) isolated-error suppression (note index level)
    preds_smoothed = preds.copy()
    for i in range(1, n_notes - 1):
        for label_idx in range(3):
            if (preds[i, label_idx] == 1
                    and preds[i - 1, label_idx] == 0
                    and preds[i + 1, label_idx] == 0):
                preds_smoothed[i, label_idx] = 0
    preds = preds_smoothed

    # ── 11. Compute per-dimension accuracy ───────────────────────────
    pitch_err_rate    = float(preds[:, 0].mean())
    rhythm_err_rate   = float(preds[:, 1].mean())
    duration_err_rate = float(preds[:, 2].mean())

    pitch_accuracy    = int(round(100 * (1 - pitch_err_rate)))
    rhythm_accuracy   = int(round(100 * (1 - rhythm_err_rate)))  # computed but excluded from score
    duration_accuracy = int(round(100 * (1 - duration_err_rate)))

    # Overall score: weighted average of pitch (55%) and duration (45%) only
    overall_score = int(round(0.55 * pitch_accuracy + 0.45 * duration_accuracy))

    # ── 11. Build timeline ────────────────────────────────────────────
    timeline = []
    for i, dev in enumerate(raw_deviations):
        p_err = preds[i, 0]
        r_err = preds[i, 1]
        d_err = preds[i, 2]

        if p_err:
            error_type = "pitch"
        elif r_err:
            error_type = "rhythm"
        elif d_err:
            error_type = "duration"
        else:
            error_type = "correct"

        # Duration deviation in percent for the frontend chart
        dur_dev_pct = float(dev["dur_dev"]) * 100.0

        timeline.append({
            "error_type":         error_type,
            "duration_deviation": round(dur_dev_pct, 1),
        })

    # ── 12. Build issues list (top ~5 most severe) ────────────────────
    issues = []
    error_indices = [
        (i, preds[i, 0], preds[i, 1], preds[i, 2])
        for i in range(n_notes)
        if preds[i, 0] or preds[i, 1] or preds[i, 2]
    ]

    # Sort by severity: use the maximum error probability
    error_indices.sort(
        key=lambda t: float(max(probs[t[0], 0], probs[t[0], 1], probs[t[0], 2])),
        reverse=True,
    )

    seen_bars: set[int] = set()
    for note_i, p_e, r_e, d_e in error_indices[:15]:
        dev = raw_deviations[note_i]
        onset = dev["onset_sec"]
        bar   = _onset_to_bar(onset)

        if bar in seen_bars:
            continue   # skip near-duplicate issues in the same bar

        if p_e:
            etype = "pitch"
        elif r_e:
            etype = "rhythm"
        else:
            etype = "duration"

        msg = _make_issue_message(
            etype, note_i, onset,
            dev["pitch_dev"],
            dev["onset_dev"],
            dev["dur_dev"],
        )
        issues.append({"type": etype, "message": msg})
        seen_bars.add(bar)

        if len(issues) >= 5:
            break

    logger.info(
        "Inference complete — overall=%d pitch=%d rhythm=%d duration=%d, "
        "%d issues, %d notes",
        overall_score, pitch_accuracy, rhythm_accuracy, duration_accuracy,
        len(issues), n_notes,
    )

    return {
        "overall_score":    overall_score,
        "pitch_accuracy":   pitch_accuracy,
        "duration_accuracy": duration_accuracy,
        "issues":           issues,
        "timeline":         timeline,
    }
