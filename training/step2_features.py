"""
step2_features.py – Feature extraction, score alignment, and label generation.

For each string-instrument stem:
  1. Load URMP Notes.txt (performed notes: onset, freq_hz, duration)
  2. Load F0s.txt (frame-level pitch tracking)
  3. Load & parse MIDI Sco file (expected score notes per part)
  4. DTW-align performed ↔ score notes
  5. Compute per-note deviation metrics
  6. Extract audio features (MFCCs, spectral centroid, RMS)
  7. Build "correct" and synthetic "error" training samples
  8. Save to disk as NumPy / pickle files

Feature vector layout (MODEL_A_INPUT_DIM = 24):
  Index 0  : pitch_hz_log       log10 of performed freq_hz
  Index 1  : duration_log       log10 of performed duration (sec)
  Index 2  : ioi                inter-onset interval (sec, clamped 0-5)
  Index 3  : f0_mean_log        log10 of voiced mean F0 (Hz)
  Index 4  : f0_std_cents       F0 std in cents (vibrato proxy)
  Index 5  : voiced_frac        fraction of note window that is voiced
  Index 6  : pitch_dev_cents    performed – score pitch (cents)
  Index 7  : onset_dev_ms       performed – score onset (ms)
  Index 8  : dur_dev_ratio      (perf_dur – score_dur) / score_dur
  Index 9  : rms_energy         mean RMS of note window (normalised)
  Index 10 : spectral_cen_log   log10 of mean spectral centroid (Hz)
  Index 11-23: mfcc_1 .. mfcc_13  mean MFCCs

Model B sequence features (MODEL_B_NOTE_DIM = 9):
  Indices 0-8 = features 0-8 from above
"""

from __future__ import annotations

import logging
import math
import pickle
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
from tqdm import tqdm

from training.config import (
    SEED, FEATURES_DIR,
    PITCH_MAJOR_CENTS, RHYTHM_ERROR_MS, DURATION_ERROR_RATIO,
    ERROR_INJECTION_RATE, PITCH_ERROR_RATE, RHYTHM_ERROR_RATE, DURATION_ERROR_RATE,
    PITCH_ERROR_CENTS_MIN, PITCH_ERROR_CENTS_MAX,
    RHYTHM_ERROR_MS_MIN, RHYTHM_ERROR_MS_MAX,
    DURATION_ERROR_RATIO_MIN, DURATION_ERROR_RATIO_MAX,
    MODEL_A_INPUT_DIM, MODEL_B_NOTE_DIM,
    N_MFCC,
)
from training.utils import (
    load_notes_txt, load_f0s_txt, parse_midi_score,
    align_notes_dtw, extract_f0_window, extract_audio_features,
    hz_to_cents_from_a4, pitch_deviation_cents, midi_to_hz, hz_to_midi,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction for a single note
# ─────────────────────────────────────────────────────────────────────────────

_LOG10_MIN = math.log10(20.0)    # 20 Hz
_LOG10_MAX = math.log10(5000.0)  # 5 kHz


def _safe_log10(v: float, lo: float = 1e-6) -> float:
    return math.log10(max(v, lo))


def build_feature_vector(
    *,
    # Performed note
    perf_onset:    float,
    perf_freq_hz:  float,
    perf_duration: float,
    prev_onset:    float,
    # Score reference
    score_onset:    float,
    score_midi:     int,
    score_duration: float,
    # F0 statistics
    f0_mean:     float,
    f0_std:      float,
    voiced_frac: float,
    # Audio features
    audio_feats: np.ndarray,   # shape (N_MFCC + 2,)
    # Annotation overrides (for synthetic errors)
    override_pitch_dev:    Optional[float] = None,
    override_onset_dev_ms: Optional[float] = None,
    override_dur_dev:      Optional[float] = None,
) -> np.ndarray:
    """
    Assemble the 24-dim feature vector for Model A.
    Also returns the first 9 elements usable as Model B note embedding.
    """
    # ── Pitch-based features ────────────────────────────────────────────────
    pitch_log   = _safe_log10(perf_freq_hz)
    f0_mean_log = _safe_log10(f0_mean) if f0_mean > 0 else pitch_log

    # F0 std in cents
    f0_std_cents = 0.0
    if f0_std > 0 and f0_mean > 0:
        f0_std_cents = abs(1200.0 * math.log2((f0_mean + f0_std) / f0_mean))

    # ── Timing features ──────────────────────────────────────────────────────
    dur_log = _safe_log10(max(perf_duration, 0.001))
    ioi     = min(max(perf_onset - prev_onset, 0.0), 5.0)

    # ── Deviation features ────────────────────────────────────────────────────
    if override_pitch_dev is not None:
        pitch_dev = override_pitch_dev
    else:
        pitch_dev = pitch_deviation_cents(perf_freq_hz, score_midi) if score_midi > 0 else 0.0

    if override_onset_dev_ms is not None:
        onset_dev_ms = override_onset_dev_ms
    else:
        onset_dev_ms = (perf_onset - score_onset) * 1000.0

    if override_dur_dev is not None:
        dur_dev = override_dur_dev
    else:
        if score_duration > 0:
            dur_dev = (perf_duration - score_duration) / score_duration
        else:
            dur_dev = 0.0

    # ── Audio features ────────────────────────────────────────────────────────
    rms        = float(audio_feats[N_MFCC + 1]) if len(audio_feats) > N_MFCC + 1 else 0.0
    cen_log    = _safe_log10(float(audio_feats[N_MFCC]) + 1.0) if len(audio_feats) > N_MFCC else 0.0
    mfccs      = audio_feats[:N_MFCC]

    # ── Assemble ──────────────────────────────────────────────────────────────
    feat = np.zeros(MODEL_A_INPUT_DIM, dtype=np.float32)
    feat[0]   = pitch_log
    feat[1]   = dur_log
    feat[2]   = ioi
    feat[3]   = f0_mean_log
    feat[4]   = f0_std_cents
    feat[5]   = voiced_frac
    feat[6]   = pitch_dev
    feat[7]   = onset_dev_ms
    feat[8]   = dur_dev
    feat[9]   = rms
    feat[10]  = cen_log
    feat[11:24] = mfccs

    return feat


def make_labels(
    pitch_dev_cents: float,
    onset_dev_ms:    float,
    dur_dev_ratio:   float,
) -> np.ndarray:
    """
    Map deviation metrics → binary labels.
    Returns [pitch_error, rhythm_error, duration_error, correct_note]  (0/1)
    """
    pitch_err    = int(abs(pitch_dev_cents) >= PITCH_MAJOR_CENTS)
    rhythm_err   = int(abs(onset_dev_ms)    >= RHYTHM_ERROR_MS)
    duration_err = int(abs(dur_dev_ratio)   >= DURATION_ERROR_RATIO)
    correct      = int(pitch_err == 0 and rhythm_err == 0 and duration_err == 0)
    return np.array([pitch_err, rhythm_err, duration_err, correct], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic error injection
# ─────────────────────────────────────────────────────────────────────────────

def inject_error(
    feat:  np.ndarray,
    rng:   random.Random,
    error_type: str,
) -> np.ndarray:
    """
    Clone *feat* and overwrite one deviation feature with an out-of-threshold value.
    error_type: 'pitch' | 'rhythm' | 'duration'
    """
    f = feat.copy()
    sign = rng.choice([-1, 1])

    if error_type == 'pitch':
        delta = rng.uniform(PITCH_ERROR_CENTS_MIN, PITCH_ERROR_CENTS_MAX)
        f[6] = sign * delta

    elif error_type == 'rhythm':
        delta = rng.uniform(RHYTHM_ERROR_MS_MIN, RHYTHM_ERROR_MS_MAX)
        f[7] = sign * delta

    else:  # duration
        delta = rng.uniform(DURATION_ERROR_RATIO_MIN, DURATION_ERROR_RATIO_MAX)
        f[8] = sign * delta

    return f


def _choose_error_type(rng: random.Random) -> str:
    r = rng.random()
    if r < PITCH_ERROR_RATE:
        return 'pitch'
    elif r < PITCH_ERROR_RATE + RHYTHM_ERROR_RATE:
        return 'rhythm'
    else:
        return 'duration'


# ─────────────────────────────────────────────────────────────────────────────
# Per-stem feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def process_stem(stem: dict, rng: random.Random) -> List[dict]:
    """
    Extract note-level samples from one URMP stem.
    Returns list of sample dicts suitable for training.
    """
    samples: List[dict] = []
    piece_id  = stem['piece_id']
    instr     = stem['instrument']
    split     = stem.get('split', 'train')

    # ── Load notes ───────────────────────────────────────────────────────────
    notes = load_notes_txt(stem['notes_path'])
    if len(notes) == 0:
        return samples

    # ── Load F0s ─────────────────────────────────────────────────────────────
    f0s = load_f0s_txt(stem['f0s_path']) if stem['f0s_path'] else np.empty((0, 2))

    # ── Load audio (lazy, once per stem) ─────────────────────────────────────
    try:
        audio_data, sr = sf.read(str(stem['wav_path']), dtype='float32')
        if audio_data.ndim > 1:
            audio_data = audio_data[:, 0]  # mono
    except Exception as exc:
        logger.warning("Cannot read WAV %s: %s", stem['wav_path'], exc)
        audio_data = np.zeros(1, dtype=np.float32)
        sr = 44100

    # ── Load MIDI score ───────────────────────────────────────────────────────
    score_notes: List[Tuple[float, int, float]] = []
    if stem['midi_path']:
        midi_parts = parse_midi_score(stem['midi_path'])
        part_idx   = stem['part_idx']
        score_notes = midi_parts.get(part_idx, [])
        # Fallback: if that part is empty, try part 0
        if not score_notes and midi_parts:
            score_notes = midi_parts[min(midi_parts.keys())]

    # If no score available, synthesise a perfect reference from performed notes
    if not score_notes:
        for row in notes:
            onset, freq, dur = float(row[0]), float(row[1]), float(row[2])
            midi = round(hz_to_midi(freq))
            score_notes.append((onset, int(midi), dur))

    # ── DTW alignment ─────────────────────────────────────────────────────────
    perf_onsets  = [float(row[0]) for row in notes]
    score_onsets = [sn[0] for sn in score_notes]
    alignment    = align_notes_dtw(perf_onsets, score_onsets)

    if not alignment:
        # Fallback: zip by index
        alignment = list(zip(range(len(notes)), range(len(score_notes))))

    # ── Build samples ─────────────────────────────────────────────────────────
    for pi, si in alignment:
        if pi >= len(notes) or si >= len(score_notes):
            continue

        perf_onset    = float(notes[pi, 0])
        perf_freq_hz  = float(notes[pi, 1])
        perf_duration = float(notes[pi, 2])
        prev_onset    = float(notes[pi - 1, 0]) if pi > 0 else perf_onset

        score_onset, score_midi, score_duration = score_notes[si]

        # F0 statistics
        f0_mean, f0_std, voiced_frac = extract_f0_window(f0s, perf_onset, perf_duration)

        # Audio features
        audio_feats = extract_audio_features(audio_data, sr, perf_onset, perf_duration)

        # Feature vector (correct note)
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

        pitch_dev  = feat[6]
        onset_dev  = feat[7]
        dur_dev    = feat[8]
        labels     = make_labels(pitch_dev, onset_dev, dur_dev)

        samples.append({
            'feature':    feat,
            'label':      labels,
            'piece_id':   piece_id,
            'instrument': instr,
            'split':      split,
            'onset_sec':  perf_onset,
        })

        # ── Synthetic error injection ─────────────────────────────────────────
        if split != 'test' and rng.random() < ERROR_INJECTION_RATE:
            etype = _choose_error_type(rng)
            err_feat   = inject_error(feat, rng, etype)
            err_labels = make_labels(err_feat[6], err_feat[7], err_feat[8])
            samples.append({
                'feature':    err_feat,
                'label':      err_labels,
                'piece_id':   piece_id,
                'instrument': instr,
                'split':      split,
                'onset_sec':  perf_onset,
            })

    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Dataset builder (all stems in a split)
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset(stems: List[dict], rng: random.Random, desc: str = "") -> List[dict]:
    """Process all stems and aggregate note-level samples."""
    all_samples: List[dict] = []
    for stem in tqdm(stems, desc=desc or "Extracting features", unit="stem"):
        try:
            all_samples.extend(process_stem(stem, rng))
        except Exception as exc:
            logger.error("Error processing stem %s piece %d: %s",
                         stem['instrument'], stem['piece_id'], exc, exc_info=True)
    return all_samples


# ─────────────────────────────────────────────────────────────────────────────
# Sequence builder for Model B
# ─────────────────────────────────────────────────────────────────────────────

def build_sequences(samples: List[dict]) -> List[dict]:
    """
    Group note-level samples by (piece_id, instrument) into sequences
    suitable for Model B (BiLSTM).

    For each sequence:
        seq_feats:   (T, MODEL_B_NOTE_DIM) float array
        quality_score: float ∈ [0, 100]  based on fraction of error notes
    """
    from collections import defaultdict

    groups: dict[tuple, List[dict]] = defaultdict(list)
    for s in samples:
        key = (s['piece_id'], s['instrument'], s['split'])
        groups[key].append(s)

    seqs: List[dict] = []
    for (piece_id, instr, split), group in groups.items():
        # Sort by onset time
        group.sort(key=lambda g: g['onset_sec'])

        seq_feats = np.stack([g['feature'][:MODEL_B_NOTE_DIM] for g in group],
                             axis=0).astype(np.float32)

        # Quality = fraction of notes that are correct
        n_correct = sum(1 for g in group if g['label'][3] == 1)
        quality   = 100.0 * n_correct / max(len(group), 1)

        seqs.append({
            'seq_feats':     seq_feats,    # (T, 9)
            'quality_score': quality,
            'piece_id':      piece_id,
            'instrument':    instr,
            'split':         split,
        })
    return seqs


# ─────────────────────────────────────────────────────────────────────────────
# Save / load
# ─────────────────────────────────────────────────────────────────────────────

def save_features(train, val, test, seqs_train, seqs_val, seqs_test) -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in [
        ('train_notes.pkl',  train),
        ('val_notes.pkl',    val),
        ('test_notes.pkl',   test),
        ('train_seqs.pkl',   seqs_train),
        ('val_seqs.pkl',     seqs_val),
        ('test_seqs.pkl',    seqs_test),
    ]:
        path = FEATURES_DIR / name
        with open(path, 'wb') as f:
            pickle.dump(data, f, protocol=4)
        logger.info("Saved %s (%d items)", path.name, len(data))


def load_features(name: str):
    path = FEATURES_DIR / name
    with open(path, 'rb') as f:
        return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def run(
    train_stems: List[dict],
    val_stems:   List[dict],
    test_stems:  List[dict],
) -> tuple:
    rng = random.Random(SEED)

    print("\n[STEP 2] Extracting audio + annotation features …")

    train_notes = build_dataset(train_stems, rng, desc="Train stems")
    val_notes   = build_dataset(val_stems,   rng, desc="Val   stems")
    test_notes  = build_dataset(test_stems,  rng, desc="Test  stems")

    print(f"  Note samples — train: {len(train_notes)}, "
          f"val: {len(val_notes)}, test: {len(test_notes)}")

    # Print class balance
    for split_name, notes in [('train', train_notes), ('val', val_notes), ('test', test_notes)]:
        lbl = np.stack([n['label'] for n in notes])
        print(f"  {split_name:5s} label rates  "
              f"pitch={lbl[:,0].mean():.2f}  "
              f"rhythm={lbl[:,1].mean():.2f}  "
              f"duration={lbl[:,2].mean():.2f}  "
              f"correct={lbl[:,3].mean():.2f}")

    seqs_train = build_sequences(train_notes)
    seqs_val   = build_sequences(val_notes)
    seqs_test  = build_sequences(test_notes)

    print(f"  Sequences   — train: {len(seqs_train)}, "
          f"val: {len(seqs_val)}, test: {len(seqs_test)}")

    save_features(train_notes, val_notes, test_notes,
                  seqs_train, seqs_val, seqs_test)

    return train_notes, val_notes, test_notes, seqs_train, seqs_val, seqs_test
