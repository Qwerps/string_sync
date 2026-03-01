"""
utils.py – Shared utilities: file I/O, pitch conversion, DTW alignment,
           feature extraction helpers.
"""

from __future__ import annotations

import logging
import math
import re
import warnings
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import librosa
import soundfile as sf

from training.config import (
    SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH,
    MIN_NOTE_SECS, CONTEXT_SECS,
    STRING_INSTRUMENTS,
)

logger = logging.getLogger(__name__)

# ─── Type aliases ────────────────────────────────────────────────────────────
NoteArray  = np.ndarray   # shape (N, 3): onset_sec, freq_hz, duration_sec
F0Array    = np.ndarray   # shape (M, 2): time_sec, freq_hz
ScoreNote  = Tuple[float, int, float]  # onset_sec, midi_pitch, duration_sec


# ─────────────────────────────────────────────────────────────────────────────
# File I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_notes_txt(path: Path) -> NoteArray:
    """
    Load a URMP Notes_*.txt file.
    Format per row: onset_sec  freq_hz  duration_sec  (tab-separated)
    Returns ndarray of shape (N, 3).
    """
    try:
        data = np.loadtxt(str(path))
        if data.ndim == 1:
            data = data.reshape(1, -1)
        return data  # (N, 3)
    except Exception as exc:
        logger.warning("Failed to load %s: %s", path, exc)
        return np.empty((0, 3), dtype=float)


def load_f0s_txt(path: Path) -> F0Array:
    """
    Load a URMP F0s_*.txt file.
    Format per row: time_sec  freq_hz  (0 = unvoiced)
    Returns ndarray of shape (M, 2).
    """
    try:
        data = np.loadtxt(str(path))
        if data.ndim == 1:
            data = data.reshape(1, -1)
        return data  # (M, 2)
    except Exception as exc:
        logger.warning("Failed to load %s: %s", path, exc)
        return np.empty((0, 2), dtype=float)


def parse_midi_score(midi_path: Path) -> dict[int, List[ScoreNote]]:
    """
    Parse a URMP Sco_*.mid file using music21.
    Returns {part_index: [(onset_sec, midi_pitch, duration_sec), ...]}.
    Part indices are 0-based, ordered as in the file.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from music21 import converter, tempo as m21tempo

        score = converter.parse(str(midi_path))

        # Extract tempo (assume constant; use first MetronomeMark or 120)
        marks = list(score.flat.getElementsByClass(m21tempo.MetronomeMark))
        bpm = float(marks[0].number) if marks else 120.0
        sec_per_beat = 60.0 / bpm

        result: dict[int, List[ScoreNote]] = {}
        for part_idx, part in enumerate(score.parts):
            notes: List[ScoreNote] = []
            for elem in part.flat.notes:
                onset_ql    = float(elem.offset)
                dur_ql      = float(elem.duration.quarterLength)
                onset_sec   = onset_ql * sec_per_beat
                dur_sec     = max(dur_ql * sec_per_beat, 0.01)
                if elem.isChord:
                    midi_pitch = elem.sortAscending().notes[-1].pitch.midi
                else:
                    midi_pitch = elem.pitch.midi
                notes.append((onset_sec, midi_pitch, dur_sec))
            notes.sort(key=lambda x: x[0])
            if notes:
                result[part_idx] = notes
        return result

    except Exception as exc:
        logger.warning("MIDI parse failed for %s: %s", midi_path, exc)
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Pitch conversion
# ─────────────────────────────────────────────────────────────────────────────

def hz_to_midi(freq_hz: float) -> float:
    """Convert frequency (Hz) to MIDI note number (float)."""
    if freq_hz <= 0:
        return 0.0
    return 69.0 + 12.0 * math.log2(freq_hz / 440.0)


def midi_to_hz(midi: float) -> float:
    """Convert MIDI note number to frequency (Hz)."""
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def hz_to_cents_from_a4(freq_hz: float) -> float:
    """Express a frequency in cents relative to A4=440 Hz."""
    if freq_hz <= 0:
        return 0.0
    return 1200.0 * math.log2(freq_hz / 440.0)


def pitch_deviation_cents(performed_hz: float, expected_midi: int) -> float:
    """
    Compute pitch deviation in cents between a performed frequency (Hz)
    and the expected score pitch (MIDI integer).
    Positive = performed is sharp.
    """
    if performed_hz <= 0 or expected_midi <= 0:
        return 0.0
    expected_hz = midi_to_hz(expected_midi)
    return 1200.0 * math.log2(performed_hz / expected_hz)


# ─────────────────────────────────────────────────────────────────────────────
# DTW Alignment
# ─────────────────────────────────────────────────────────────────────────────

def align_notes_dtw(
    perf_onsets: List[float],
    score_onsets: List[float],
) -> List[Tuple[int, int]]:
    """
    Align performed note onsets to score note onsets via FastDTW.
    Returns list of (perf_idx, score_idx) pairs.
    Falls back to greedy nearest-neighbour if fastdtw is unavailable.
    """
    if not perf_onsets or not score_onsets:
        return []

    try:
        from fastdtw import fastdtw
        from scipy.spatial.distance import euclidean

        p = np.array(perf_onsets, dtype=float).reshape(-1, 1)
        s = np.array(score_onsets, dtype=float).reshape(-1, 1)
        _, path = fastdtw(p, s, dist=euclidean)
        return path  # list of (pi, si)

    except Exception:
        # Greedy nearest-neighbour fallback
        path: List[Tuple[int, int]] = []
        used: set[int] = set()
        for pi, po in enumerate(perf_onsets):
            best_si = min(
                (si for si in range(len(score_onsets)) if si not in used),
                key=lambda si: abs(score_onsets[si] - po),
                default=None,
            )
            if best_si is not None:
                path.append((pi, best_si))
                used.add(best_si)
        return path


# ─────────────────────────────────────────────────────────────────────────────
# F0-based features
# ─────────────────────────────────────────────────────────────────────────────

def extract_f0_window(
    f0s: F0Array,
    onset_sec: float,
    duration_sec: float,
) -> Tuple[float, float, float]:
    """
    Extract F0 statistics over a note window from F0s array.
    Returns (mean_f0_hz, std_f0_hz, voiced_fraction).
    """
    if f0s.size == 0 or duration_sec <= 0:
        return 0.0, 0.0, 0.0

    times = f0s[:, 0]
    freqs = f0s[:, 1]
    mask  = (times >= onset_sec) & (times < onset_sec + duration_sec)
    window_freqs = freqs[mask]

    if window_freqs.size == 0:
        return 0.0, 0.0, 0.0

    voiced = window_freqs[window_freqs > 0]
    voiced_frac = len(voiced) / len(window_freqs)

    if voiced.size == 0:
        return 0.0, 0.0, voiced_frac

    return float(np.mean(voiced)), float(np.std(voiced)), voiced_frac


# ─────────────────────────────────────────────────────────────────────────────
# Audio features
# ─────────────────────────────────────────────────────────────────────────────

def extract_audio_features(
    audio: np.ndarray,
    sr: int,
    onset_sec: float,
    duration_sec: float,
) -> np.ndarray:
    """
    Extract a fixed-length acoustic feature vector from a note window.

    Returns array of shape (N_MFCC + 2,):
        [mfcc_1..mfcc_13, spectral_centroid, rms_energy]
    """
    n_feats = N_MFCC + 2
    zeros   = np.zeros(n_feats, dtype=np.float32)

    try:
        start_s = max(0.0, onset_sec - CONTEXT_SECS)
        end_s   = onset_sec + max(duration_sec, MIN_NOTE_SECS) + CONTEXT_SECS
        start_i = int(start_s * sr)
        end_i   = min(int(end_s * sr), len(audio))

        if end_i <= start_i + 64:   # too short for reliable FFT
            return zeros

        window = audio[start_i:end_i].astype(np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mfccs      = librosa.feature.mfcc(y=window, sr=sr, n_mfcc=N_MFCC,
                                               n_fft=min(N_FFT, len(window)),
                                               hop_length=HOP_LENGTH)
            centroid   = librosa.feature.spectral_centroid(y=window, sr=sr,
                                                            n_fft=min(N_FFT, len(window)),
                                                            hop_length=HOP_LENGTH)
            rms        = librosa.feature.rms(y=window, hop_length=HOP_LENGTH)

        feat = np.zeros(n_feats, dtype=np.float32)
        feat[:N_MFCC]      = np.mean(mfccs, axis=1)
        feat[N_MFCC]       = float(np.mean(centroid))
        feat[N_MFCC + 1]   = float(np.mean(rms))
        return feat

    except Exception as exc:
        logger.debug("Audio feature extraction failed: %s", exc)
        return zeros


# ─────────────────────────────────────────────────────────────────────────────
# Piece / stem discovery helpers
# ─────────────────────────────────────────────────────────────────────────────

_PIECE_RE = re.compile(r'^(\d{2})_([^_]+)_(.+)$')   # 01_Jupiter_vn_vc


def parse_piece_dir(piece_dir: Path) -> Optional[dict]:
    """
    Parse a URMP piece directory name like '01_Jupiter_vn_vc'.
    Returns dict with piece_id (int), piece_name (str), instruments (list[str]).
    """
    m = _PIECE_RE.match(piece_dir.name)
    if not m:
        return None
    piece_id   = int(m.group(1))
    piece_name = m.group(2)
    instruments = m.group(3).split('_')
    return {
        'piece_id':    piece_id,
        'piece_name':  piece_name,
        'instruments': instruments,   # e.g. ['vn', 'vc']
        'dir':         piece_dir,
    }


def find_string_stems(urmp_dir: Path) -> List[dict]:
    """
    Discover all string-instrument stems inside the URMP dataset directory.

    Returns a list of dicts, one per (piece, string_stem):
        piece_id, piece_name, stem_num (1-based), instrument_abbr, instrument_name,
        wav_path, notes_path, f0s_path, midi_path
    """
    stems: List[dict] = []

    for piece_dir in sorted(urmp_dir.iterdir()):
        if not piece_dir.is_dir():
            continue
        info = parse_piece_dir(piece_dir)
        if info is None:
            continue

        for stem_idx, instr_abbr in enumerate(info['instruments'], start=1):
            if instr_abbr not in STRING_INSTRUMENTS:
                continue   # skip non-string instruments

            instr_name = STRING_INSTRUMENTS[instr_abbr]
            piece_num  = f"{info['piece_id']:02d}"
            piece_name = info['piece_name']

            wav_path   = piece_dir / f"AuSep_{stem_idx}_{instr_abbr}_{piece_num}_{piece_name}.wav"
            notes_path = piece_dir / f"Notes_{stem_idx}_{instr_abbr}_{piece_num}_{piece_name}.txt"
            f0s_path   = piece_dir / f"F0s_{stem_idx}_{instr_abbr}_{piece_num}_{piece_name}.txt"

            # MIDI: Sco_<num>_<name>_<instr1_instr2...>.mid
            instr_str = '_'.join(info['instruments'])
            midi_path = piece_dir / f"Sco_{piece_num}_{piece_name}_{instr_str}.mid"

            # Verify required files exist
            if not wav_path.exists():
                logger.debug("WAV not found: %s", wav_path)
                continue
            if not notes_path.exists():
                logger.debug("Notes not found: %s", notes_path)
                continue

            stems.append({
                'piece_id':      info['piece_id'],
                'piece_name':    piece_name,
                'stem_num':      stem_idx,
                'instrument_abbr': instr_abbr,
                'instrument':    instr_name,
                'wav_path':      wav_path,
                'notes_path':    notes_path,
                'f0s_path':      f0s_path if f0s_path.exists() else None,
                'midi_path':     midi_path if midi_path.exists() else None,
                'part_idx':      stem_idx - 1,   # 0-based index into MIDI parts
            })

    return stems
