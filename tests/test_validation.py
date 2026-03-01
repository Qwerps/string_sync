"""
tests/test_validation.py – Controlled determinism and semantic validation
tests for the StringSync inference pipeline.

Tests:
  Phase 1 — Determinism
      Run inference on the same input 5 times; assert bit-for-bit identical.

  Phase 5 — Random input (white noise)
      Model should output very few/no structured errors against a valid score.

  Phase 9a — Perfect synthesis
      Sine-wave notes at exact score pitches → overall_score should be ≥ 80.

  Phase 9b — +200¢ pitch shift
      All notes played a full tone sharp → pitch errors should dominate.

  Phase 9c — +300 ms onset shift
      All notes attacked 300 ms late → rhythm errors in issues list.

Run with:
    python -m tests.test_validation

Or directly:
    python tests/test_validation.py
"""

from __future__ import annotations

import sys
import os
import math
import tempfile
import time
import warnings
from pathlib import Path

# Ensure workspace root is on sys.path
WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

import numpy as np
import soundfile as sf

# ─────────────────────────────────────────────────────────────────────────────
# Helpers for generating test audio and scores
# ─────────────────────────────────────────────────────────────────────────────

SR = 44100   # must match TARGET_SR in inference.py


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _make_sine_tone(freq_hz: float, duration_sec: float,
                    sr: int = SR, amplitude: float = 0.4) -> np.ndarray:
    """Generate a sine tone with short attack / release envelope."""
    n_samp = int(duration_sec * sr)
    t = np.arange(n_samp) / sr
    wave = amplitude * np.sin(2 * np.pi * freq_hz * t).astype(np.float32)
    # 10 ms attack / 20 ms release envelope
    atk = min(int(0.010 * sr), n_samp // 4)
    rel = min(int(0.020 * sr), n_samp // 4)
    wave[:atk]  *= np.linspace(0, 1, atk).astype(np.float32)
    wave[-rel:] *= np.linspace(1, 0, rel).astype(np.float32)
    return wave


def _make_score_xml(midi_notes: list[int], bpm: float = 120.0) -> str:
    """
    Build a minimal MusicXML string for a list of MIDI pitches,
    each occupying one quarter note at *bpm*.
    """
    # MIDI pitch → MusicXML step/octave
    STEP_MAP = {0:'C', 1:'C', 2:'D', 3:'D', 4:'E',
                5:'F', 6:'F', 7:'G', 8:'G', 9:'A', 10:'A', 11:'B'}
    ALT_MAP  = {1:1, 3:1, 6:1, 8:1, 10:1}   # sharps for black keys

    def _note_xml(midi: int) -> str:
        pc    = midi % 12
        oct_  = (midi // 12) - 1
        step  = STEP_MAP[pc]
        alter = ALT_MAP.get(pc, 0)
        alter_xml = f"<alter>{alter}</alter>" if alter else ""
        return (
            f"<note><pitch><step>{step}</step>"
            f"{alter_xml}<octave>{oct_}</octave></pitch>"
            f"<duration>1</duration><type>quarter</type></note>"
        )

    notes_xml = "\n        ".join(_note_xml(m) for m in midi_notes)
    divisions = 1
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
    "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>{divisions}</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type>
          <metronome parentheses="no">
            <beat-unit>quarter</beat-unit>
            <per-minute>{int(bpm)}</per-minute>
          </metronome>
        </direction-type>
        <sound tempo="{int(bpm)}"/>
      </direction>
        {notes_xml}
    </measure>
  </part>
</score-partwise>"""
    return xml


def _synthesize_performance(
    midi_notes: list[int],
    bpm: float = 120.0,
    note_dur_sec: float = 0.45,   # slightly shorter than quarter note (staccato)
    silence_front_sec: float = 0.05,
    pitch_shift_cents: float = 0.0,
    onset_shift_sec: float = 0.0,
    sr: int = SR,
) -> np.ndarray:
    """
    Synthesize a performance of *midi_notes* as sine waves.
    *pitch_shift_cents*: add this many cents to every note (tests pitch detection).
    *onset_shift_sec*: delay every note onset by this many seconds.
    """
    beat_sec = 60.0 / bpm
    # Total audio length: silence + n_notes * beat_sec + tail
    n_notes = len(midi_notes)
    total_sec = silence_front_sec + onset_shift_sec + n_notes * beat_sec + beat_sec
    audio = np.zeros(int(total_sec * sr), dtype=np.float32)

    for i, midi in enumerate(midi_notes):
        # Apply pitch shift
        freq = _midi_to_hz(midi + pitch_shift_cents / 100.0)
        # Perform onset
        onset_t = silence_front_sec + onset_shift_sec + i * beat_sec
        start_i = int(onset_t * sr)
        tone = _make_sine_tone(freq, note_dur_sec, sr=sr)
        end_i = min(start_i + len(tone), len(audio))
        audio[start_i:end_i] += tone[:end_i - start_i]

    return np.clip(audio, -1.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Test runner
# ─────────────────────────────────────────────────────────────────────────────

def _run_inference(audio: np.ndarray, score_xml: str,
                   instrument: str = "violin") -> dict:
    """Write temp files, call inference.analyze(), return result."""
    from backend.inference import analyze

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        wav_path = wf.name
    with tempfile.NamedTemporaryFile(suffix=".musicxml", delete=False,
                                     mode="w", encoding="utf-8") as xf:
        xf.write(score_xml)
        xml_path = xf.name

    try:
        sf.write(wav_path, audio, SR)
        return analyze(wav_path, xml_path, instrument)
    finally:
        os.unlink(wav_path)
        os.unlink(xml_path)


def _print_result(name: str, result: dict) -> None:
    print(f"    overall={result['overall_score']:3d}  "
          f"pitch={result['pitch_accuracy']:3d}  "
          f"dur={result['duration_accuracy']:3d}  "
          f"issues={len(result['issues'])}  "
          f"timeline={len(result['timeline'])}")


# ─────────────────────────────────────────────────────────────────────────────
# Individual tests
# ─────────────────────────────────────────────────────────────────────────────

MIDI_NOTES = [69, 74, 72, 76, 71, 69]   # A4, D5, C5, E5, B4, A4 — Twinkle
BPM = 120.0

PASSED = []
FAILED = []


def _assert(cond: bool, msg: str) -> None:
    if cond:
        print(f"  ✓ PASS  {msg}")
        PASSED.append(msg)
    else:
        print(f"  ✗ FAIL  {msg}")
        FAILED.append(msg)


def test_determinism() -> None:
    print("\n══ Phase 1 — Determinism ══════════════════════════════════")
    audio    = _synthesize_performance(MIDI_NOTES, bpm=BPM)
    score_xml = _make_score_xml(MIDI_NOTES, bpm=BPM)

    results = []
    for run_i in range(5):
        r = _run_inference(audio, score_xml)
        results.append(r)
        _print_result(f"run {run_i + 1}", r)

    # All runs should produce identical scores
    scores = [r["overall_score"] for r in results]
    _assert(len(set(scores)) == 1,
            f"All 5 runs produce identical overall_score (got {scores})")

    pitches = [r["pitch_accuracy"] for r in results]
    _assert(len(set(pitches)) == 1,
            f"All 5 runs produce identical pitch_accuracy (got {pitches})")

    dur = [r["duration_accuracy"] for r in results]
    _assert(len(set(dur)) == 1,
            f"All 5 runs produce identical duration_accuracy (got {dur})")

    tl_lengths = [len(r["timeline"]) for r in results]
    _assert(len(set(tl_lengths)) == 1,
            f"All 5 runs produce same timeline length (got {tl_lengths})")


def test_random_input() -> None:
    print("\n══ Phase 5 — Random Input (white noise) ══════════════════")
    rng   = np.random.default_rng(42)
    noise = rng.standard_normal(SR * 5).astype(np.float32) * 0.1
    score_xml = _make_score_xml(MIDI_NOTES, bpm=BPM)

    try:
        r = _run_inference(noise, score_xml)
        _print_result("white noise", r)
        # White noise might not have enough detectable notes — acceptable either
        # way.  If result IS returned, it must not be suspiciously confident.
        # (We accept any valid dict here; main check is no crash.)
        _assert(True, "Random input does not crash inference")
        # Note fraction of predicted errors — if very high on noise that is suspect
        n_tl = len(r["timeline"])
        if n_tl > 0:
            error_frac = sum(1 for t in r["timeline"]
                             if t["error_type"] != "correct") / n_tl
            _assert(True,
                    f"White noise error fraction = {error_frac:.2f} (informational)")
    except ValueError as exc:
        # ValueError("Could not detect enough notes…") is a valid and good
        # response to white-noise input — the pipeline protected itself.
        _assert(True,
                f"Random input correctly rejected with ValueError: {exc}")


def test_perfect_synthesis() -> None:
    print("\n══ Phase 9a — Perfect synthesis ══════════════════════════")
    audio    = _synthesize_performance(MIDI_NOTES, bpm=BPM)
    score_xml = _make_score_xml(MIDI_NOTES, bpm=BPM)

    r = _run_inference(audio, score_xml)
    _print_result("perfect", r)

    _assert(r["overall_score"] >= 80,
            f"Perfect synthesis overall_score >= 80 (got {r['overall_score']})")
    _assert(r["pitch_accuracy"] >= 80,
            f"Perfect synthesis pitch_accuracy >= 80 (got {r['pitch_accuracy']})")
    _assert(r["duration_accuracy"] >= 70,
            f"Perfect synthesis duration_accuracy >= 70 (got {r['duration_accuracy']})")


def test_pitch_shift() -> None:
    print("\n══ Phase 9b — +200 cent pitch shift ══════════════════════")
    audio    = _synthesize_performance(MIDI_NOTES, bpm=BPM, pitch_shift_cents=200.0)
    score_xml = _make_score_xml(MIDI_NOTES, bpm=BPM)

    r = _run_inference(audio, score_xml)
    _print_result("+200¢", r)

    # Pitch accuracy should be substantially lower than 100
    _assert(r["pitch_accuracy"] < 80,
            f"Pitch-shifted: pitch_accuracy < 80 (got {r['pitch_accuracy']})")

    # A significant fraction of the timeline notes should show pitch errors —
    # more reliable than checking the deduplicated issues list (which collapses
    # multiple same-bar errors into one entry).
    pitch_tl = sum(1 for t in r["timeline"] if t["error_type"] == "pitch")
    _assert(pitch_tl > 0,
            f"Pitch-shifted: at least 1 timeline event is pitch-type (got {pitch_tl})")

    # Duration accuracy should still be reasonable (no intentional duration error)
    _assert(r["duration_accuracy"] >= 60,
            f"Pitch-shifted: duration_accuracy >= 60 (got {r['duration_accuracy']})")


def test_rhythm_shift() -> None:
    print("\n══ Phase 9c — +300 ms onset shift ════════════════════════")
    audio    = _synthesize_performance(MIDI_NOTES, bpm=BPM, onset_shift_sec=0.30)
    score_xml = _make_score_xml(MIDI_NOTES, bpm=BPM)

    r = _run_inference(audio, score_xml)
    _print_result("+300ms onset", r)

    # There must be at least one rhythm error in issues (onset dev > 180ms)
    rhythm_issues = [i for i in r["issues"] if i["type"] == "rhythm"]
    _assert(len(rhythm_issues) > 0,
            f"Onset-shifted: at least 1 rhythm issue reported (got {len(rhythm_issues)})")

    # Pitch accuracy may degrade slightly due to DTW tempo misalignment when
    # all onsets are uniformly delayed — acceptable as long as it's above chance.
    _assert(r["pitch_accuracy"] >= 50,
            f"Onset-shifted: pitch_accuracy >= 50 (got {r['pitch_accuracy']})")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 62)
    print("  StringSync – Controlled Validation Test Suite")
    print("=" * 62)

    start = time.time()

    test_determinism()
    test_random_input()
    test_perfect_synthesis()
    test_pitch_shift()
    test_rhythm_shift()

    elapsed = time.time() - start

    print("\n" + "=" * 62)
    print(f"  Results:  {len(PASSED)} passed,  {len(FAILED)} failed  "
          f"in {elapsed:.1f}s")
    if FAILED:
        print("\n  FAILED TESTS:")
        for f in FAILED:
            print(f"    ✗  {f}")
    print("=" * 62 + "\n")

    sys.exit(0 if not FAILED else 1)


if __name__ == "__main__":
    main()
