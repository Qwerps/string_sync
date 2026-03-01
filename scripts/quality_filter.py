"""
quality_filter.py — Remove low-quality recordings from the dataset.

Filtering criteria:
  ✗  Duration < MIN_DURATION_SECONDS (configurable in config.py)
  ✗  Corrupted / unreadable files
  ✗  Silent or near-silent recordings (silence ratio > MAX_SILENCE_RATIO)
  ✗  Missing audio data (empty files)

All removed files are logged; the metadata CSV is updated to exclude them.
A separate quarantine/ directory holds a manifest of removed files.
"""

import sys
import csv
import math
import wave
import struct
import shutil
import logging
import contextlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    AUDIO_DIR, METADATA_CSV, METADATA_DIR, LOGS_DIR,
    MIN_DURATION_SECONDS, MAX_SILENCE_RATIO,
)

logging.basicConfig(
    filename=str(LOGS_DIR / "quality_filter.log"),
    filemode="a",
    format="%(asctime)s  %(levelname)s  %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
log.addHandler(console)

QUARANTINE_LOG = METADATA_DIR / "quarantine.csv"
QUARANTINE_COLUMNS = ["audio_path", "reason", "duration_seconds", "silence_ratio"]

# RMS silence threshold (linear amplitude, 16-bit scale 0–32768)
SILENCE_AMPLITUDE_THRESHOLD = 100   # ~−50 dBFS


# ─────────────────────────────────────────────────────────────────────────────
def _read_wav_properties(path: Path) -> dict:
    """Return {duration, n_frames, sample_rate, n_channels, corrupt}."""
    try:
        with contextlib.closing(wave.open(str(path), "r")) as wf:
            return {
                "n_frames":    wf.getnframes(),
                "sample_rate": wf.getframerate(),
                "n_channels":  wf.getnchannels(),
                "sample_width": wf.getsampwidth(),
                "duration":    wf.getnframes() / float(wf.getframerate()),
                "corrupt":     False,
            }
    except Exception as exc:
        log.warning("Corrupt WAV %s: %s", path.name, exc)
        return {"corrupt": True, "duration": -1}


def _compute_silence_ratio(path: Path, props: dict,
                            frame_size: int = 4096) -> float:
    """
    Estimate the fraction of frames classified as silent.
    Only works for 16-bit PCM WAV.  Returns −1 on error.
    """
    if props.get("corrupt") or props.get("sample_width", 0) != 2:
        return -1.0
    try:
        n_frames   = props["n_frames"]
        n_channels = props["n_channels"]
        total_chunks = 0
        silent_chunks = 0
        with contextlib.closing(wave.open(str(path), "r")) as wf:
            while True:
                raw = wf.readframes(frame_size)
                if not raw:
                    break
                n_samples = len(raw) // 2
                samples = struct.unpack(f"<{n_samples}h", raw)
                rms = math.sqrt(sum(s * s for s in samples) / max(n_samples, 1))
                total_chunks  += 1
                if rms < SILENCE_AMPLITUDE_THRESHOLD:
                    silent_chunks += 1
        return silent_chunks / total_chunks if total_chunks else 1.0
    except Exception as exc:
        log.warning("Silence check failed %s: %s", path.name, exc)
        return -1.0


# ─────────────────────────────────────────────────────────────────────────────
def filter_audio_files() -> tuple[list[dict], list[dict]]:
    """
    Scan all WAV files under AUDIO_DIR.
    Returns (kept, removed) as lists of dicts with filtering info.
    """
    kept    = []
    removed = []

    for wav in sorted(AUDIO_DIR.rglob("*.wav")):
        props = _read_wav_properties(wav)

        # ── Rule 1: emptiness ─────────────────────────────────────────────
        if wav.stat().st_size < 4096:
            removed.append({"path": wav, "reason": "empty_file",
                             "duration": -1, "silence": -1})
            log.info("REMOVED (empty)  %s", wav.name)
            continue

        # ── Rule 2: corruption ────────────────────────────────────────────
        if props.get("corrupt"):
            removed.append({"path": wav, "reason": "corrupt",
                             "duration": -1, "silence": -1})
            log.info("REMOVED (corrupt) %s", wav.name)
            continue

        duration = props["duration"]

        # ── Rule 3: too short ─────────────────────────────────────────────
        if duration < MIN_DURATION_SECONDS:
            removed.append({"path": wav, "reason": "too_short",
                             "duration": duration, "silence": -1})
            log.info("REMOVED (%.1fs < %ds) %s",
                     duration, MIN_DURATION_SECONDS, wav.name)
            continue

        # ── Rule 4: mostly silent ─────────────────────────────────────────
        silence = _compute_silence_ratio(wav, props)
        if silence >= 0 and silence > MAX_SILENCE_RATIO:
            removed.append({"path": wav, "reason": "mostly_silent",
                             "duration": duration, "silence": silence})
            log.info("REMOVED (silence=%.2f) %s", silence, wav.name)
            continue

        kept.append({"path": wav, "duration": duration, "silence": silence})

    log.info("Filtering complete: %d kept, %d removed",
             len(kept), len(removed))
    return kept, removed


# ─────────────────────────────────────────────────────────────────────────────
def _archive_removed(removed: list[dict]):
    """Write quarantine manifest and move removed files to quarantine/."""
    if not removed:
        return
    quarantine_dir = AUDIO_DIR.parent / "quarantine"
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in removed:
        path: Path = item["path"]
        # Relative destination preserving sub-folder (instrument)
        rel = path.relative_to(AUDIO_DIR)
        dest = quarantine_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(path), str(dest))
        except Exception as exc:
            log.warning("Could not move %s to quarantine: %s", path.name, exc)
        rows.append({
            "audio_path":       str(rel),
            "reason":           item["reason"],
            "duration_seconds": item["duration"],
            "silence_ratio":    item["silence"],
        })

    with open(QUARANTINE_LOG, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=QUARANTINE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    log.info("Quarantine log → %s (%d files)", QUARANTINE_LOG, len(rows))


def _update_metadata_csv(removed_paths: set[Path]):
    """Remove rows for quarantined files from the main metadata CSV."""
    if not METADATA_CSV.exists() or not removed_paths:
        return
    removed_names = {p.name for p in removed_paths}

    with open(METADATA_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys()) if rows else []

    kept_rows = []
    for row in rows:
        audio = row.get("audio_path", "")
        if Path(audio).name in removed_names:
            log.info("Removing metadata row for %s", Path(audio).name)
        else:
            kept_rows.append(row)

    with open(METADATA_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)
    log.info("Metadata updated: %d rows retained", len(kept_rows))


# ─────────────────────────────────────────────────────────────────────────────
def run() -> dict:
    log.info("=== Quality filter START ===")
    kept, removed = filter_audio_files()

    _archive_removed(removed)
    _update_metadata_csv({item["path"] for item in removed})

    stats = {
        "kept":    len(kept),
        "removed": len(removed),
        "reasons": {},
    }
    for item in removed:
        r = item["reason"]
        stats["reasons"][r] = stats["reasons"].get(r, 0) + 1

    log.info("Quality filter complete: %s", stats)
    return stats


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    stats = run()
    print(f"  Kept   : {stats['kept']}")
    print(f"  Removed: {stats['removed']}")
    for reason, cnt in stats.get("reasons", {}).items():
        print(f"    {reason}: {cnt}")
