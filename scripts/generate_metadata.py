"""
generate_metadata.py — Build performance_metadata.csv from the dataset on disk.

Scans audio/, video/, and scores/ directories, cross-references filenames,
and writes a structured CSV with one row per audio file.
"""

import sys
import re
import csv
import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    AUDIO_DIR, VIDEO_DIR, SCORES_DIR,
    METADATA_DIR, METADATA_CSV, LOGS_DIR,
    INSTRUMENTS,
)

logging.basicConfig(
    filename=str(LOGS_DIR / "generate_metadata.log"),
    filemode="a",
    format="%(asctime)s  %(levelname)s  %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
log.addHandler(console)

# ── CSV columns ───────────────────────────────────────────────────────────────
CSV_COLUMNS = [
    "performance_id",
    "instrument",
    "audio_path",
    "video_path",
    "score_path",
    "composer",
    "piece",
    "tempo",
    "duration_seconds",
    "alignment_status",
    "source",
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _slug(text: str) -> str:
    """Lowercase, underscore-separated slug."""
    return re.sub(r"[^\w]+", "_", text.strip().lower()).strip("_")


def _parse_composer_piece(stem: str) -> tuple[str, str]:
    """
    Try to extract (composer, piece) from a filename stem.
    Expected patterns:
        Bach_Cello_Suite1_Prelude
        AuSep_1_vn_Bach_Partita2
    Falls back to ("Unknown", stem).
    """
    parts = stem.split("_")
    # URMP pattern: AuSep_<n>_<instr>_<rest>
    if parts and parts[0].lower() in ("ausep", "vid", "sco"):
        parts = parts[3:]   # drop prefix
    if len(parts) >= 2:
        return parts[0], "_".join(parts[1:])
    if len(parts) == 1:
        return "Unknown", parts[0]
    return "Unknown", stem


def _audio_duration(path: Path) -> float:
    """Return duration in seconds, or -1 if undetectable without heavy deps."""
    try:
        import wave, contextlib
        with contextlib.closing(wave.open(str(path), "r")) as wf:
            frames = wf.getnframes()
            rate   = wf.getframerate()
            return frames / float(rate)
    except Exception:
        return -1.0


def _parse_tempo_from_musicxml(xml_path: Path) -> str:
    """Extract the first <sound tempo='XX'> or <metronome> value."""
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        # MusicXML namespace may be blank or versioned
        ns = ""
        if root.tag.startswith("{"):
            ns = root.tag.split("}")[0] + "}"
        # Try <sound tempo="...">
        for sound in root.iter(f"{ns}sound"):
            if sound.get("tempo"):
                return sound.get("tempo")
        # Try <per-minute> inside <metronome>
        for pm in root.iter(f"{ns}per-minute"):
            if pm.text:
                return pm.text.strip()
    except Exception:
        pass
    return "unknown"


def _find_score_for_audio(audio_path: Path, instrument: str) -> Path | None:
    """
    Fuzzy match: look for a score file (under scores/<instrument>/)
    whose stem overlaps significantly with the audio stem.
    """
    score_dir = SCORES_DIR / instrument
    if not score_dir.exists():
        return None

    audio_stem = _slug(audio_path.stem)
    candidates = list(score_dir.glob("*.musicxml")) + list(score_dir.glob("*.xml"))

    best_match = None
    best_score = 0

    for cand in candidates:
        cand_slug = _slug(cand.stem)
        # Token overlap ratio
        a_tokens = set(audio_stem.split("_")) - {"ausep", "vid", "sco", "1", "2", "3"}
        c_tokens = set(cand_slug.split("_")) - {""}
        if not a_tokens or not c_tokens:
            continue
        overlap = len(a_tokens & c_tokens) / max(len(a_tokens), len(c_tokens))
        if overlap > best_score:
            best_score = overlap
            best_match = cand

    # Accept only if there is at least one shared non-trivial token (>30 % overlap)
    if best_score >= 0.3:
        return best_match
    return None


def _find_video_for_audio(audio_path: Path, instrument: str) -> Path | None:
    video_dir = VIDEO_DIR / instrument
    if not video_dir.exists():
        return None
    # Replace AuSep with Vid in stem, try both mp4 and avi
    stem = audio_path.stem.replace("AuSep", "Vid").replace("ausep", "vid")
    for ext in (".mp4", ".avi", ".mkv"):
        candidate = video_dir / (stem + ext)
        if candidate.exists():
            return candidate
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Score-only rows (scores without matching audio)
# ─────────────────────────────────────────────────────────────────────────────
def _score_only_rows(audio_perf_ids: set[str]) -> list[dict]:
    rows = []
    for instrument in INSTRUMENTS:
        score_dir = SCORES_DIR / instrument
        if not score_dir.exists():
            continue
        for score_path in sorted(score_dir.glob("*.musicxml")) + \
                          sorted(score_dir.glob("*.xml")):
            composer, piece = _parse_composer_piece(score_path.stem)
            pid = f"score_{instrument}_{_slug(score_path.stem)}"
            if pid in audio_perf_ids:
                continue
            tempo = _parse_tempo_from_musicxml(score_path)
            rows.append({
                "performance_id":   pid,
                "instrument":       instrument,
                "audio_path":       "",
                "video_path":       "",
                "score_path":       str(score_path.relative_to(SCORES_DIR.parent)),
                "composer":         composer,
                "piece":            piece,
                "tempo":            tempo,
                "duration_seconds": "",
                "alignment_status": "score_only",
                "source":           "musicxml_download",
            })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Main build
# ─────────────────────────────────────────────────────────────────────────────
def build_metadata() -> list[dict]:
    rows: list[dict] = []
    audio_perf_ids: set[str] = set()

    for instrument in INSTRUMENTS:
        audio_dir = AUDIO_DIR / instrument
        if not audio_dir.exists():
            log.info("No audio dir for %s — skipping", instrument)
            continue

        audio_files = sorted(audio_dir.glob("*.wav")) + \
                      sorted(audio_dir.glob("*.flac")) + \
                      sorted(audio_dir.glob("*.mp3"))

        for idx, audio_path in enumerate(audio_files):
            composer, piece = _parse_composer_piece(audio_path.stem)
            pid = f"{instrument}_{_slug(audio_path.stem)}_{idx:04d}"
            audio_perf_ids.add(pid)

            duration  = _audio_duration(audio_path)
            video_abs = _find_video_for_audio(audio_path, instrument)
            score_abs = _find_score_for_audio(audio_path, instrument)

            if score_abs:
                tempo  = _parse_tempo_from_musicxml(score_abs)
                align  = "verified"
                score_rel = str(score_abs.relative_to(SCORES_DIR.parent))
            else:
                tempo  = "unknown"
                align  = "weak"
                score_rel = ""

            rows.append({
                "performance_id":   pid,
                "instrument":       instrument,
                "audio_path":       str(audio_path.relative_to(AUDIO_DIR.parent)),
                "video_path":       str(video_abs.relative_to(VIDEO_DIR.parent))
                                    if video_abs else "",
                "score_path":       score_rel,
                "composer":         composer,
                "piece":            piece,
                "tempo":            tempo,
                "duration_seconds": f"{duration:.2f}" if duration >= 0 else "",
                "alignment_status": align,
                "source":           "urmp",
            })

    # Also add score-only entries
    rows += _score_only_rows(audio_perf_ids)
    return rows


def run() -> Path:
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=== Metadata generation START ===")

    rows = build_metadata()
    log.info("Total metadata rows: %d", len(rows))

    with open(METADATA_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    log.info("Metadata written → %s", METADATA_CSV)
    return METADATA_CSV


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    path = run()
    import csv as _csv
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    print(f"  Total rows in metadata CSV: {len(rows)}")
    for col in CSV_COLUMNS:
        vals = [r[col] for r in rows if r.get(col)]
        print(f"  {col:25s}: {len(vals)} non-empty values")
