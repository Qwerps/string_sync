"""
download_musicxml.py — Collect public-domain MusicXML scores for string instruments.

Sources:
1. Curated direct links to the music21 Bach chorale corpus (.mxl = compressed MusicXML)
2. MUSICXML_SOURCES from config.py (supplemental entries)

Note: .mxl files are ZIP archives containing a .xml file inside.
      The download_mxl() helper auto-extracts the inner XML and saves it as .musicxml.
"""

import sys
import io
import re
import json
import time
import zipfile
import logging
import requests
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    MUSICXML_RAW, SCORES_DIR, LOGS_DIR,
    MUSICXML_SOURCES, INSTRUMENTS,
)

logging.basicConfig(
    filename=str(LOGS_DIR / "download_musicxml.log"),
    filemode="a",
    format="%(asctime)s  %(levelname)s  %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
log.addHandler(console)

HEADERS = {"User-Agent": "StringSync/1.0 (dataset-builder)"}

# ─────────────────────────────────────────────────────────────────────────────
# Curated public-domain MusicXML links — verified working as of 2025.
# All files are Bach chorales from the music21 corpus.
# .mxl = compressed MusicXML (ZIP containing a .xml file); see download_mxl().
# Layout: (url, instrument, composer, safe_piece_name)
# ─────────────────────────────────────────────────────────────────────────────
_BASE = "https://raw.githubusercontent.com/cuthbertLab/music21/master/music21/corpus/bach/"

CURATED_SCORES: list[tuple[str, str, str, str]] = [
    # ── Violin (11 entries) ──────────────────────────────────────────────────
    (_BASE + "bwv244.10.mxl",   "violin",      "Bach", "BWV244_10"),
    (_BASE + "bwv244.15.mxl",   "violin",      "Bach", "BWV244_15"),
    (_BASE + "bwv244.17.mxl",   "violin",      "Bach", "BWV244_17"),
    (_BASE + "bwv227.1.mxl",    "violin",      "Bach", "BWV227_1"),
    (_BASE + "bwv226.2.mxl",    "violin",      "Bach", "BWV226_2"),
    (_BASE + "bwv248.5.mxl",    "violin",      "Bach", "BWV248_5"),
    (_BASE + "bwv248.12-2.mxl", "violin",      "Bach", "BWV248_12_2"),
    (_BASE + "bwv251.mxl",      "violin",      "Bach", "BWV251"),
    (_BASE + "bwv252.mxl",      "violin",      "Bach", "BWV252"),
    (_BASE + "bwv846.mxl",      "violin",      "Bach", "BWV846_WTC1_Prelude"),
    (_BASE + "bwv1.6.mxl",      "violin",      "Bach", "BWV1_6"),
    # ── Viola (11 entries) ───────────────────────────────────────────────────
    (_BASE + "bwv255.mxl",      "viola",       "Bach", "BWV255"),
    (_BASE + "bwv256.mxl",      "viola",       "Bach", "BWV256"),
    (_BASE + "bwv260.mxl",      "viola",       "Bach", "BWV260"),
    (_BASE + "bwv261.mxl",      "viola",       "Bach", "BWV261"),
    (_BASE + "bwv262.mxl",      "viola",       "Bach", "BWV262"),
    (_BASE + "bwv263.mxl",      "viola",       "Bach", "BWV263"),
    (_BASE + "bwv264.mxl",      "viola",       "Bach", "BWV264"),
    (_BASE + "bwv265.mxl",      "viola",       "Bach", "BWV265"),
    (_BASE + "bwv266.mxl",      "viola",       "Bach", "BWV266"),
    (_BASE + "bwv267.mxl",      "viola",       "Bach", "BWV267"),
    (_BASE + "bwv268.mxl",      "viola",       "Bach", "BWV268"),
    # ── Cello (11 entries) ───────────────────────────────────────────────────
    (_BASE + "bwv270.mxl",      "cello",       "Bach", "BWV270"),
    (_BASE + "bwv271.mxl",      "cello",       "Bach", "BWV271"),
    (_BASE + "bwv272.mxl",      "cello",       "Bach", "BWV272"),
    (_BASE + "bwv273.mxl",      "cello",       "Bach", "BWV273"),
    (_BASE + "bwv276.mxl",      "cello",       "Bach", "BWV276"),
    (_BASE + "bwv277.mxl",      "cello",       "Bach", "BWV277"),
    (_BASE + "bwv278.mxl",      "cello",       "Bach", "BWV278"),
    (_BASE + "bwv279.mxl",      "cello",       "Bach", "BWV279"),
    (_BASE + "bwv283.mxl",      "cello",       "Bach", "BWV283"),
    (_BASE + "bwv284.mxl",      "cello",       "Bach", "BWV284"),
    (_BASE + "bwv285.mxl",      "cello",       "Bach", "BWV285"),
    # ── Double Bass (11 entries) ─────────────────────────────────────────────
    (_BASE + "bwv290.mxl",      "double_bass", "Bach", "BWV290"),
    (_BASE + "bwv291.mxl",      "double_bass", "Bach", "BWV291"),
    (_BASE + "bwv293.mxl",      "double_bass", "Bach", "BWV293"),
    (_BASE + "bwv294.mxl",      "double_bass", "Bach", "BWV294"),
    (_BASE + "bwv296.mxl",      "double_bass", "Bach", "BWV296"),
    (_BASE + "bwv297.mxl",      "double_bass", "Bach", "BWV297"),
    (_BASE + "bwv298.mxl",      "double_bass", "Bach", "BWV298"),
    (_BASE + "bwv299.mxl",      "double_bass", "Bach", "BWV299"),
    (_BASE + "bwv302.mxl",      "double_bass", "Bach", "BWV302"),
    (_BASE + "bwv303.mxl",      "double_bass", "Bach", "BWV303"),
    (_BASE + "bwv304.mxl",      "double_bass", "Bach", "BWV304"),
]

# GitHub API search disabled — requires authentication token.
# Set GITHUB_TOKEN env-var to re-enable.
GITHUB_REPOS: list[str] = []

# Instrument keyword → canonical name (for inferring from filename)
INSTR_KEYWORD_MAP = {
    "violin":      "violin",
    "vn":          "violin",
    "viola":       "viola",
    "va":          "viola",
    "cello":       "cello",
    "vc":          "cello",
    "violoncello": "cello",
    "bass":        "double_bass",
    "contrabass":  "double_bass",
    "db":          "double_bass",
    "doublebass":  "double_bass",
}


# ─────────────────────────────────────────────────────────────────────────────
def _infer_instrument(path_str: str) -> str:
    """Best-effort instrument detection from a URL or filename."""
    lower = path_str.lower()
    for kw, canon in INSTR_KEYWORD_MAP.items():
        if kw in lower:
            return canon
    return "violin"   # safe fallback


def _safe_filename(url: str, piece: str, ext: str = ".musicxml") -> str:
    name = Path(urlparse(url).path).stem
    name = re.sub(r"[^\w\-]", "_", name or piece)
    return name + ext


# ─────────────────────────────────────────────────────────────────────────────
def _extract_mxl(data: bytes, dest: Path) -> bool:
    """
    Try to extract a .mxl (compressed MusicXML) ZIP file.
    Finds the first .xml inside (ignoring META-INF/container.xml),
    writes the raw XML bytes to *dest*, and returns True on success.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            xml_names = [
                n for n in zf.namelist()
                if n.lower().endswith(".xml") and "META-INF" not in n
            ]
            if not xml_names:
                # Fallback: any .xml
                xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
            if not xml_names:
                log.warning("No .xml found inside .mxl archive → %s", dest.name)
                return False
            xml_bytes = zf.read(xml_names[0])
            dest.write_bytes(xml_bytes)
            log.info("Extracted %s from .mxl → %s (%d bytes)", xml_names[0], dest.name, len(xml_bytes))
            return True
    except zipfile.BadZipFile:
        log.warning(".mxl is not a valid ZIP archive: %s", dest.name)
        return False


def fetch_url(url: str, raw_dest: Path, score_dest: Path) -> bool:
    """
    Download *url* to *raw_dest* (original bytes).
    If it is a .mxl file, extract the inner XML to *score_dest* (.musicxml).
    If it is plain XML, copy to *score_dest* directly.
    Returns True on success.
    """
    if score_dest.exists():
        log.info("Already present: %s", score_dest.name)
        return True

    raw_dest.parent.mkdir(parents=True, exist_ok=True)
    score_dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        r = requests.get(url, timeout=30, headers=HEADERS)
        r.raise_for_status()
        content = r.content

        raw_dest.write_bytes(content)

        if url.lower().endswith(".mxl"):
            return _extract_mxl(content, score_dest)
        else:
            # Verify it looks like MusicXML
            if b"<score-partwise" not in content and b"<score-timewise" not in content \
                    and b"<score" not in content:
                log.warning("Does not look like MusicXML: %s", url)
                return False
            score_dest.write_bytes(content)
            log.info("Saved %s (%d bytes)", score_dest.name, len(content))
            return True

    except Exception as exc:
        log.warning("Fetch failed %s: %s", url, exc)
        return False


# ─────────────────────────────────────────────────────────────────────────────
def download_curated() -> list[dict]:
    """Download all entries from CURATED_SCORES + MUSICXML_SOURCES (config)."""
    records = []
    all_sources = CURATED_SCORES + list(MUSICXML_SOURCES)
    for entry in all_sources:
        url, instr, composer, piece = entry
        canon = INSTR_KEYWORD_MAP.get(instr.lower(), instr) if instr else \
                _infer_instrument(url)

        # Raw file keeps the original extension; score always saved as .musicxml
        raw_ext = Path(urlparse(url).path).suffix or ".mxl"
        raw_filename   = f"{composer}_{piece}{raw_ext}".replace(" ", "_")
        score_filename = f"{composer}_{piece}.musicxml".replace(" ", "_")

        raw_dest   = MUSICXML_RAW / raw_filename
        score_dest = SCORES_DIR / canon / score_filename

        ok = fetch_url(url, raw_dest, score_dest)
        if ok:
            records.append({
                "url": url, "instrument": canon,
                "composer": composer, "piece": piece,
                "score_path": str(score_dest),
                "source": "curated",
            })
        time.sleep(0.25)   # polite rate-limit
    return records


# ─────────────────────────────────────────────────────────────────────────────
def run() -> list[dict]:
    log.info("=== MusicXML download START ===")
    MUSICXML_RAW.mkdir(parents=True, exist_ok=True)

    all_records = download_curated()
    log.info("Total MusicXML fetched: %d", len(all_records))

    # Persist index
    index_path = MUSICXML_RAW / "musicxml_index.json"
    index_path.write_text(
        json.dumps(all_records, indent=2), encoding="utf-8"
    )
    log.info("Index written → %s", index_path)
    return all_records


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    records = run()
    per_instr = {}
    for r in records:
        i = r["instrument"]
        per_instr[i] = per_instr.get(i, 0) + 1
    for instr, cnt in sorted(per_instr.items()):
        print(f"  {instr:12s}: {cnt} MusicXML files")
