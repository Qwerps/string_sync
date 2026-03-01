"""
download_maestro.py — Fetch the MAESTRO manifest for folder-structure reference.

MAESTRO is a piano dataset, but its JSON manifest documents the canonical
alignment pattern (audio ↔ MIDI ↔ metadata).  We download only the manifest
JSON and replicate that file-naming convention for our string dataset.

No audio files are downloaded.
"""

import sys
import json
import logging
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import MAESTRO_RAW, LOGS_DIR, MAESTRO_JSON_URL

logging.basicConfig(
    filename=str(LOGS_DIR / "download_maestro.log"),
    filemode="a",
    format="%(asctime)s  %(levelname)s  %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
log.addHandler(console)


# ─────────────────────────────────────────────────────────────────────────────
def download_manifest() -> Path | None:
    dest = MAESTRO_RAW / "maestro-v3.0.0.json"
    MAESTRO_RAW.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        log.info("MAESTRO manifest already present: %s", dest)
        return dest

    log.info("Fetching MAESTRO manifest …")
    try:
        r = requests.get(MAESTRO_JSON_URL, timeout=60,
                         headers={"User-Agent": "StringSync/1.0"})
        r.raise_for_status()
        dest.write_bytes(r.content)
        log.info("Saved: %s (%d bytes)", dest, len(r.content))
        return dest
    except Exception as exc:
        log.error("Failed to fetch MAESTRO manifest: %s", exc)
        return None


def extract_structure_reference(manifest_path: Path) -> dict:
    """
    Parse MAESTRO JSON and return a summary of its alignment schema:
        { "columns": [...], "sample": {...}, "total_entries": N }
    This is written as alignment_reference.json into the same directory.
    """
    with open(manifest_path, encoding="utf-8") as f:
        data = json.load(f)

    # MAESTRO manifest is a dict of parallel lists keyed by column name
    columns = list(data.keys()) if isinstance(data, dict) else []

    # Grab one sample entry (index 0)
    sample = {}
    if isinstance(data, dict):
        for col, values in data.items():
            if isinstance(values, (list, dict)):
                sample[col] = list(values.values())[0] if isinstance(values, dict) \
                               else values[0] if values else None
            else:
                sample[col] = values

    total = len(list(data.values())[0]) if isinstance(data, dict) and data else 0

    ref = {
        "source": "MAESTRO v3.0.0",
        "purpose": "File-alignment schema reference only. No audio used.",
        "columns": columns,
        "total_entries": total,
        "sample_entry": sample,
        "string_sync_mapping": {
            "audio_filename  → audio/<instrument>/<audio_filename>": True,
            "score_filename  → scores/<instrument>/<score_filename>": True,
            "performance_id  → <instrument>_<piece>_<idx>": True,
            "alignment_status → verified | weak": True,
        },
    }

    out = MAESTRO_RAW / "alignment_reference.json"
    out.write_text(json.dumps(ref, indent=2), encoding="utf-8")
    log.info("Alignment reference written → %s", out)
    return ref


# ─────────────────────────────────────────────────────────────────────────────
def run() -> dict:
    path = download_manifest()
    if path is None:
        return {}
    ref = extract_structure_reference(path)
    log.info("MAESTRO columns: %s", ref.get("columns"))
    log.info("Total MAESTRO entries: %d", ref.get("total_entries", 0))
    return ref


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = run()
    print("MAESTRO manifest columns:", result.get("columns"))
    print("Total entries           :", result.get("total_entries"))
