"""
download_urmp.py — Download and unpack the URMP dataset.

The University of Rochester Multi-Modal Music Performance (URMP) dataset
contains multi-track audio and video of classical ensemble performances with
per-instrument isolated tracks.  We keep only the string-instrument stems.

Sample zip (~small, one example piece):
  https://labsites.rochester.edu/air/datasets/URMP_sample.zip

Full dataset (12.5 GB) — requires Google Forms registration:
  https://goo.gl/forms/xSvMzlwl3IWijvcp2

The sample URL is set in config.py as URMP_ZENODO_URL.
"""

import os
import sys
import zipfile
import shutil
import logging
import requests
from pathlib import Path
from tqdm import tqdm

# ── allow running standalone or as part of the package ────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    URMP_RAW, AUDIO_DIR, VIDEO_DIR, LOGS_DIR,
    URMP_INSTRUMENT_MAP, INSTRUMENTS,
    URMP_ZENODO_URL,
)

logging.basicConfig(
    filename=str(LOGS_DIR / "download_urmp.log"),
    filemode="a",
    format="%(asctime)s  %(levelname)s  %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
log.addHandler(console)


# ─────────────────────────────────────────────────────────────────────────────
def download_file(url: str, dest: Path, chunk_size: int = 1 << 20) -> bool:
    """Stream-download *url* to *dest*.  Returns True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=120,
                          headers={"User-Agent": "StringSync/1.0"}) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(dest, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True,
                desc=dest.name, leave=False,
            ) as bar:
                for chunk in r.iter_content(chunk_size):
                    f.write(chunk)
                    bar.update(len(chunk))
        return True
    except Exception as exc:
        log.error("Download failed for %s: %s", url, exc)
        dest.unlink(missing_ok=True)
        return False


# ─────────────────────────────────────────────────────────────────────────────
def _canonical_instrument(raw: str) -> str | None:
    """Map a raw instrument token to one of the four canonical names."""
    token = raw.lower().strip().replace(" ", "_").replace("-", "_")
    return URMP_INSTRUMENT_MAP.get(token)


def _is_string_instrument(name: str) -> bool:
    return _canonical_instrument(name) in INSTRUMENTS


# ─────────────────────────────────────────────────────────────────────────────
def extract_and_sort(zip_path: Path) -> dict[str, list[Path]]:
    """
    Unzip URMP archive into URMP_RAW, then copy string-instrument files to the
    canonical audio/ and video/ directories.

    Returns a dict: instrument → list of copied audio paths.
    """
    extract_dir = URMP_RAW / "extracted"
    if not extract_dir.exists():
        log.info("Extracting %s …", zip_path.name)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
        log.info("Extraction complete → %s", extract_dir)
    else:
        log.info("Already extracted: %s", extract_dir)

    copied: dict[str, list[Path]] = {i: [] for i in INSTRUMENTS}

    # URMP folder layout:
    #   URMP/<piece_id>_<PieceName>/
    #       AuSep_<n>_<instrument>_<piece>.wav   ← isolated stem
    #       Vid_<n>_<instrument>_<piece>.mp4      ← optional video
    #       Sco_<n>_<instrument>_<piece>.txt      ← score (note-by-note)
    for piece_dir in sorted(extract_dir.rglob("*")):
        if not piece_dir.is_dir():
            continue
        for f in sorted(piece_dir.iterdir()):
            if not f.is_file():
                continue

            suffix = f.suffix.lower()
            stem_parts = f.stem.split("_")

            # ── audio stems ──────────────────────────────────────────────────
            if f.name.startswith("AuSep") and suffix == ".wav":
                # AuSep_<n>_<instr>_<piece>.wav
                if len(stem_parts) >= 3:
                    instr_raw = stem_parts[2]
                    canon = _canonical_instrument(instr_raw)
                    if canon:
                        dest = AUDIO_DIR / canon / f.name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if not dest.exists():
                            shutil.copy2(f, dest)
                            log.info("[audio] %s → %s", f.name, canon)
                        copied[canon].append(dest)

            # ── video (optional) ─────────────────────────────────────────────
            elif f.name.startswith("Vid") and suffix in (".mp4", ".avi"):
                if len(stem_parts) >= 3:
                    instr_raw = stem_parts[2]
                    canon = _canonical_instrument(instr_raw)
                    if canon:
                        dest = VIDEO_DIR / canon / f.name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if not dest.exists():
                            shutil.copy2(f, dest)
                            log.info("[video] %s → %s", f.name, canon)

    return copied


# ─────────────────────────────────────────────────────────────────────────────
def run() -> dict[str, int]:
    """Download, unpack, and organise URMP.  Returns per-instrument file count."""
    zip_dest = URMP_RAW / "URMP.zip"

    # ── Step 1: download ──────────────────────────────────────────────────────
    if zip_dest.exists():
        log.info("URMP archive already present: %s", zip_dest)
    else:
        log.info("Downloading URMP sample archive …")
        ok = download_file(URMP_ZENODO_URL, zip_dest)
        if not ok:
            log.error(
                "URMP sample download failed from %s.\n"
                "For the full dataset (12.5 GB) register at: "
                "https://goo.gl/forms/xSvMzlwl3IWijvcp2",
                URMP_ZENODO_URL,
            )
            return {i: 0 for i in INSTRUMENTS}

    # ── Step 2: extract + sort ────────────────────────────────────────────────
    copied = extract_and_sort(zip_dest)
    counts = {k: len(v) for k, v in copied.items()}
    log.info("URMP sorted — %s", counts)
    return counts


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    counts = run()
    for instr, n in counts.items():
        print(f"  {instr:12s}: {n} audio files")
