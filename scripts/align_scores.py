"""
align_scores.py — Match audio recordings with MusicXML scores and verify alignment.

For each audio file in the dataset:
1. Attempt exact filename matching (composer + piece tokens).
2. Fall back to fuzzy token overlap.
3. Flag weak matches vs. verified matches.
4. Update the metadata CSV with alignment_status.
"""

import sys
import re
import csv
import logging
from pathlib import Path
from difflib import SequenceMatcher

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    AUDIO_DIR, SCORES_DIR, METADATA_CSV, LOGS_DIR, INSTRUMENTS,
)

logging.basicConfig(
    filename=str(LOGS_DIR / "align_scores.log"),
    filemode="a",
    format="%(asctime)s  %(levelname)s  %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
log.addHandler(console)

# Threshold for considering a match "verified" vs "weak"
VERIFIED_SIMILARITY_THRESHOLD = 0.60


# ─────────────────────────────────────────────────────────────────────────────
def _tokenize(s: str) -> set[str]:
    """Return non-trivial lowercase tokens from a filename stem."""
    stop = {"ausep", "vid", "sco", "wav", "mp4", "mscx",
            "musicxml", "xml", "1", "2", "3", "4", "5",
            "mvt", "movement", "no", "op"}
    tokens = set(re.split(r"[_\-\.\s]+", s.lower()))
    return tokens - stop


def _match_score(audio_stem: str, score_stems: list[str]) -> tuple[str | None, float]:
    """
    Return (best_score_stem, similarity) by token-overlap + SequenceMatcher.
    """
    a_tokens = _tokenize(audio_stem)
    best_match = None
    best_sim   = 0.0

    for s_stem in score_stems:
        s_tokens = _tokenize(s_stem)
        if not a_tokens or not s_tokens:
            continue
        token_overlap = len(a_tokens & s_tokens) / max(len(a_tokens), len(s_tokens))
        seq_ratio     = SequenceMatcher(None, audio_stem.lower(),
                                        s_stem.lower()).ratio()
        combined = 0.6 * token_overlap + 0.4 * seq_ratio
        if combined > best_sim:
            best_sim   = combined
            best_match = s_stem

    return best_match, best_sim


# ─────────────────────────────────────────────────────────────────────────────
def build_score_index() -> dict[str, list[Path]]:
    """Return {instrument: [score_paths]}."""
    index: dict[str, list[Path]] = {}
    for instr in INSTRUMENTS:
        score_dir = SCORES_DIR / instr
        if score_dir.exists():
            index[instr] = list(score_dir.glob("*.musicxml")) + \
                           list(score_dir.glob("*.xml"))
        else:
            index[instr] = []
    return index


def run_alignment() -> dict:
    """
    Re-run alignment for every audio file.
    Populates / updates alignment_status and score_path in the CSV.
    Returns summary stats.
    """
    if not METADATA_CSV.exists():
        log.error("Metadata CSV not found: %s — run generate_metadata.py first", METADATA_CSV)
        return {}

    # Load existing CSV
    with open(METADATA_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fieldnames = rows[0].keys() if rows else []

    score_index = build_score_index()
    stats = {
        "verified": 0,
        "weak":     0,
        "no_score": 0,
        "score_only": 0,
    }

    updated_rows = []
    for row in rows:
        instr = row.get("instrument", "")
        audio = row.get("audio_path", "")

        # Score-only rows: nothing to align
        if row.get("alignment_status") == "score_only":
            stats["score_only"] += 1
            updated_rows.append(row)
            continue

        if not audio:
            updated_rows.append(row)
            continue

        audio_stem = Path(audio).stem
        scores_for_instr = score_index.get(instr, [])
        score_stems = [p.stem for p in scores_for_instr]

        if not score_stems:
            row["alignment_status"] = "weak"
            row["score_path"] = row.get("score_path", "")
            stats["no_score"] += 1
            updated_rows.append(row)
            continue

        best_stem, sim = _match_score(audio_stem, score_stems)

        if best_stem is None or sim == 0:
            row["alignment_status"] = "weak"
            stats["weak"] += 1
        else:
            # Locate full path
            matched_path = next(
                (p for p in scores_for_instr if p.stem == best_stem), None
            )
            if sim >= VERIFIED_SIMILARITY_THRESHOLD:
                row["alignment_status"] = "verified"
                stats["verified"] += 1
                log.info("VERIFIED  %s → %s (sim=%.2f)", audio_stem, best_stem, sim)
            else:
                row["alignment_status"] = "weak"
                stats["weak"] += 1
                log.info("WEAK      %s → %s (sim=%.2f)", audio_stem, best_stem, sim)

            if matched_path and not row.get("score_path"):
                row["score_path"] = str(
                    matched_path.relative_to(SCORES_DIR.parent)
                )

        updated_rows.append(row)

    # Write back
    if updated_rows:
        with open(METADATA_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(updated_rows[0].keys()))
            writer.writeheader()
            writer.writerows(updated_rows)
        log.info("Updated metadata CSV → %s", METADATA_CSV)

    log.info("Alignment summary: %s", stats)
    return stats


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    stats = run_alignment()
    print("Alignment results:")
    for k, v in stats.items():
        print(f"  {k:12s}: {v}")
