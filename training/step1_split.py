"""
step1_split.py – Discover all string-instrument stems in the URMP dataset
and split them 70 / 15 / 15 (train / val / test) by PIECE — not by stem.

No piece ever appears in more than one split.
Multiple stems from the same piece stay in the same split.

Prints:
    Pieces per split
    Stems (recordings) per split
    Instrument distribution per split
"""

from __future__ import annotations

import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Tuple

from training.config import (
    SEED, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, URMP_DIR,
)
from training.utils import find_string_stems

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Core splitting logic
# ─────────────────────────────────────────────────────────────────────────────

def split_stems_by_piece(
    stems: List[dict],
) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    Split *stems* into train / val / test ensuring whole pieces are kept
    together.  Returns (train_stems, val_stems, test_stems).
    """
    # Group stems by piece_id
    piece_groups: dict[int, List[dict]] = defaultdict(list)
    for s in stems:
        piece_groups[s['piece_id']].append(s)

    piece_ids = sorted(piece_groups.keys())

    rng = random.Random(SEED)
    rng.shuffle(piece_ids)

    n       = len(piece_ids)
    n_train = round(n * TRAIN_RATIO)
    n_val   = round(n * VAL_RATIO)
    # Test gets whatever remains
    n_test  = n - n_train - n_val

    train_ids = set(piece_ids[:n_train])
    val_ids   = set(piece_ids[n_train : n_train + n_val])
    test_ids  = set(piece_ids[n_train + n_val :])

    def collect(ids: set[int]) -> List[dict]:
        out = []
        for pid in sorted(ids):
            out.extend(piece_groups[pid])
        return out

    train = collect(train_ids)
    val   = collect(val_ids)
    test  = collect(test_ids)

    # Tag each stem with its split
    for s in train: s['split'] = 'train'
    for s in val:   s['split'] = 'val'
    for s in test:  s['split'] = 'test'

    return train, val, test


# ─────────────────────────────────────────────────────────────────────────────
# Verification helpers
# ─────────────────────────────────────────────────────────────────────────────

def verify_no_leakage(train, val, test) -> None:
    """Assert that no piece_id appears in more than one split."""
    train_ids = {s['piece_id'] for s in train}
    val_ids   = {s['piece_id'] for s in val}
    test_ids  = {s['piece_id'] for s in test}

    assert train_ids.isdisjoint(val_ids),  "LEAKAGE: piece in train AND val"
    assert train_ids.isdisjoint(test_ids), "LEAKAGE: piece in train AND test"
    assert val_ids.isdisjoint(test_ids),   "LEAKAGE: piece in val AND test"
    logger.info("No-leakage check PASSED.")


def print_split_stats(
    train: List[dict],
    val:   List[dict],
    test:  List[dict],
) -> None:
    """Print a formatted summary of the split."""
    splits = [("train", train), ("val", val), ("test", test)]

    header  = f"{'Split':<8}  {'Pieces':>6}  {'Stems':>6}"
    for instr in ["violin", "viola", "cello", "double_bass"]:
        header += f"  {instr[:5]:>5}"
    print("\n" + "=" * 60)
    print("DATA SPLIT SUMMARY")
    print("=" * 60)
    print(header)
    print("-" * 60)

    for split_name, stem_list in splits:
        pieces = {s['piece_id'] for s in stem_list}
        instr_counts = Counter(s['instrument'] for s in stem_list)

        row = f"{split_name:<8}  {len(pieces):>6}  {len(stem_list):>6}"
        for instr in ["violin", "viola", "cello", "double_bass"]:
            row += f"  {instr_counts.get(instr, 0):>5}"
        print(row)

    all_pieces = {s['piece_id'] for s in train + val + test}
    print("-" * 60)
    print(f"{'TOTAL':<8}  {len(all_pieces):>6}  {len(train)+len(val)+len(test):>6}")
    print("=" * 60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def run() -> Tuple[List[dict], List[dict], List[dict]]:
    """
    Discover stems, split, validate, print stats.
    Returns (train_stems, val_stems, test_stems).
    """
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(message)s")

    print("\n[STEP 1] Discovering string-instrument stems …")
    stems = find_string_stems(Path(URMP_DIR))
    print(f" Found {len(stems)} string stems across "
          f"{len({s['piece_id'] for s in stems})} pieces.")

    if not stems:
        raise RuntimeError(
            f"No stems found in {URMP_DIR}. "
            "Check URMP_DIR in config.py."
        )

    train, val, test = split_stems_by_piece(stems)
    verify_no_leakage(train, val, test)
    print_split_stats(train, val, test)

    return train, val, test


if __name__ == "__main__":
    run()
