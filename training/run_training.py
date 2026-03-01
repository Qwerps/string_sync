"""
run_training.py – Master orchestrator for the StringSync ML pipeline.

Runs all steps in order:
    1. Data split (by piece, no leakage)
    2. Feature extraction (annotation + audio → 24-dim vectors)
    3. Training (Model A: FFN  |  Model B: BiLSTM)
    4. Evaluation (test set only)

Usage:
    python -m training.run_training            # full pipeline
    python -m training.run_training --skip-features  # reuse saved features
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

# ─── Setup logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Imports ──────────────────────────────────────────────────────────────────
from training.config import (
    SEED, FEATURES_DIR, MODELS_DIR, LOGS_DIR,
    MODEL_A_INPUT_DIM, MODEL_A_HIDDEN_DIMS, DROPOUT,
    MODEL_B_NOTE_DIM, MODEL_B_HIDDEN_DIM, MODEL_B_LSTM_LAYERS,
)

# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="StringSync training pipeline")
    parser.add_argument("--skip-features", action="store_true",
                        help="Skip feature extraction and reload from disk")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training (reload saved model weights)")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  S T R I N G S Y N C   T R A I N I N G   P I P E L I N E")
    print("=" * 60)
    print(f"  Seed   : {SEED}")
    print(f"  Device : {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    # ── STEP 1: Split ────────────────────────────────────────────────────────
    from training.step1_split import run as run_split
    train_stems, val_stems, test_stems = run_split()

    # ── STEP 2: Features ─────────────────────────────────────────────────────
    from training.step2_features import run as run_features, load_features

    if args.skip_features and (FEATURES_DIR / "train_notes.pkl").exists():
        print("\n[STEP 2] Loading cached features …")
        train_notes = load_features("train_notes.pkl")
        val_notes   = load_features("val_notes.pkl")
        test_notes  = load_features("test_notes.pkl")
        train_seqs  = load_features("train_seqs.pkl")
        val_seqs    = load_features("val_seqs.pkl")
        test_seqs   = load_features("test_seqs.pkl")
        print(f"  Loaded — train: {len(train_notes)}, val: {len(val_notes)}, "
              f"test: {len(test_notes)} notes")
    else:
        (train_notes, val_notes, test_notes,
         train_seqs, val_seqs, test_seqs) = run_features(
            train_stems, val_stems, test_stems
        )

    if not train_notes:
        logger.error("No training samples extracted. Aborting.")
        sys.exit(1)

    # ── STEP 3: Training ─────────────────────────────────────────────────────
    from training.models import NoteErrorClassifier, SequenceQualityEvaluator

    if args.skip_train and (MODELS_DIR / "model_a_best.pt").exists():
        print("\n[STEP 3] Loading pre-trained model weights …")
        feat_mean = np.load(str(MODELS_DIR / "feature_mean.npy"))
        feat_std  = np.load(str(MODELS_DIR / "feature_std.npy"))

        model_a = NoteErrorClassifier(
            input_dim=MODEL_A_INPUT_DIM, hidden_dims=MODEL_A_HIDDEN_DIMS, dropout=DROPOUT)
        model_a.load_state_dict(torch.load(
            str(MODELS_DIR / "model_a_best.pt"),
            map_location="cpu", weights_only=True))

        model_b = SequenceQualityEvaluator(
            input_dim=MODEL_B_NOTE_DIM, hidden_dim=MODEL_B_HIDDEN_DIM,
            num_layers=MODEL_B_LSTM_LAYERS, dropout=DROPOUT)
        model_b.load_state_dict(torch.load(
            str(MODELS_DIR / "model_b_best.pt"),
            map_location="cpu", weights_only=True))
    else:
        from training.step3_train import run as run_train
        model_a, model_b, feat_mean, feat_std = run_train(
            train_notes, val_notes, train_seqs, val_seqs
        )

    # ── STEP 4: Evaluation ───────────────────────────────────────────────────
    from training.step4_evaluate import run as run_eval
    final_metrics = run_eval(
        model_a, model_b,
        test_notes, test_seqs,
        feat_mean, feat_std,
        val_notes=val_notes,
    )

    # ── Final Summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  F I N A L   R E S U L T S")
    print("=" * 60)

    ma = final_metrics.get('model_a', {})
    mb = final_metrics.get('model_b', {})

    print("\n  Model A – Note-Level Error Detection (test set):")
    for lbl in ['pitch_error', 'rhythm_error', 'duration_error']:
        m = ma.get(lbl, {})
        p = m.get('precision', 0.0)
        r = m.get('recall',    0.0)
        f = m.get('f1',        0.0)
        fr= m.get('fpr',       1.0)
        ok_p   = "✓" if p  >= 0.90 else "✗"
        ok_r   = "✓" if r  >= 0.90 else "✗"
        ok_fpr = "✓" if fr <= 0.10 else "✗"
        print(f"    {lbl:<16}  P{ok_p}={p:.3f}  R{ok_r}={r:.3f}  "
              f"F1={f:.3f}  FPR{ok_fpr}={fr:.3f}")

    macro_f1 = ma.get('macro_f1', 0.0)
    print(f"    {'MACRO F1':<26} {macro_f1:.4f}")

    print(f"\n  Model B – Quality Scoring (test set):")
    print(f"    MAE  = {mb.get('mae', 0.0):.2f}")
    print(f"    RMSE = {mb.get('rmse', 0.0):.2f}")

    print(f"\n  Outputs saved to:  {LOGS_DIR}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
