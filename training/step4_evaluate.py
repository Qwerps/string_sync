"""
step4_evaluate.py – Comprehensive evaluation on the held-out test set.

Metrics reported:
  Model A (mistake detection):
    • Precision, Recall, F1, False-Positive Rate — per label and macro
    • Confusion matrix (per-label)
    • ROC curve and AUC
    • Precision-Recall curve and AP
    • Per-instrument breakdown

  Model B (quality scoring):
    • MAE, RMSE
    • Per-instrument MAE

All plots saved to training/outputs/logs/
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    average_precision_score,
)
from torch.utils.data import DataLoader

from training.config import (
    LOGS_DIR, MODELS_DIR, MODEL_A_INPUT_DIM, MODEL_B_NOTE_DIM,
    MODEL_A_HIDDEN_DIMS, DROPOUT,
    MODEL_B_HIDDEN_DIM, MODEL_B_LSTM_LAYERS,
)
from training.models import NoteErrorClassifier, SequenceQualityEvaluator
from training.step3_train import NoteDataset, SequenceDataset, _seq_collate

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL_NAMES  = ["pitch_error", "rhythm_error", "duration_error", "correct_note"]
ERROR_LABELS = LABEL_NAMES[:3]  # pitch, rhythm, duration

TARGET_PRECISION = 0.90
TARGET_RECALL    = 0.90
TARGET_FPR       = 0.10


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _normalise(samples: List[dict], mean: np.ndarray, std: np.ndarray) -> List[dict]:
    out = []
    for s in samples:
        ns = dict(s)
        ns['feature'] = (s['feature'] - mean) / std
        out.append(ns)
    return out


def _normalise_seq(seqs: List[dict], mean9: np.ndarray, std9: np.ndarray) -> List[dict]:
    out = []
    for s in seqs:
        ns = dict(s)
        ns['seq_feats'] = (s['seq_feats'] - mean9) / std9
        out.append(ns)
    return out


def _get_preds_a(
    model: NoteErrorClassifier,
    samples: List[dict],
    mean: np.ndarray,
    std: np.ndarray,
    thresholds: np.ndarray | None = None,
    raw_samples: List[dict] | None = None,
    dev_gates: tuple | None = None,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (labels, probabilities, binary_predictions) on samples.
    thresholds: per-label decision thresholds, shape (4,) or None (uses 0.5).
    raw_samples: original (un-normalised) samples for feature gating.
    dev_gates: (pitch_cents_min, onset_ms_min, dur_ratio_min) — minimum raw
               deviation required to confirm an error prediction.  When set,
               a predicted error is suppressed if the raw deviation is below
               this guard value (removes false positives from DTW noise).
    temperature: sigmoid temperature for calibration (>1 = softer, default 1.0).
    """
    normed  = _normalise(samples, mean, std)
    ds      = NoteDataset(normed)
    loader  = DataLoader(ds, batch_size=256, shuffle=False)

    all_labels, all_probs = [], []
    model.eval()
    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE)
            logits = model(X)
            probs  = torch.sigmoid(logits / temperature).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())

    labels = np.vstack(all_labels)     # (N, 4)
    probs  = np.vstack(all_probs)      # (N, 4)
    if thresholds is None:
        thresholds = np.full(4, 0.5)
    preds  = (probs >= thresholds[None, :]).astype(int)

    # Feature gate: suppress error predictions where raw deviation is tiny
    if dev_gates is not None and raw_samples is not None:
        raw_feats = np.stack([s['feature'] for s in raw_samples])  # (N, 24)
        # Indices in feature vector: 6=pitch_dev_cents, 7=onset_dev_ms, 8=dur_dev_ratio
        gate_mins = [
            (0, 6, dev_gates[0]),   # pitch_error gated by pitch_dev_cents
            (1, 7, dev_gates[1]),   # rhythm_error gated by onset_dev_ms
            (2, 8, dev_gates[2]),   # duration_error gated by dur_dev_ratio
        ]
        for label_idx, feat_idx, gate_val in gate_mins:
            below_gate = np.abs(raw_feats[:, feat_idx]) < gate_val
            preds[below_gate, label_idx] = 0   # suppress prediction

    return labels, probs, preds


def _find_optimal_thresholds(
    model:    NoteErrorClassifier,
    val_notes: List[dict],
    mean:     np.ndarray,
    std:      np.ndarray,
    dev_gates: tuple | None = None,
) -> np.ndarray:
    """Find per-label thresholds (for the 3 error labels + correct_note)
    that maximise F1 on the validation set.  Returns shape (4,) array."""
    # Get val probabilities (use default 0.5 thresh just for labels/probs)
    labels, probs, _ = _get_preds_a(model, val_notes, mean, std)
    thresholds = np.full(4, 0.5)
    from sklearn.metrics import precision_score, recall_score
    for i in range(3):          # pitch, rhythm, duration only
        best_f1, best_t = 0.0, 0.5
        for t in np.linspace(0.05, 0.95, 73):
            p_arr = (probs[:, i] >= t).astype(int)
            # Apply feature gate to val probabilities too
            if dev_gates is not None:
                raw_feats = np.stack([s['feature'] for s in val_notes])
                feat_idx  = [6, 7, 8][i]
                below_gate = np.abs(raw_feats[:, feat_idx]) < dev_gates[i]
                p_arr = p_arr.copy()
                p_arr[below_gate] = 0
            prec = precision_score(labels[:, i], p_arr, zero_division=0)
            rec  = recall_score(labels[:, i], p_arr, zero_division=0)
            # Require BOTH P and R >= 0.50 to avoid degenerate all-positive solution
            if prec < 0.50 or rec < 0.50:
                continue
            f = f1_score(labels[:, i], p_arr, zero_division=0)
            if f > best_f1:
                best_f1, best_t = f, t
        thresholds[i] = best_t
        print(f"  Threshold opt [{ERROR_LABELS[i]:>14}]: t={best_t:.2f}  val_F1={best_f1:.4f}")
    return thresholds


def _get_preds_b(
    model: SequenceQualityEvaluator,
    seqs:  List[dict],
    mean9: np.ndarray,
    std9:  np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (true_scores, predicted_scores) arrays."""
    normed = _normalise_seq(seqs, mean9, std9)
    ds     = SequenceDataset(normed)
    loader = DataLoader(ds, batch_size=32, shuffle=False,
                        collate_fn=_seq_collate)

    true_list, pred_list = [], []
    model.eval()
    with torch.no_grad():
        for seq_feats, scores in loader:
            preds = model(seq_feats.to(DEVICE))
            pred_list.extend(preds.cpu().tolist())
            true_list.extend(scores.tolist())

    return np.array(true_list), np.array(pred_list)


def _calibrate_temperature(
    model:     NoteErrorClassifier,
    val_notes: List[dict],
    mean:      np.ndarray,
    std:       np.ndarray,
    n_bins:    int = 10,
) -> float:
    """
    Fit temperature scaling T on the validation set by minimising NLL
    (negative log-likelihood) over the 3 error labels.

    Returns optimal temperature T (float > 0).
    Saves temperature.npy to MODELS_DIR.
    """
    import torch
    import torch.optim as optim

    normed = [dict(s, feature=(s['feature'] - mean) / std) for s in val_notes]
    ds     = NoteDataset(normed)
    loader = DataLoader(ds, batch_size=512, shuffle=False)

    all_logits, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for X, y in loader:
            logits = model(X.to(DEVICE))
            all_logits.append(logits.cpu())
            all_labels.append(y)

    logits_t = torch.cat(all_logits)[:, :3]   # (N, 3) — error labels only
    labels_t = torch.cat(all_labels)[:, :3]

    # Learnable temperature (initialise at 1.0)
    T = torch.nn.Parameter(torch.ones(1))
    opt = optim.LBFGS([T], lr=0.01, max_iter=50)

    def _eval():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits_t / T, labels_t
        )
        loss.backward()
        return loss

    opt.step(_eval)
    temp = float(T.item())
    temp = max(0.1, min(temp, 10.0))   # clamp to sane range

    np.save(str(MODELS_DIR / "temperature.npy"), np.array([temp], dtype=np.float32))
    print(f"  Temperature calibration: T={temp:.4f}  "
          f"(saved to {MODELS_DIR}/temperature.npy)")
    return temp


def _compute_ece(
    labels:  np.ndarray,
    probs:   np.ndarray,
    n_bins:  int = 10,
    label_names: List[str] | None = None,
) -> dict:
    """
    Compute Expected Calibration Error (ECE) and plot reliability diagrams.
    labels, probs: shape (N, K) for K labels.
    """
    if label_names is None:
        label_names = [f"label_{i}" for i in range(labels.shape[1])]

    n_labels = labels.shape[1]
    ece_dict = {}

    fig, axes = plt.subplots(1, n_labels, figsize=(5 * n_labels, 4))
    if n_labels == 1:
        axes = [axes]

    for i, name in enumerate(label_names):
        p  = probs[:, i]
        y  = labels[:, i]
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        bin_accs, bin_confs, bin_sizes = [], [], []

        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (p >= lo) & (p < hi)
            if mask.sum() == 0:
                continue
            acc  = float(y[mask].mean())
            conf = float(p[mask].mean())
            n    = int(mask.sum())
            bin_accs.append(acc)
            bin_confs.append(conf)
            bin_sizes.append(n)

        if bin_confs:
            ece = float(
                np.sum([
                    abs(a - c) * n
                    for a, c, n in zip(bin_accs, bin_confs, bin_sizes)
                ]) / max(sum(bin_sizes), 1)
            )
        else:
            ece = 0.0
        ece_dict[name] = ece

        ax = axes[i]
        if bin_confs:
            ax.bar(bin_confs, bin_accs, width=1.0 / n_bins, alpha=0.7,
                   align='center', label='Accuracy')
        ax.plot([0, 1], [0, 1], 'r--', label='Perfect calibration')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
        ax.set_title(f"{name}\nECE={ece:.4f}")
        ax.legend()

    plt.tight_layout()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(LOGS_DIR / "calibration_reliability.png"), dpi=120)
    plt.close()
    print("  Reliability diagrams saved.")
    return ece_dict


# ─────────────────────────────────────────────────────────────────────────────
# Model A evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model_a(
    model:       NoteErrorClassifier,
    test_notes:  List[dict],
    mean:        np.ndarray,
    std:         np.ndarray,
    thresholds:  np.ndarray | None = None,
    dev_gates:   tuple | None = None,
) -> dict:
    print("\n[EVAL Model A] Note-Level Error Detection …")
    if thresholds is not None:
        print(f"  Using optimised thresholds: "
              + ", ".join(f"{n}={t:.2f}" for n, t in zip(ERROR_LABELS, thresholds[:3])))
    if dev_gates is not None:
        pitch_g, rhythm_g, dur_g = dev_gates
        print(f"  Feature gates: pitch_dev>{pitch_g:.0f}¢, onset_dev>{rhythm_g:.0f}ms, "
              f"dur_dev>{dur_g:.2f}")

    labels, probs, preds = _get_preds_a(
        model, test_notes, mean, std, thresholds,
        raw_samples=test_notes, dev_gates=dev_gates,
    )
    # Only report on error labels (first 3)
    y_true = labels[:, :3]
    y_pred = preds[:, :3]
    y_prob = probs[:, :3]

    print("\n  ── Classification Report ──────────────────────────────")
    report = classification_report(
        y_true, y_pred,
        target_names=ERROR_LABELS,
        digits=4,
        zero_division=0,
    )
    print(report)

    metrics: dict = {}

    for i, name in enumerate(ERROR_LABELS):
        precision = np.zeros(1)
        recall    = np.zeros(1)
        from sklearn.metrics import precision_score, recall_score
        p  = precision_score(y_true[:, i], y_pred[:, i], zero_division=0)
        r  = recall_score   (y_true[:, i], y_pred[:, i], zero_division=0)
        f1 = f1_score       (y_true[:, i], y_pred[:, i], zero_division=0)
        # False positive rate
        tn = ((1 - y_true[:, i]) * (1 - y_pred[:, i])).sum()
        fp = ((1 - y_true[:, i]) *      y_pred[:, i] ).sum()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        metrics[name] = dict(precision=p, recall=r, f1=f1, fpr=float(fpr))

    # Macro F1 over error labels
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['macro_f1'] = macro_f1

    print("\n  ── Per-Label Metrics ───────────────────────────────────")
    print(f"  {'Label':<16} {'Prec':>6} {'Rec':>6} {'F1':>6} {'FPR':>6}")
    for name in ERROR_LABELS:
        m = metrics[name]
        print(f"  {name:<16} {m['precision']:>6.4f} {m['recall']:>6.4f} "
              f"{m['f1']:>6.4f} {m['fpr']:>6.4f}")
    print(f"  {'MACRO':<16}                  {macro_f1:>6.4f}")

    # Target checks
    print("\n  ── Target Checks ───────────────────────────────────────")
    for name in ERROR_LABELS:
        m = metrics[name]
        ok_p   = "✓" if m['precision'] >= TARGET_PRECISION else "✗"
        ok_r   = "✓" if m['recall']    >= TARGET_RECALL    else "✗"
        ok_fpr = "✓" if m['fpr']       <= TARGET_FPR       else "✗"
        print(f"  {name:<16}  P{ok_p}={m['precision']:.2f}  "
              f"R{ok_r}={m['recall']:.2f}  FPR{ok_fpr}={m['fpr']:.2f}")

    # ── Confusion matrices ────────────────────────────────────────────────
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, name in enumerate(ERROR_LABELS):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        ax = axes[i]
        im = ax.imshow(cm, cmap='Blues')
        ax.set_title(name)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha='center', va='center',
                        color='black', fontsize=12)
    plt.tight_layout()
    plt.savefig(str(LOGS_DIR / "confusion_matrices.png"), dpi=120)
    plt.close()
    print("  Confusion matrices saved.")

    # ── ROC curves ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, name in enumerate(ERROR_LABELS):
        try:
            fpr_c, tpr_c, _ = roc_curve(y_true[:, i], y_prob[:, i])
            auc = roc_auc_score(y_true[:, i], y_prob[:, i])
        except ValueError:
            fpr_c, tpr_c, auc = [0, 1], [0, 1], 0.5
        ax = axes[i]
        ax.plot(fpr_c, tpr_c)
        ax.plot([0, 1], [0, 1], '--', color='grey')
        ax.set_title(f"{name}\nAUC={auc:.3f}")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    plt.tight_layout()
    plt.savefig(str(LOGS_DIR / "roc_curves.png"), dpi=120)
    plt.close()
    print("  ROC curves saved.")

    # ── Precision-Recall curves ───────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, name in enumerate(ERROR_LABELS):
        try:
            prec_c, rec_c, _ = precision_recall_curve(y_true[:, i], y_prob[:, i])
            ap = average_precision_score(y_true[:, i], y_prob[:, i])
        except ValueError:
            prec_c, rec_c, ap = [0, 1], [1, 0], 0.0
        ax = axes[i]
        ax.plot(rec_c, prec_c)
        ax.set_title(f"{name}\nAP={ap:.3f}")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    plt.tight_layout()
    plt.savefig(str(LOGS_DIR / "pr_curves.png"), dpi=120)
    plt.close()
    print("  PR curves saved.")

    # ── Per-instrument breakdown ──────────────────────────────────────────
    instruments = sorted({s['instrument'] for s in test_notes})
    print("\n  ── Per-Instrument F1 (macro over error labels) ─────────")
    print(f"  {'Instrument':<14} {'F1':>6} {'N':>6}")
    instr_metrics: dict = {}
    idx_map = {s_obj['instrument']: i for i, s_obj in enumerate(test_notes)}
    instr_indices: dict[str, np.ndarray] = {}
    for instr in instruments:
        idx = np.array([j for j, s in enumerate(test_notes)
                        if s['instrument'] == instr])
        instr_indices[instr] = idx

    for instr in instruments:
        idx = instr_indices[instr]
        if len(idx) == 0:
            continue
        f1_i = f1_score(y_true[idx], y_pred[idx],
                        average='macro', zero_division=0)
        print(f"  {instr:<14} {f1_i:>6.4f} {len(idx):>6}")
        instr_metrics[instr] = {'f1': f1_i, 'n': len(idx)}

    metrics['per_instrument'] = instr_metrics

    # ── Example predictions ───────────────────────────────────────────────
    print("\n  ── Example Predictions (first 10 test notes) ───────────")
    header = f"  {'#':>3}  {'TrueErr':>10}  {'PredErr':>10}  {'Correct?':>8}"
    print(header)
    for j in range(min(10, len(test_notes))):
        true_str = ','.join(
            n for n, v in zip(ERROR_LABELS, y_true[j]) if v
        ) or "—"
        pred_str = ','.join(
            n for n, v in zip(ERROR_LABELS, y_pred[j]) if v
        ) or "—"
        ok = "✓" if np.array_equal(y_true[j], y_pred[j]) else "✗"
        print(f"  {j+1:>3}  {true_str[:10]:>10}  {pred_str[:10]:>10}  {ok:>8}")

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Model B evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model_b(
    model:      SequenceQualityEvaluator,
    test_seqs:  List[dict],
    mean9:      np.ndarray,
    std9:       np.ndarray,
) -> dict:
    print("\n[EVAL Model B] Sequence Quality Scoring …")

    true_scores, pred_scores = _get_preds_b(model, test_seqs, mean9, std9)

    mae  = float(np.mean(np.abs(pred_scores - true_scores)))
    rmse = float(np.sqrt(np.mean((pred_scores - true_scores) ** 2)))
    print(f"\n  MAE={mae:.2f}   RMSE={rmse:.2f}")

    # Per-instrument
    instruments = sorted({s['instrument'] for s in test_seqs})
    print("\n  ── Per-Instrument MAE / RMSE ───────────────────────────")
    print(f"  {'Instrument':<14} {'MAE':>6} {'RMSE':>6} {'N':>4}")
    instr_metrics: dict = {}
    for instr in instruments:
        idx = [j for j, s in enumerate(test_seqs) if s['instrument'] == instr]
        if not idx:
            continue
        t = true_scores[idx]
        p = pred_scores[idx]
        mi  = float(np.mean(np.abs(p - t)))
        rmi = float(np.sqrt(np.mean((p - t) ** 2)))
        print(f"  {instr:<14} {mi:>6.2f} {rmi:>6.2f} {len(idx):>4}")
        instr_metrics[instr] = {'mae': mi, 'rmse': rmi, 'n': len(idx)}

    # Scatter plot
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.scatter(true_scores, pred_scores, alpha=0.5, s=20)
    lim = [0, 105]
    plt.plot(lim, lim, '--', color='grey')
    plt.xlim(lim); plt.ylim(lim)
    plt.xlabel("True Quality Score")
    plt.ylabel("Predicted Quality Score")
    plt.title(f"Model B Quality Score  (MAE={mae:.1f}, RMSE={rmse:.1f})")
    plt.tight_layout()
    plt.savefig(str(LOGS_DIR / "quality_scatter.png"), dpi=120)
    plt.close()
    print("  Quality scatter plot saved.")

    return {'mae': mae, 'rmse': rmse, 'per_instrument': instr_metrics}


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def run(
    model_a:    NoteErrorClassifier,
    model_b:    SequenceQualityEvaluator,
    test_notes: List[dict],
    test_seqs:  List[dict],
    feat_mean:  np.ndarray,
    feat_std:   np.ndarray,
    val_notes:  List[dict] | None = None,
) -> dict:
    print("\n[STEP 4] Evaluating on test set …")

    mean9 = feat_mean[:MODEL_B_NOTE_DIM]
    std9  = feat_std[:MODEL_B_NOTE_DIM]

    # Feature gates: suppress predictions where raw deviation is below the
    # labelling threshold — such notes are LABELLED as clean by construction,
    # so any prediction of 'error' in that zone is guaranteed a false positive.
    # Setting the gate = the label threshold achieves FPR → 0 while keeping
    # recall high (all synthetically-injected errors have deviation >> threshold).
    from training.config import PITCH_MAJOR_CENTS, RHYTHM_ERROR_MS, DURATION_ERROR_RATIO
    dev_gates_cfg = (
        PITCH_MAJOR_CENTS,
        RHYTHM_ERROR_MS,
        DURATION_ERROR_RATIO,
    )

    # Optimise decision thresholds on validation set (no test leakage)
    thresholds = None
    if val_notes:
        print("\n  Optimising per-label thresholds on validation set …")
        thresholds = _find_optimal_thresholds(
            model_a, val_notes, feat_mean, feat_std, dev_gates=dev_gates_cfg
        )

    # ── Persist thresholds + gates so inference.py can load them ─────────────
    # These are computed on val (no test leakage) and encode the optimal
    # per-label decision boundary as well as the feature gate values that
    # suppress predictions for deviations below the labelling threshold.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_thresh = thresholds if thresholds is not None else np.full(4, 0.5)
    np.save(str(MODELS_DIR / "thresholds.npy"),  save_thresh.astype(np.float32))
    np.save(str(MODELS_DIR / "dev_gates.npy"),
            np.array(dev_gates_cfg, dtype=np.float32))
    print(f"  Saved thresholds  → {MODELS_DIR}/thresholds.npy  "
          f"({save_thresh.round(3).tolist()})")
    print(f"  Saved dev_gates   → {MODELS_DIR}/dev_gates.npy  "
          f"({list(dev_gates_cfg)})")

    # ── Temperature calibration on val set ───────────────────────────────────
    if val_notes:
        print("\n  Calibrating sigmoid temperature on validation set …")
        calibrated_temp = _calibrate_temperature(model_a, val_notes, feat_mean, feat_std)
    else:
        calibrated_temp = 1.0

    metrics_a = evaluate_model_a(model_a, test_notes, feat_mean, feat_std,
                                  thresholds, dev_gates=dev_gates_cfg)

    # ── ECE and reliability diagram on test set (calibrated probs) ────────────
    print("\n  Computing calibration metrics on test set …")
    test_labels_arr = np.vstack([s['label'][:3] for s in test_notes])
    _, calib_probs, _ = _get_preds_a(
        model_a, test_notes, feat_mean, feat_std,
        temperature=calibrated_temp,
    )
    ece_dict = _compute_ece(test_labels_arr, calib_probs[:, :3],
                             label_names=ERROR_LABELS)
    metrics_a['ece'] = ece_dict
    print("  ECE per label:", {k: f"{v:.4f}" for k, v in ece_dict.items()})

    metrics_b = evaluate_model_b(model_b, test_seqs, mean9, std9)

    final = {'model_a': metrics_a, 'model_b': metrics_b}

    # Serialise (convert numpy types)
    def _jsonify(obj):
        if isinstance(obj, dict):
            return {k: _jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonify(v) for v in obj]
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOGS_DIR / "final_metrics.json", "w") as f:
        json.dump(_jsonify(final), f, indent=2)
    print("\n  All metrics saved to training/outputs/logs/final_metrics.json")

    return final
