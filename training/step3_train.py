"""
step3_train.py – Training loops for Model A (NoteErrorClassifier)
and Model B (SequenceQualityEvaluator).

Strategy:
  - Weighted Binary Cross-Entropy (class-imbalance aware) for Model A
  - Smooth-L1 (Huber) loss for Model B quality regression
  - AdamW optimiser, lr = 1e-4
  - Early stopping on val F1 (Model A) or val MAE (Model B), patience = 10
  - Best weights auto-saved under training/outputs/models/
"""

from __future__ import annotations

import json
import logging
import math
import random
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import f1_score
from tqdm import tqdm

from training.config import (
    SEED, BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY,
    MAX_EPOCHS, PATIENCE, DROPOUT,
    MODEL_A_INPUT_DIM, MODEL_A_HIDDEN_DIMS,
    MODEL_B_NOTE_DIM, MODEL_B_HIDDEN_DIM, MODEL_B_LSTM_LAYERS,
    MODELS_DIR, LOGS_DIR,
)
from training.models import NoteErrorClassifier, SequenceQualityEvaluator

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Datasets
# ─────────────────────────────────────────────────────────────────────────────

class NoteDataset(Dataset):
    def __init__(self, samples: List[dict]) -> None:
        super().__init__()
        self.features = torch.from_numpy(
            np.stack([s['feature'] for s in samples]).astype(np.float32)
        )
        self.labels = torch.from_numpy(
            np.stack([s['label'] for s in samples]).astype(np.float32)
        )

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]


class SequenceDataset(Dataset):
    def __init__(self, seqs: List[dict]) -> None:
        super().__init__()
        self.seqs = seqs

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        s = self.seqs[idx]
        feats = torch.from_numpy(s['seq_feats'].astype(np.float32))  # (T, 9)
        score = torch.tensor(s['quality_score'], dtype=torch.float32)
        return feats, score


def _seq_collate(batch):
    """Pad variable-length sequences to max length in the batch."""
    feats_list, scores = zip(*batch)
    max_len    = max(f.size(0) for f in feats_list)
    feat_dim   = feats_list[0].size(1)
    padded     = torch.zeros(len(feats_list), max_len, feat_dim)
    for i, f in enumerate(feats_list):
        padded[i, :f.size(0)] = f
    scores_t   = torch.stack(scores)
    return padded, scores_t


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Ensure deterministic CUDA ops (no-op on CPU, safe to set always)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    # Warn instead of error for ops without a deterministic implementation
    torch.use_deterministic_algorithms(True, warn_only=True)


def _pos_weight(samples: List[dict], label_idx: int) -> float:
    """Compute pos_weight = neg_count / pos_count for a label index."""
    labels = np.stack([s['label'] for s in samples])[:, label_idx]
    n_pos  = labels.sum()
    n_neg  = len(labels) - n_pos
    if n_pos == 0:
        return 1.0
    return float(n_neg / n_pos)


def _feature_scaler(samples: List[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and std for z-score normalisation from training data."""
    X = np.stack([s['feature'] for s in samples]).astype(np.float32)
    mean = X.mean(axis=0)
    std  = X.std(axis=0)
    std[std < 1e-8] = 1.0    # avoid division by zero
    return mean, std


def _apply_scaler(samples: List[dict], mean: np.ndarray, std: np.ndarray) -> List[dict]:
    for s in samples:
        s = dict(s)                                    # shallow copy
        s['feature'] = (s['feature'] - mean) / std
    return [dict(s, feature=(s['feature'])) for s in samples]


def _normalise_all(
    train: List[dict], val: List[dict], test: List[dict]
) -> tuple[List[dict], List[dict], List[dict], np.ndarray, np.ndarray]:
    """Z-score normalise using train statistics only → no leakage."""
    mean, std = _feature_scaler(train)

    def _norm(lst: List[dict]) -> List[dict]:
        out = []
        for s in lst:
            ns = dict(s)
            ns['feature'] = (s['feature'] - mean) / std
            out.append(ns)
        return out

    return _norm(train), _norm(val), _norm(test), mean, std


def _normalise_seq(
    train: List[dict], val: List[dict], test: List[dict],
    mean9: np.ndarray, std9: np.ndarray,
) -> tuple[List[dict], List[dict], List[dict]]:
    """Apply same z-score (first 9 dims) to sequence features."""
    def _norm(lst: List[dict]) -> List[dict]:
        out = []
        for s in lst:
            ns = dict(s)
            ns['seq_feats'] = (s['seq_feats'] - mean9) / std9
            out.append(ns)
        return out
    return _norm(train), _norm(val), _norm(test)


# ─────────────────────────────────────────────────────────────────────────────
# Model A Training
# ─────────────────────────────────────────────────────────────────────────────

def train_model_a(
    train_samples: List[dict],
    val_samples:   List[dict],
) -> tuple[NoteErrorClassifier, dict, np.ndarray, np.ndarray]:
    """
    Train the NoteErrorClassifier.
    Returns (best_model, training_history, feature_mean, feature_std).
    """
    _set_seed(SEED)
    print(f"\n[MODEL A] Training NoteErrorClassifier on {DEVICE} …")

    # Normalise
    train_n, val_n, _, mean, std = _normalise_all(train_samples, val_samples, [])

    train_ds = NoteDataset(train_n)
    val_ds   = NoteDataset(val_n)

    # Use pos_weight in the loss to handle class imbalance (no sampler needed —
    # WeightedRandomSampler would conflict with the per-label pos_weight values).
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, drop_last=False)

    model = NoteErrorClassifier(
        input_dim   = MODEL_A_INPUT_DIM,
        hidden_dims = MODEL_A_HIDDEN_DIMS,
        dropout     = DROPOUT,
    ).to(DEVICE)

    # Per-label positive weights for weighted BCE
    pos_weights = torch.tensor(
        [_pos_weight(train_n, i) for i in range(4)],
        dtype=torch.float32, device=DEVICE,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimiser = torch.optim.AdamW(model.parameters(),
                                  lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode='max', factor=0.5, patience=5,
    )

    history = {'train_loss': [], 'val_loss': [], 'val_f1': []}
    best_val_f1  = -1.0
    patience_cnt = 0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = MODELS_DIR / "model_a_best.pt"

    for epoch in range(1, MAX_EPOCHS + 1):
        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimiser.zero_grad()
            logits = model(X)
            loss   = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            epoch_loss += loss.item() * len(X)
        epoch_loss /= len(train_ds)

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        all_preds, all_true = [], []
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                logits  = model(X)
                val_loss += criterion(logits, y).item() * len(X)
                probs    = torch.sigmoid(logits).cpu().numpy()
                preds    = (probs >= 0.5).astype(int)
                all_preds.append(preds)
                all_true.append(y.cpu().numpy().astype(int))

        val_loss /= len(val_ds)
        preds_all = np.vstack(all_preds)
        true_all  = np.vstack(all_true)
        # Macro F1 over first 3 error labels (exclude correct_note from optimisation)
        val_f1 = f1_score(true_all[:, :3], preds_all[:, :3],
                          average='macro', zero_division=0)
        scheduler.step(val_f1)

        history['train_loss'].append(epoch_loss)
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_f1)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{MAX_EPOCHS} | "
                  f"loss {epoch_loss:.4f} | val_loss {val_loss:.4f} | "
                  f"val_F1 {val_f1:.4f}")

        # ── Early stopping ────────────────────────────────────────────────
        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1  = val_f1
            patience_cnt = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"  Early stop at epoch {epoch} (best F1={best_val_f1:.4f})")
                break

    # Load best weights
    model.load_state_dict(torch.load(best_path, map_location=DEVICE,
                                     weights_only=True))
    print(f"  Model A best val F1 = {best_val_f1:.4f}")
    return model, history, mean, std


# ─────────────────────────────────────────────────────────────────────────────
# Model B Training
# ─────────────────────────────────────────────────────────────────────────────

def train_model_b(
    train_seqs: List[dict],
    val_seqs:   List[dict],
    mean9:      np.ndarray,
    std9:       np.ndarray,
) -> tuple[SequenceQualityEvaluator, dict]:
    """
    Train SequenceQualityEvaluator.
    Returns (best_model, training_history).
    """
    _set_seed(SEED)
    print(f"\n[MODEL B] Training SequenceQualityEvaluator on {DEVICE} …")

    # Apply same note-level normalisation (first 9 features)
    train_n, val_n, _ = _normalise_seq(train_seqs, val_seqs, [], mean9, std9)

    train_ds = SequenceDataset(train_n)
    val_ds   = SequenceDataset(val_n)

    train_loader = DataLoader(train_ds, batch_size=min(BATCH_SIZE, len(train_ds)),
                              shuffle=True, collate_fn=_seq_collate, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=min(BATCH_SIZE, len(val_ds)),
                              shuffle=False, collate_fn=_seq_collate, drop_last=False)

    model = SequenceQualityEvaluator(
        input_dim  = MODEL_B_NOTE_DIM,
        hidden_dim = MODEL_B_HIDDEN_DIM,
        num_layers = MODEL_B_LSTM_LAYERS,
        dropout    = DROPOUT,
    ).to(DEVICE)

    criterion = nn.SmoothL1Loss()
    optimiser = torch.optim.AdamW(model.parameters(),
                                  lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode='min', factor=0.5, patience=5,
    )

    history   = {'train_loss': [], 'val_mae': []}
    best_mae  = math.inf
    patience_cnt = 0
    best_path = MODELS_DIR / "model_b_best.pt"

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for seqs, scores in train_loader:
            seqs, scores = seqs.to(DEVICE), scores.to(DEVICE)
            optimiser.zero_grad()
            preds = model(seqs)
            loss  = criterion(preds, scores)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            epoch_loss += loss.item() * len(seqs)
        epoch_loss /= max(len(train_ds), 1)

        model.eval()
        mae_sum = 0.0
        n_eval  = 0
        with torch.no_grad():
            for seqs, scores in val_loader:
                seqs, scores = seqs.to(DEVICE), scores.to(DEVICE)
                preds   = model(seqs)
                mae_sum += (preds - scores).abs().sum().item()
                n_eval  += len(seqs)

        val_mae = mae_sum / max(n_eval, 1)
        scheduler.step(val_mae)

        history['train_loss'].append(epoch_loss)
        history['val_mae'].append(val_mae)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{MAX_EPOCHS} | "
                  f"loss {epoch_loss:.4f} | val_MAE {val_mae:.2f}")

        if val_mae < best_mae - 0.01:
            best_mae     = val_mae
            patience_cnt = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"  Early stop at epoch {epoch} (best MAE={best_mae:.2f})")
                break

    model.load_state_dict(torch.load(best_path, map_location=DEVICE,
                                     weights_only=True))
    print(f"  Model B best val MAE = {best_mae:.2f}")
    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def run(
    train_notes: List[dict], val_notes: List[dict],
    train_seqs:  List[dict], val_seqs:  List[dict],
) -> tuple:
    print("\n[STEP 3] Training …")
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    model_a, hist_a, feat_mean, feat_std = train_model_a(train_notes, val_notes)
    model_b, hist_b = train_model_b(
        train_seqs, val_seqs,
        feat_mean[:MODEL_B_NOTE_DIM],
        feat_std[:MODEL_B_NOTE_DIM],
    )

    # Save scaler
    import numpy as np
    np.save(str(MODELS_DIR / "feature_mean.npy"), feat_mean)
    np.save(str(MODELS_DIR / "feature_std.npy"),  feat_std)

    # Save training logs
    import json
    with open(LOGS_DIR / "train_history.json", "w") as f:
        json.dump({'model_a': hist_a, 'model_b': hist_b}, f, indent=2)

    return model_a, model_b, feat_mean, feat_std
