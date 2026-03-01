"""
models.py – PyTorch model architectures.

Model A: NoteErrorClassifier
    3-layer feedforward + BatchNorm + Dropout
    Input:  feature vector per note
    Output: 4 logits [pitch_error, rhythm_error, duration_error, correct_note]

Model B: SequenceQualityEvaluator
    BiLSTM + attention + global pooling
    Input:  sequence of note embedding vectors
    Output: scalar quality score ∈ [0, 100]
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Model A
# ─────────────────────────────────────────────────────────────────────────────

class NoteErrorClassifier(nn.Module):
    """
    Feed-forward note-level error classifier.

    Outputs 4 independent logits (apply sigmoid for probabilities):
        [pitch_error, rhythm_error, duration_error, correct_note]
    """

    LABEL_NAMES = ["pitch_error", "rhythm_error", "duration_error", "correct_note"]

    def __init__(
        self,
        input_dim:   int        = 24,
        hidden_dims: list[int]  = None,
        dropout:     float      = 0.3,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        layers: list[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(in_d, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            in_d = h

        self.backbone = nn.Sequential(*layers)
        self.head     = nn.Linear(in_d, 4)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: FloatTensor of shape (batch, input_dim)
        Returns:
            logits: FloatTensor of shape (batch, 4)
        """
        return self.head(self.backbone(x))


# ─────────────────────────────────────────────────────────────────────────────
# Model B
# ─────────────────────────────────────────────────────────────────────────────

class SequenceQualityEvaluator(nn.Module):
    """
    Bidirectional LSTM sequence evaluator.

    Given a sequence of per-note feature vectors, produces a scalar quality
    score representing overall performance quality (0 = poor, 100 = perfect).

    Architecture:
        BiLSTM  →  additive attention pooling  →  FFN head  →  clamp[0,100]
    """

    def __init__(
        self,
        input_dim:   int   = 9,
        hidden_dim:  int   = 64,
        num_layers:  int   = 2,
        dropout:     float = 0.3,
    ) -> None:
        super().__init__()

        lstm_drop = dropout if num_layers > 1 else 0.0
        self.bilstm = nn.LSTM(
            input_size    = input_dim,
            hidden_size   = hidden_dim,
            num_layers    = num_layers,
            batch_first   = True,
            bidirectional = True,
            dropout       = lstm_drop,
        )

        self.attn_fc = nn.Linear(hidden_dim * 2, 1)

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.bilstm.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: FloatTensor of shape (batch, seq_len, input_dim)
               OR (seq_len, input_dim) for a single sequence.
        Returns:
            score: FloatTensor scalar (or shape (batch,)) ∈ [0, 100]
        """
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)    # → (1, seq_len, input_dim)
            squeeze = True

        lstm_out, _ = self.bilstm(x)                          # (B, T, 2H)
        attn_w = torch.softmax(self.attn_fc(lstm_out), dim=1) # (B, T, 1)
        context = (attn_w * lstm_out).sum(dim=1)              # (B, 2H)
        score   = self.head(context).squeeze(-1)              # (B,)
        score   = torch.clamp(score, 0.0, 100.0)

        if squeeze:
            score = score.squeeze(0)
        return score
