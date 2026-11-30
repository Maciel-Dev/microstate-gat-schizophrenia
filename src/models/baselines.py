"""Non-GNN baselines (anteprojeto §3.2.3 itens 3 e 4): SVM e 1D-CNN.

These operate on the same epochs as the GNN models, but with different
representations:
    SVM    → flattened (channels × bands) feature vector (band-power)
    CNN1D  → raw segmented signal (channels × time)
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


# -------------------------- SVM (sklearn) ----------------------------------- #

class SVMBaseline:
    """Wraps sklearn.svm.SVC with a tiny standardize-then-classify pipeline.

    Expects per-epoch band-power features (flattened) — same input the GNN gets,
    minus the graph structure.
    """
    def __init__(self, C: float = 1.0, kernel: str = "rbf"):
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        self.model = Pipeline([
            ("scale", StandardScaler()),
            ("svc", SVC(C=C, kernel=kernel, probability=True)),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y); return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


# -------------------------- 1D-CNN ------------------------------------------ #

class CNN1DClassifier(nn.Module):
    """Conv1D over (C, T) epochs — small EEGNet-style backbone."""
    def __init__(self, n_channels: int, n_samples: int, n_classes: int = 2,
                 dropout: float = 0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=15, padding=7),
            nn.BatchNorm1d(32), nn.ELU(),
            nn.AvgPool1d(4), nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64), nn.ELU(),
            nn.AvgPool1d(4), nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, n_channels, n_samples)
            feat_dim = self.block2(self.block1(dummy)).flatten(1).shape[-1]
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 64), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        h = self.block2(self.block1(x))
        return self.head(h.flatten(1))
