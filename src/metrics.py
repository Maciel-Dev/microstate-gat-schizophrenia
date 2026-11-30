"""Evaluation metrics — anteprojeto §3.2.4.

All functions take numpy arrays:
    y_true : (N,)   ground truth in {0, 1}
    y_pred : (N,)   predicted class in {0, 1}
    y_prob : (N,)   probability of the positive class (schizophrenia=1)

Schizophrenia is the positive class (1), healthy the negative (0).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, asdict
import numpy as np
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, confusion_matrix)


@dataclass
class FoldResult:
    accuracy: float
    sensitivity: float     # recall of positive class
    specificity: float     # recall of negative class
    precision: float
    f1: float
    auc_roc: float

    def as_dict(self):
        return asdict(self)


def compute(y_true: np.ndarray, y_pred: np.ndarray,
            y_prob: np.ndarray | None = None) -> FoldResult:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0

    return FoldResult(
        accuracy   = float(accuracy_score(y_true, y_pred)),
        sensitivity= float(sens),
        specificity= float(spec),
        precision  = float(precision_score(y_true, y_pred, zero_division=0)),
        f1         = float(f1_score(y_true, y_pred, zero_division=0)),
        auc_roc    = float(roc_auc_score(y_true, y_prob)) if y_prob is not None and len(set(y_true)) > 1 else float("nan"),
    )


def summarize(folds: list[FoldResult]) -> dict[str, tuple[float, float]]:
    """Return {metric: (mean, std)} across folds."""
    keys = list(folds[0].as_dict().keys())
    out: dict[str, tuple[float, float]] = {}
    for k in keys:
        vals = np.array([getattr(f, k) for f in folds], dtype=float)
        vals = vals[~np.isnan(vals)]
        out[k] = (float(vals.mean()) if vals.size else float("nan"),
                  float(vals.std())  if vals.size else float("nan"))
    return out


def format_summary(summary: dict[str, tuple[float, float]]) -> str:
    lines = []
    for k, (mean, std) in summary.items():
        lines.append(f"  {k:12s} {mean:.4f} ± {std:.4f}")
    return "\n".join(lines)


def aggregate_by_recording(y_true, y_prob, sids, threshold: float = 0.5):
    """Mean the per-epoch positive probability within each recording.

    One subject's ~150 epochs vote together — clinically meaningful unit.
    Returns (y_true_rec, y_pred_rec, y_prob_rec, sids_rec).
    """
    bucket: dict[str, list[float]] = defaultdict(list)
    label_of: dict[str, int] = {}
    for yt, yp, s in zip(y_true, y_prob, sids):
        bucket[s].append(float(yp))
        prev = label_of.setdefault(s, int(yt))
        if prev != int(yt):
            raise ValueError(f"recording {s} has mixed labels at eval time")
    sids_rec = list(bucket.keys())
    y_prob_rec = np.array([np.mean(bucket[s]) for s in sids_rec], dtype=float)
    y_true_rec = np.array([label_of[s] for s in sids_rec], dtype=int)
    y_pred_rec = (y_prob_rec >= threshold).astype(int)
    return y_true_rec, y_pred_rec, y_prob_rec, sids_rec
