"""Per-channel node features (anteprojeto §3.2.2.1, extended).

Each epoch (C, T) → per-channel feature vector. Default is the 5 canonical EEG
bands; `node_features` adds Hjorth parameters, spectral entropy, and classical
band-power ratios (θ/α, θ/β, α/β) for a richer representation that doesn't
require the GAT to re-derive these from band powers alone.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def band_power(epoch: np.ndarray, sfreq: float, relative: bool = True) -> np.ndarray:
    """epoch (C, T) → features (C, len(BANDS)).

    Relative power normalizes each channel's band powers to sum to 1, which
    removes amplitude-scale differences between datasets.
    """
    nperseg = min(epoch.shape[-1], int(sfreq * 2))
    freqs, psd = welch(epoch, fs=sfreq, nperseg=nperseg, axis=-1)
    powers = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        powers.append(psd[..., mask].sum(axis=-1))
    p = np.stack(powers, axis=-1).astype(np.float32)         # (C, n_bands)
    if relative:
        denom = p.sum(axis=-1, keepdims=True)
        p = np.divide(p, denom, out=np.zeros_like(p), where=denom > 0)
    else:
        p = np.log1p(p)
    return p


def hjorth_parameters(epoch: np.ndarray) -> np.ndarray:
    """epoch (C, T) → (C, 2) — Hjorth mobility and complexity per channel.

    Activity is just the variance (already captured by log band power), so we
    skip it. Mobility = √(var(x') / var(x)); Complexity = mobility(x') / mobility(x).
    """
    x = epoch
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var_x  = x.var(axis=-1)
    var_dx = dx.var(axis=-1)
    var_ddx = ddx.var(axis=-1)
    eps = 1e-12
    mobility = np.sqrt(var_dx / (var_x + eps))
    mobility_dx = np.sqrt(var_ddx / (var_dx + eps))
    complexity = mobility_dx / (mobility + eps)
    return np.stack([mobility, complexity], axis=-1).astype(np.float32)


def spectral_entropy(epoch: np.ndarray, sfreq: float) -> np.ndarray:
    """epoch (C, T) → (C,) — Shannon entropy of the normalized PSD per channel.

    Higher entropy = flatter spectrum (more "random"). Lower = peaked (oscillatory).
    """
    nperseg = min(epoch.shape[-1], int(sfreq * 2))
    _, psd = welch(epoch, fs=sfreq, nperseg=nperseg, axis=-1)
    psd_sum = psd.sum(axis=-1, keepdims=True)
    p = np.divide(psd, psd_sum, out=np.zeros_like(psd), where=psd_sum > 0)
    eps = 1e-12
    H = -(p * np.log(p + eps)).sum(axis=-1)
    return H.astype(np.float32)


def node_features(epoch: np.ndarray, sfreq: float, *, extra: bool = True) -> np.ndarray:
    """Combined per-channel features. Returns (C, n_features).

    If extra=False, returns just the 5 relative band powers (legacy).
    If extra=True, appends Hjorth (2) + spectral entropy (1) + ratios (3) = (C, 11).

    Ratios use absolute (non-normalized) band powers so they don't degenerate.
    """
    bp_abs = _band_power_absolute(epoch, sfreq)              # (C, 5)
    bp_rel = bp_abs / np.maximum(bp_abs.sum(axis=-1, keepdims=True), 1e-12)
    feats = [bp_rel.astype(np.float32)]
    if not extra:
        return feats[0]

    feats.append(hjorth_parameters(epoch))                   # (C, 2)
    feats.append(spectral_entropy(epoch, sfreq)[:, None])    # (C, 1)

    eps = 1e-12
    theta, alpha, beta = bp_abs[:, 1], bp_abs[:, 2], bp_abs[:, 3]
    ratios = np.stack([
        theta / (alpha + eps),
        theta / (beta + eps),
        alpha / (beta + eps),
    ], axis=-1).astype(np.float32)
    feats.append(np.log1p(ratios))                           # log to compress tail
    return np.concatenate(feats, axis=-1)                    # (C, 11)


def node_features_batch(epochs: np.ndarray, sfreq: float) -> np.ndarray:
    """`node_features(extra=True)` de várias janelas: (n, C, T) → (n, C, 11)."""
    n, C, T = epochs.shape
    flat = node_features(epochs.reshape(n * C, T), sfreq, extra=True)
    return flat.reshape(n, C, -1)


def _band_power_absolute(epoch: np.ndarray, sfreq: float) -> np.ndarray:
    """Raw band powers (not normalized) — internal helper for ratio features."""
    nperseg = min(epoch.shape[-1], int(sfreq * 2))
    freqs, psd = welch(epoch, fs=sfreq, nperseg=nperseg, axis=-1)
    out = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        out.append(psd[..., mask].sum(axis=-1))
    return np.stack(out, axis=-1).astype(np.float32)
