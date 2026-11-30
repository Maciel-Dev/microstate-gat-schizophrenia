"""Functional connectivity matrices: PCC and PLV (anteprojeto §3.2.2.2).

Each function operates on one epoch — signal of shape (n_channels, n_samples) —
and returns an (n_channels, n_channels) symmetric matrix in [0, 1] or [-1, 1].
"""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert


def pcc_matrix(epoch: np.ndarray) -> np.ndarray:
    """Pearson Correlation Coefficient (anteprojeto eq. 1).

    Returns a (C, C) matrix in [-1, 1]. The diagonal is zeroed; sign is preserved.
    Fisher-r-to-z is left to the caller (some downstream code prefers raw values).
    """
    c = np.corrcoef(epoch)
    np.fill_diagonal(c, 0.0)
    return c.astype(np.float32)


def plv_matrix(epoch: np.ndarray) -> np.ndarray:
    """Phase Locking Value (anteprojeto eq. 2).

    PLV(i, j) = | (1/T) Σ_t exp(i (φ_i(t) - φ_j(t))) |
    where φ is the instantaneous phase from the analytic signal (Hilbert).
    Returns (C, C) in [0, 1]. Diagonal is zeroed.
    """
    analytic = hilbert(epoch, axis=-1)            # (C, T) complex
    phase = np.angle(analytic)                    # (C, T)
    # complex exponentials: e^{i φ}
    cexp = np.exp(1j * phase)
    # PLV(i, j) = | mean_t cexp_i * conj(cexp_j) |
    plv = np.abs(cexp @ cexp.conj().T) / epoch.shape[-1]
    plv = np.asarray(plv, dtype=np.float32)
    np.fill_diagonal(plv, 0.0)
    return plv


def pcc_batch(epochs: np.ndarray) -> np.ndarray:
    """PCC de várias janelas de uma vez: (n, C, T) → (n, C, C), diagonal zerada.

    Canal plano (desvio zero) dá correlação 0 com todos, em vez de NaN.
    """
    x = epochs.astype(np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    z = np.divide(x, sd, out=np.zeros_like(x), where=sd > 1e-12)
    r = np.einsum("nit,njt->nij", z, z) / x.shape[-1]
    idx = np.arange(r.shape[-1])
    r[:, idx, idx] = 0.0
    return r.astype(np.float32)


def phase_sync_batch(analytic: np.ndarray, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """PLV e wPLI de várias janelas de sinal analítico já filtrado numa banda.

    analytic: (n, C, T) complexo. Devolve (plv, wpli), cada um (n, C, C) em [0, 1].

    PLV  = | média_t e^{i(φi − φj)} |
    wPLI = | média_t Im(S_ij) | / média_t |Im(S_ij)|,  S_ij(t) = z_i(t)·conj(z_j(t))

    O PLV mede sincronia de fase mas é inflado por condução de volume (dois
    eletrodos vizinhos vendo a mesma fonte têm fase idêntica). O wPLI só conta a
    parte imaginária do espectro cruzado — defasagem diferente de zero —, então
    a mistura instantânea de fontes não gera conectividade espúria.
    """
    n, C, T = analytic.shape
    plv = np.empty((n, C, C), np.float32)
    wpli = np.empty((n, C, C), np.float32)
    for a in range(0, n, chunk):
        z = analytic[a:a + chunk]
        mag = np.abs(z)
        u = np.divide(z, mag, out=np.zeros_like(z), where=mag > 0)
        plv[a:a + chunk] = np.abs(np.einsum("nit,njt->nij", u, u.conj())) / T
        im = (z[:, :, None, :] * z[:, None, :, :].conj()).imag   # (m, C, C, T)
        num = np.abs(im.mean(axis=-1))
        den = np.abs(im).mean(axis=-1)
        wpli[a:a + chunk] = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-30)
    idx = np.arange(C)
    plv[:, idx, idx] = 0.0
    wpli[:, idx, idx] = 0.0
    return plv, wpli


def adjacency_to_edge_index(adj: np.ndarray, threshold: float = 0.2,
                            keep_weights: bool = True,
                            symmetric: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Threshold an FC matrix and return PyG-friendly edge_index/edge_attr.

    Parameters
    ----------
    adj          : (C, C) connectivity matrix (PCC or PLV).
    threshold    : drop |w| < threshold (matches Sunil et al. 2024 sweep).
    keep_weights : return edge_attr alongside edge_index.
    symmetric    : ensure both (i,j) and (j,i) are present (PyG convention).
    """
    a = adj.copy()
    np.fill_diagonal(a, 0.0)
    mask = np.abs(a) >= threshold
    if symmetric:
        mask = mask | mask.T
    src, dst = np.where(mask)
    edge_index = np.stack([src, dst], axis=0).astype(np.int64)
    edge_attr = a[src, dst].astype(np.float32) if keep_weights else None
    return edge_index, edge_attr
