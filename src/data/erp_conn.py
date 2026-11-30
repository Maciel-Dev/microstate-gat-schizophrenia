"""Conectividade por trial no paradigma botão-tom (archive; Ford, Roach & Mathalon).

Parte dos trials contínuos de `erp.subject_epochs` (23 canais, 128 Hz, −1 a +1 s) e guarda,
para cada trial, o que é preciso para montar a conectividade de qualquer *saco* de trials
sem voltar ao sinal:

    U   fasor da diferença de fase   média em (f, t) de z_i z_j* / (|z_i||z_j|)   → PLV
    S   espectro cruzado             média em (f, t) de z_i z_j*                  → wPLI, coerência
    P   potência                     média em (f, t) de |z_i|²
    A   amplitude do potencial evocado em janelas (µV, linha de base −100..0 ms)

z é a transformada de Morlet (σ_t ≈ 80 ms em todas as frequências, como em `erp.tf_measures`).
Todas as quantidades são médias sobre trials de coisas guardadas por trial, então o saco é
uma média (`bag_edges`). A PLV mede a constância, entre trials, da diferença de fase entre
dois eletrodos; ela sobe com condução de volume e com um potencial evocado comum aos dois.
O wPLI só usa a parte imaginária do espectro cruzado e não tem esse problema — por isso
as duas vão juntas. O viés das duas depende do número de trials: todo saco tem o mesmo K.

Janelas (ms, em relação ao tom / ao aperto do botão):

    base  −600..−300    referência
    pre   −250..−50     preparo motor (condições 1 e 3; na 2 não há ação)
    pos     50..250     N1/P2 do tom (condições 1 e 2; na 3 não há tom)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .erp import EPOCH_MS, EPOCH_SFREQ, epoch_times_ms

BANDS = {"theta": (4.0, 5.0, 6.0, 7.0),
         "alpha": (8.0, 9.0, 10.0, 11.0, 12.0),
         "beta": (14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0)}
WINDOWS_MS = {"base": (-600.0, -300.0), "pre": (-250.0, -50.0), "pos": (50.0, 250.0)}
ERP_WINDOWS_MS = ((0, 50), (50, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 400))
ERP_BASE_MS = (-100.0, 0.0)
PAD = 128                                    # 1 s de zeros de cada lado (a FFT é circular)


def pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, 1)


def morlet(x: np.ndarray, freqs, sfreq: float = EPOCH_SFREQ) -> np.ndarray:
    """(..., T) real → (..., F, T) complexo. Gaussiana no domínio da frequência com
    σ_f = 2 Hz (n_cycles = f/2 → σ_t = 1/(4π) s ≈ 80 ms), só frequências positivas."""
    x = x - x.mean(-1, keepdims=True)
    T = x.shape[-1]
    n = T + 2 * PAD
    xf = np.fft.fft(np.pad(x, [(0, 0)] * (x.ndim - 1) + [(PAD, PAD)]), axis=-1)
    w = np.fft.fftfreq(n, 1.0 / sfreq)
    out = np.empty(x.shape[:-1] + (len(freqs), T), np.complex64)
    for k, f in enumerate(freqs):
        sf = f / max(f / 2.0, 2.0)
        g = np.where(w > 0, 2.0 * np.exp(-0.5 * ((w - f) / sf) ** 2), 0.0)
        out[..., k, :] = np.fft.ifft(xf * g, axis=-1)[..., PAD:PAD + T]
    return out


def trial_stats(X: np.ndarray, block: int = 48) -> dict[str, np.ndarray]:
    """Trials (n, C, T) → U, S (n, B, W, E) complex64; P (n, B, W, C) e A (n, C, J) float32."""
    X = np.asarray(X, np.float32)
    n, C, T = X.shape
    t = epoch_times_ms()[:T]
    iu, ju = pairs(C)
    wins = [np.flatnonzero((t >= a) & (t < b)) for a, b in WINDOWS_MS.values()]
    U = np.empty((n, len(BANDS), len(wins), len(iu)), np.complex64)
    S = np.empty_like(U)
    P = np.empty((n, len(BANDS), len(wins), C), np.float32)
    for a in range(0, n, block):
        x = X[a:a + block]
        for b, freqs in enumerate(BANDS.values()):
            z = morlet(x, freqs)                               # (m, C, F, T)
            for w, idx in enumerate(wins):
                zw = z[..., idx]
                uw = zw / np.maximum(np.abs(zw), 1e-9)
                norm = 1.0 / (zw.shape[-1] * zw.shape[-2])
                U[a:a + block, b, w] = np.einsum("nift,njft->nij", uw, uw.conj())[:, iu, ju] * norm
                S[a:a + block, b, w] = np.einsum("nift,njft->nij", zw, zw.conj())[:, iu, ju] * norm
                P[a:a + block, b, w] = (np.abs(zw) ** 2).mean((-1, -2))
    base = (t >= ERP_BASE_MS[0]) & (t < ERP_BASE_MS[1])
    xb = X - X[..., base].mean(-1, keepdims=True)
    A = np.stack([xb[..., (t >= a) & (t < b)].mean(-1) for a, b in ERP_WINDOWS_MS], -1)
    return {"U": U, "S": S, "P": P, "A": A.astype(np.float32)}


def bag_edges(U: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Saco de trials (k, B, W, E) → PLV e wPLI (B, W, E)."""
    plv = np.abs(U.mean(0))
    im = S.imag
    wpli = np.abs(im.mean(0)) / np.maximum(np.abs(im).mean(0), 1e-12)
    return plv.astype(np.float32), wpli.astype(np.float32)


def build_cache(epochs_dir: Path, out_dir: Path, log=print) -> None:
    """data_processed/erp_archive_epochs/<id>.npz → data_processed/erp_archive_conn/<id>.npz."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(epochs_dir).glob("*.npz"), key=lambda p: int(p.stem)):
        dst = out_dir / f.name
        if dst.exists():
            continue
        z = np.load(f)
        st = trial_stats(z["X"])
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez(tmp, cond=z["cond"].astype(np.int8), channels=z["channels"], **st)
        tmp.replace(dst)
        log(f"  conectividade por trial: sujeito {f.stem} ({len(z['cond'])} trials)")
