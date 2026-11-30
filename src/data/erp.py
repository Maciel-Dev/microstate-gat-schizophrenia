"""Potenciais evocados do archive, por sujeito e condição.

O archive (Roach & Mathalon; Ford et al.) não é repouso: cada trial de 3 s (−1,5 a
+1,5 s) é preso a um evento, em três condições —

    1  aperta o botão e ouve o tom        3  aperta o botão, sem tom
    2  ouve o tom passivamente

A resposta auditiva ao tom autogerado é 1 − 3 (tira o potencial motor). Em
controles, o N100 a esse tom é suprimido em relação ao tom passivo (descarga
corolária); na esquizofrenia, menos. O pipeline de grafos corta cada trial numa
janela de 2 s, calcula espectro e conectividade e mistura as três condições — o
efeito, que é preso ao tempo e é uma diferença *entre* condições, some.

Aqui: média dos trials por condição; passa-baixa 30 Hz e linha de base −100..0 ms na
média (operações lineares, então é o mesmo que fazê-las trial a trial); reamostra para
256 Hz. Os CSVs já vêm sem os trials rejeitados do mergedTrialData.csv (sujeito 1:
298 trials lá, 9 rejeitados, 289 no CSV). O número do trial recomeça em cada condição
e as condições vêm intercaladas — o trial começa onde `sample` volta a 1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .montage import COMMON_16, canonical

SFREQ = 1024.0
N_SAMPLES = 3072                       # por trial
T0_MS = -1500.0
OUT_SFREQ = 256.0
CONDITIONS = (1, 2, 3)
# Os 16 comuns (o archive usa nomes 10-10: T7/T8/P7/P8) + a região fronto-central, onde
# N100/P200 auditivos são máximos (inclui os 9 canais do ERPdata.csv publicado).
EXTRA = ("Fz", "FCz", "CPz", "FC3", "FC4", "CP3", "CP4")
WINDOWS_MS = {"N100": (80.0, 120.0), "P200": (160.0, 240.0)}


def times_ms(sfreq: float = OUT_SFREQ) -> np.ndarray:
    n = int(round(N_SAMPLES * sfreq / SFREQ))
    return T0_MS + np.arange(n) * 1000.0 / sfreq


def subject_erp(path: Path) -> dict:
    """CSV de um sujeito → {"erp": (3 condições, C, T) µV a 256 Hz, "n_trials": (3,), "channels"}."""
    import pandas as pd
    from scipy.signal import resample_poly
    import mne

    from .loaders import _archive_column_labels

    path = Path(path)
    names = _archive_column_labels(path)
    by_canon = {canonical(n): n for n in names}
    wanted = [c for c in (*COMMON_16, *EXTRA) if c in by_canon]
    cols = [by_canon[c] for c in wanted]
    df = pd.read_csv(path, header=None, names=names, usecols=["subject", "condition", "sample", *cols],
                     dtype=np.float32)
    subj = int(df.subject.iloc[0])
    cond = df.condition.to_numpy().astype(int)
    sample = df["sample"].to_numpy()
    sig = df[cols].to_numpy()                                   # (n_linhas, C)
    starts = np.flatnonzero(sample == 1.0)
    erp = np.zeros((len(CONDITIONS), len(cols), N_SAMPLES), np.float64)
    n = np.zeros(len(CONDITIONS), int)
    for a in starts:
        b = a + N_SAMPLES
        if b > len(sample) or sample[b - 1] != N_SAMPLES or cond[b - 1] != cond[a]:
            continue
        k = CONDITIONS.index(int(cond[a]))
        erp[k] += sig[a:b].T
        n[k] += 1
    erp /= np.maximum(n, 1)[:, None, None]
    erp = mne.filter.filter_data(erp, SFREQ, l_freq=None, h_freq=30.0, verbose="ERROR")
    t = T0_MS + np.arange(N_SAMPLES) * 1000.0 / SFREQ
    base = (t >= -100) & (t < 0)
    erp -= erp[:, :, base].mean(-1, keepdims=True)
    erp = resample_poly(erp, int(OUT_SFREQ), int(SFREQ), axis=-1)
    return {"subject": subj, "erp": erp.astype(np.float32), "n_trials": n, "channels": tuple(wanted)}


# Janelas (ms) das medidas por trial, para os grafos de potencial evocado. Amplitude média
# na janela, depois de passa-baixa e linha de base: é linear no sinal, então a média das
# medidas de K trials é a medida da média dos K trials (o ERP de um "saco" de trials).
TRIAL_WINDOWS_MS = ((0, 50), (50, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 400))


def subject_trial_measures(path: Path) -> dict:
    """CSV de um sujeito → {"cond": (n,), "M": (n, C, W) µV, "channels"} por trial."""
    import pandas as pd
    import mne

    from .loaders import _archive_column_labels

    path = Path(path)
    names = _archive_column_labels(path)
    by_canon = {canonical(n): n for n in names}
    wanted = [c for c in (*COMMON_16, *EXTRA) if c in by_canon]
    cols = [by_canon[c] for c in wanted]
    df = pd.read_csv(path, header=None, names=names, usecols=["subject", "condition", "sample", *cols],
                     dtype=np.float32)
    sample = df["sample"].to_numpy()
    cond = df.condition.to_numpy().astype(int)
    sig = df[cols].to_numpy()
    starts = [a for a in np.flatnonzero(sample == 1.0)
              if a + N_SAMPLES <= len(sample) and sample[a + N_SAMPLES - 1] == N_SAMPLES
              and cond[a + N_SAMPLES - 1] == cond[a]]
    t = T0_MS + np.arange(N_SAMPLES) * 1000.0 / SFREQ
    base = (t >= -100) & (t < 0)
    M = np.empty((len(starts), len(cols), len(TRIAL_WINDOWS_MS)), np.float32)
    for i0 in range(0, len(starts), 64):                       # em blocos, por memória
        blk = np.stack([sig[a:a + N_SAMPLES].T for a in starts[i0:i0 + 64]]).astype(np.float64)
        blk = mne.filter.filter_data(blk, SFREQ, l_freq=None, h_freq=30.0, verbose="ERROR")
        blk -= blk[:, :, base].mean(-1, keepdims=True)
        for w, (a, b) in enumerate(TRIAL_WINDOWS_MS):
            M[i0:i0 + 64, :, w] = blk[:, :, (t >= a) & (t < b)].mean(-1)
    return {"subject": int(df.subject.iloc[0]), "cond": cond[starts], "M": M, "channels": tuple(wanted)}


EPOCH_SFREQ = 128.0
EPOCH_MS = (-1000.0, 1000.0)           # longe das bordas do trial (±1,5 s) para as wavelets


def subject_epochs(path: Path) -> dict:
    """CSV de um sujeito → {"cond": (n,), "X": (n, C, T) µV float16 a 128 Hz, de −1 a +1 s,
    "channels"}. Sinal contínuo de cada trial (sem média), para medidas de tempo-frequência
    — sincronia de fase entre trials, potência induzida — sem reler o CSV de 1024 Hz."""
    import pandas as pd
    from scipy.signal import resample_poly

    from .loaders import _archive_column_labels

    path = Path(path)
    names = _archive_column_labels(path)
    by_canon = {canonical(n): n for n in names}
    wanted = [c for c in (*COMMON_16, *EXTRA) if c in by_canon]
    cols = [by_canon[c] for c in wanted]
    df = pd.read_csv(path, header=None, names=names, usecols=["subject", "condition", "sample", *cols],
                     dtype=np.float32)
    sample = df["sample"].to_numpy()
    cond = df.condition.to_numpy().astype(int)
    sig = df[cols].to_numpy()
    starts = [a for a in np.flatnonzero(sample == 1.0)
              if a + N_SAMPLES <= len(sample) and sample[a + N_SAMPLES - 1] == N_SAMPLES
              and cond[a + N_SAMPLES - 1] == cond[a]]
    t = T0_MS + np.arange(N_SAMPLES) * 1000.0 / SFREQ
    keep = (t >= EPOCH_MS[0]) & (t < EPOCH_MS[1])
    out = []
    for i0 in range(0, len(starts), 64):                       # em blocos, por memória
        blk = np.stack([sig[a:a + N_SAMPLES].T for a in starts[i0:i0 + 64]]).astype(np.float64)
        blk -= blk.mean(-1, keepdims=True)
        blk = resample_poly(blk, int(EPOCH_SFREQ), int(SFREQ), axis=-1)   # filtro anti-alias embutido
        out.append(blk[..., keep[:: int(SFREQ / EPOCH_SFREQ)]].astype(np.float16))
    return {"subject": int(df.subject.iloc[0]), "cond": cond[starts], "X": np.concatenate(out),
            "channels": tuple(wanted)}


def epoch_times_ms() -> np.ndarray:
    n = int(round((EPOCH_MS[1] - EPOCH_MS[0]) * EPOCH_SFREQ / 1000.0))
    return EPOCH_MS[0] + np.arange(n) * 1000.0 / EPOCH_SFREQ


# Medidas de tempo-frequência (wavelets de Morlet nos trials contínuos). A sincronia de fase
# entre trials (ITC) em teta no N100 é das alterações auditivas mais replicadas na
# esquizofrenia, e a supressão do N100 ao tom autogerado aparece também nela (Ford et al.).
TF_FREQS = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0])
TF_BANDS = {"theta": (4.0, 8.0), "alpha": (10.0, 12.0), "beta": (15.0, 30.0)}
TF_POST_MS = {"itc": (50.0, 250.0), "ersp": (0.0, 400.0)}
TF_PRE_MS = (-150.0, 0.0)              # ITC antes do tom: preparo no tom do botão (1 e 3)
TF_BASE_MS = (-500.0, -200.0)          # linha de base da potência (dB)


def tf_measures(X: np.ndarray, cond: np.ndarray) -> dict[str, np.ndarray]:
    """Trials contínuos (n, C, T) → medidas por canal, para cada condição c ∈ {1, 2, 3}:
    itc_pre_c, itc_post_c (teta), ersp_<banda>_c (dB vs. linha de base); e as diferenças
    tom passivo − tom do botão (2 − 1) das duas ITC, no espírito da supressão do N100."""
    from mne.time_frequency import tfr_array_morlet

    t = epoch_times_ms()
    fb = {b: (TF_FREQS >= lo) & (TF_FREQS <= hi) for b, (lo, hi) in TF_BANDS.items()}
    win = lambda a, b: (t >= a) & (t < b)
    out = {}
    for c in CONDITIONS:
        x = X[cond == c].astype(np.float64)
        z = tfr_array_morlet(x, EPOCH_SFREQ, TF_FREQS, n_cycles=np.maximum(TF_FREQS / 2.0, 2.0),
                             output="complex", verbose="ERROR")          # (n, C, F, T)
        itc = np.abs((z / np.maximum(np.abs(z), 1e-12)).mean(0))       # (C, F, T)
        pw = (np.abs(z) ** 2).mean(0)
        del z
        pw = 10 * np.log10(pw / pw[..., win(*TF_BASE_MS)].mean(-1, keepdims=True))
        th = fb["theta"]
        out[f"itc_pre_{c}"] = itc[:, th][..., win(*TF_PRE_MS)].mean((-1, -2))
        out[f"itc_post_{c}"] = itc[:, th][..., win(*TF_POST_MS["itc"])].mean((-1, -2))
        for b, m in fb.items():
            out[f"ersp_{b}_{c}"] = pw[:, m][..., win(*TF_POST_MS["ersp"])].mean((-1, -2))
    for k in ("itc_pre", "itc_post"):
        out[f"{k}_supr"] = out[f"{k}_2"] - out[f"{k}_1"]
    return out


def erp_measures(erp: np.ndarray, channels, sfreq: float = OUT_SFREQ) -> dict[str, np.ndarray]:
    """(3, C, T) → medidas por canal: N100/P200 do tom passivo (2), do tom autogerado
    (1 − 3) e a supressão (passivo − autogerado)."""
    t = times_ms(sfreq)[: erp.shape[-1]]
    out = {}
    for comp, (a, b) in WINDOWS_MS.items():
        m = (t >= a) & (t <= b)
        amp = erp[:, :, m].mean(-1)                             # (3, C)
        pas, auto = amp[1], amp[0] - amp[2]
        out[f"{comp}_pas"], out[f"{comp}_auto"], out[f"{comp}_supr"] = pas, auto, pas - auto
    return out
