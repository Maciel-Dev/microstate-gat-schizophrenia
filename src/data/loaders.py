"""Raw file readers — return (signal, sfreq, channels) for any supported format.

signal: numpy array shape (n_channels, n_samples), float32.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np

from .formats import TEENAGERS, ARCHIVE, ARCHIVE_META_COLS


def load_eea(path: Path) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """Borisov .eea: ASCII, one sample per line, channel-major."""
    values = np.loadtxt(path, dtype=np.float32)
    n_channels = len(TEENAGERS.channels)
    if values.size % n_channels:
        raise ValueError(f"{path.name}: length {values.size} not divisible by {n_channels}")
    n_samples = values.size // n_channels
    signal = values.reshape(n_channels, n_samples)
    return signal, TEENAGERS.sfreq, TEENAGERS.channels


def load_edf(path: Path) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """ASZED EDFs. Returns the full recording without preprocessing."""
    import mne  # lazy import — heavy
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    return raw.get_data().astype(np.float32), float(raw.info["sfreq"]), tuple(raw.ch_names)


# Canais do archive que não são EEG de escalpo: EOG vertical/horizontal, nariz.
ARCHIVE_NON_EEG = ("VEOa", "VEOb", "HEOL", "HEOR", "Nose")


def _archive_column_labels(path: Path) -> list[str]:
    """Os CSVs por sujeito NÃO têm cabeçalho: os nomes ficam em columnLabels.csv.

    Ler o CSV com o cabeçalho padrão do pandas fazia a primeira linha de dados
    virar nome de coluna — e subject/trial/condition/sample entravam no grafo como
    se fossem quatro eletrodos (o "sample" é uma rampa 1..3072 que se repete).
    """
    labels = path.parent / "columnLabels.csv"
    if not labels.exists():
        raise FileNotFoundError(f"{labels} não encontrado (nomes das colunas do archive)")
    return [c.strip() for c in labels.read_text().splitlines()[0].split(",")]


def load_archive_trials(path: Path, channels: Iterable[str] | None = None
                        ) -> tuple[np.ndarray, float, tuple[str, ...], list[tuple[int, int]]]:
    """Roach & Mathalon CSV → (signal, sfreq, channels, trials).

    Uma linha por (subject, trial, condition, sample); cada trial tem 3072 amostras
    (3 s a 1024 Hz, de -1,5 s a +1,5 s em torno do evento). Os trials são
    concatenados, e `trials` devolve os intervalos [início, fim) de cada um, para
    a janela nunca atravessar a emenda entre dois trials.
    """
    import pandas as pd
    names = _archive_column_labels(path)
    eeg_cols = [c for c in names if c not in ARCHIVE_META_COLS and c not in ARCHIVE_NON_EEG]
    if channels is not None:
        wanted = set(channels)
        eeg_cols = [c for c in eeg_cols if c in wanted]
    usecols = ["sample"] + eeg_cols
    chunks = pd.read_csv(path, header=None, names=names, usecols=usecols,
                         chunksize=200_000, dtype=np.float32)
    parts = [chunk[usecols].to_numpy() for chunk in chunks]
    table = np.concatenate(parts, axis=0)
    sample = table[:, 0]
    signal = np.ascontiguousarray(table[:, 1:].T)  # (n_channels, n_samples)
    starts = np.flatnonzero(sample == 1.0)
    if starts.size == 0 or starts[0] != 0:
        raise ValueError(f"{path.name}: coluna 'sample' não começa em 1")
    stops = np.append(starts[1:], sample.size)
    trials = [(int(a), int(b)) for a, b in zip(starts, stops)]
    return signal, ARCHIVE.sfreq, tuple(eeg_cols), trials


def load_archive_csv(path: Path, channels: Iterable[str] | None = None) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """Roach & Mathalon CSV, trials concatenados de ponta a ponta (pipeline v1)."""
    signal, sfreq, chs, _ = load_archive_trials(path, channels)
    return signal, sfreq, chs


# ---- bases acrescentadas em 12/10/2026 (ver memória "mestrado-bases-eeg-candidatas") ----

# ASEEG (Atieh, Teerã; Zenodo 18029536): .mat v7.3 com matriz 19 × 38400 já a 128 Hz,
# filtrada 1–45 Hz. A ordem dos canais é a "análoga a Warsaw" (Olejarczyk), conferida
# em scripts/ingerir_bases.py contra a topografia (alfa occipital) — ver ASEEG_CHANNELS.
ASEEG_SFREQ = 128.0
ASEEG_CHANNELS = ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
                  "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2")


def load_aseeg_mat(path: Path) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """ASEEG .mat (HDF5): primeiro dataset 2-D, orientado para (canais, amostras)."""
    import h5py
    with h5py.File(path, "r") as f:
        names = [k for k in f.keys() if not k.startswith("#")]
        arrays = [np.asarray(f[k]) for k in names if getattr(f[k], "ndim", 0) == 2]
    if not arrays:
        raise ValueError(f"{path.name}: nenhum array 2-D no .mat")
    sig = arrays[0].astype(np.float32)
    if sig.shape[0] != len(ASEEG_CHANNELS):
        sig = sig.T
    if sig.shape[0] != len(ASEEG_CHANNELS):
        raise ValueError(f"{path.name}: forma {sig.shape}, esperava {len(ASEEG_CHANNELS)} canais")
    return sig, ASEEG_SFREQ, ASEEG_CHANNELS


def _vhdr_com_marcador(path: Path) -> Path:
    """O BIDS do Pittsburgh (ds003944/47) não traz .vmrk nem a linha MarkerFile, e o MNE
    exige a linha. Gera `<nome>.mne.vhdr` ao lado, igual ao original mais `MarkerFile=`
    apontando para um .vmrk vazio válido (sem marcadores)."""
    txt = path.read_text(encoding="utf-8", errors="replace")
    if re.search(r"^MarkerFile=", txt, flags=re.MULTILINE):
        return path
    novo = path.with_suffix(".mne.vhdr")
    vmrk = path.with_suffix(".mne.vmrk")
    if not novo.exists():
        if not vmrk.exists():
            vmrk.write_text("BrainVision Data Exchange Marker File, Version 1.0\n\n"
                            "[Common Infos]\nCodepage=UTF-8\n"
                            f"DataFile={path.with_suffix('.eeg').name}\n\n[Marker Infos]\n",
                            encoding="utf-8")
        txt2 = re.sub(r"^(DataFile=.*)$", lambda m: f"{m.group(1)}\nMarkerFile={vmrk.name}",
                      txt, count=1, flags=re.MULTILINE)
        novo.write_text(txt2, encoding="utf-8")
    return novo


def load_mne_raw(path: Path, reader: str) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """BrainVision (.vhdr), BioSemi (.bdf) e Curry (.cdt/.dat) via MNE; só canais EEG,
    em VOLTS como o EDF (harmonize converte para µV)."""
    import mne
    fn = {"brainvision": mne.io.read_raw_brainvision, "bdf": mne.io.read_raw_bdf,
          "curry": mne.io.read_raw_curry}[reader]
    if reader == "brainvision":
        path = _vhdr_com_marcador(path)
    raw = fn(path, preload=True, verbose="ERROR")
    nomes = list(raw.ch_names)
    # BIDS do Pittsburgh: cabeçalho com EEG001…EEG064; os nomes reais (FP1, T7, …, VEOG, ECG)
    # ficam em <sub>_task-X_channels.tsv, na mesma ordem.
    tsv = next(iter(sorted(path.parent.glob("*_channels.tsv"))), None)
    if tsv is not None and all(re.fullmatch(r"(EEG|EOG|ECG|MISC|EMG)\d+", n, flags=re.I) for n in nomes):
        linhas = [l.split("\t") for l in tsv.read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
        if len(linhas) == len(nomes):
            raw.rename_channels(dict(zip(nomes, [l[0] for l in linhas])))
            tipos = {l[0]: l[1].lower() for l in linhas if len(l) > 1}
            raw.set_channel_types({n: t for n, t in tipos.items() if t in ("eog", "ecg", "misc", "emg")})
    raw.pick("eeg")
    # Sem o nível DC: o Curry (Racz) vem com offsets de mV por canal, que enganariam a
    # heurística de unidade do harmonize (mediana |x| < 1e-2 ⇒ volts). O passa-banda tiraria
    # o DC depois de qualquer jeito.
    sfreq, nomes_eeg = float(raw.info["sfreq"]), tuple(raw.ch_names)
    data = raw.get_data()                      # já é float64; sem cópia extra (Pittsburgh: ~500 MB)
    del raw
    data -= data.mean(axis=1, keepdims=True)
    return data.astype(np.float32), sfreq, nomes_eeg


# Format dispatch
def load_recording(path: Path) -> tuple[np.ndarray, float, tuple[str, ...]]:
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".eea":
        return load_eea(p)
    if suf == ".edf":
        return load_edf(p)
    if suf == ".csv":
        return load_archive_csv(p)
    if suf == ".mat":
        return load_aseeg_mat(p)
    if suf == ".vhdr":
        return load_mne_raw(p, "brainvision")
    if suf == ".bdf":
        return load_mne_raw(p, "bdf")
    if suf in (".cdt", ".dat"):
        return load_mne_raw(p, "curry")
    raise ValueError(f"Unknown format: {p.suffix}")


def load_segments(path: Path, channels: Iterable[str] | None = None
                  ) -> tuple[np.ndarray, float, tuple[str, ...], list[tuple[int, int]]]:
    """Como `load_recording`, mais os trechos contínuos do sinal.

    Gravações contínuas têm um trecho só; o archive tem um por trial.
    """
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return load_archive_trials(p, channels)
    signal, sfreq, chs = load_recording(p)
    return signal, sfreq, chs, [(0, signal.shape[1])]
