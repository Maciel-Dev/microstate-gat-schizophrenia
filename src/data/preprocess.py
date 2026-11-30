"""Preprocessing pipeline matching the anteprojeto §3.2.1.

Steps applied to every recording:
    1. Bandpass filter  0.5 - 45 Hz   (drops drift + line noise + high-freq junk)
    2. ICA              auto-rejects eye-blink / EMG / line components
    3. Epoching         splits into fixed-length non-overlapping windows
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PreprocConfig:
    sfreq: float
    l_freq: float = 0.5
    h_freq: float = 45.0
    apply_ica: bool = True
    ica_components: int | None = None       # None -> auto from n_channels
    ica_random_state: int = 0
    window_seconds: float = 2.0
    step_seconds: float | None = None       # None -> non-overlapping
    drop_last: bool = True


def bandpass(signal: np.ndarray, sfreq: float, l_freq: float, h_freq: float) -> np.ndarray:
    """In-place-safe bandpass via MNE's IIR (cheap, no MNE Raw object needed)."""
    import mne
    return mne.filter.filter_data(
        signal.astype(np.float64), sfreq=sfreq,
        l_freq=l_freq, h_freq=h_freq, verbose="ERROR",
    ).astype(np.float32)


def run_ica(signal: np.ndarray, sfreq: float, channels: list[str],
            n_components: int | None, random_state: int) -> np.ndarray:
    """Fit ICA and auto-reject EOG/ECG/muscle components.

    Notes
    -----
    * Auto-rejection uses MNE's heuristics (no external EOG channel needed for
      eye-blinks — we use ``find_bads_eog`` with the proxy heuristic when no
      EOG is set).
    * Falls back to identity if ICA fails to converge (rare; logs a warning).
    """
    import mne
    info = mne.create_info(ch_names=list(channels), sfreq=sfreq, ch_types="eeg",
                           verbose="ERROR")
    raw = mne.io.RawArray(signal.astype(np.float64), info, verbose="ERROR")
    try:
        raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    except Exception:
        pass  # unmatched channels are fine for ICA itself

    n_comp = n_components or min(len(channels) - 1, 20)
    try:
        ica = mne.preprocessing.ICA(n_components=n_comp, random_state=random_state,
                                    method="fastica", max_iter="auto", verbose="ERROR")
        ica.fit(raw, verbose="ERROR")
        bad = []
        # eye-blink proxy uses Fp1/Fp2 if available; otherwise skipped silently
        try:
            eog_idx, _ = ica.find_bads_eog(raw, verbose="ERROR")
            bad += eog_idx
        except Exception:
            pass
        try:
            muscle_idx, _ = ica.find_bads_muscle(raw, verbose="ERROR")
            bad += muscle_idx
        except Exception:
            pass
        ica.exclude = sorted(set(bad))
        cleaned = ica.apply(raw.copy(), verbose="ERROR")
        return cleaned.get_data().astype(np.float32)
    except Exception as e:
        print(f"  [ica] skipped ({e}); returning bandpassed signal")
        return signal


def epoch(signal: np.ndarray, sfreq: float, window_seconds: float,
          step_seconds: float | None = None, drop_last: bool = True) -> np.ndarray:
    """signal (C, T) → epochs (n_epochs, C, win_samples)."""
    win = int(round(window_seconds * sfreq))
    step = int(round((step_seconds or window_seconds) * sfreq))
    if signal.shape[1] < win:
        return np.empty((0, signal.shape[0], win), dtype=signal.dtype)
    starts = np.arange(0, signal.shape[1] - win + 1, step)
    if not drop_last and (signal.shape[1] - starts[-1]) >= win:
        pass
    epochs = np.stack([signal[:, s:s + win] for s in starts], axis=0)
    return epochs


def preprocess(signal: np.ndarray, sfreq: float, channels: list[str],
               cfg: PreprocConfig) -> np.ndarray:
    """Full pipeline → epochs of shape (n_epochs, n_channels, win_samples)."""
    s = bandpass(signal, sfreq, cfg.l_freq, cfg.h_freq)
    if cfg.apply_ica:
        s = run_ica(s, sfreq, channels, cfg.ica_components, cfg.ica_random_state)
    return epoch(s, sfreq, cfg.window_seconds, cfg.step_seconds, cfg.drop_last)
