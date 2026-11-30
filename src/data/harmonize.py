"""Etapa 1 do pipeline v2: sinal harmonizado por gravação.

Bruto → 16 canais comuns → µV → passa-banda → 128 Hz → referência média.

Cada base foi gravada com equipamento, taxa e referência diferentes (ASZED em
100/200/256 Hz referenciado às orelhas, olejarczyk em 250 Hz entre Fz e Cz,
archive em 1024 Hz, teenagers em 128 Hz). Hjorth e entropia espectral dependem da
taxa de amostragem, e a referência muda a correlação entre canais — sem
harmonizar, parte do que o modelo aprende é "qual equipamento gravou isto".

O resultado vai para `data_processed/signals_<tag>/`, um .npz por gravação, para
que mudar features ou arestas (etapa 2) não exija reler os 8 GB de dados brutos.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from .montage import ALIASES_1010, COMMON_16, select_channels


@dataclass(frozen=True)
class HarmonizeConfig:
    target_sfreq: float = 128.0
    l_freq: float = 0.5
    h_freq: float = 45.0
    reference: str = "average"          # "average" | "none"
    channels: tuple[str, ...] = COMMON_16
    # ICA para artefato de olho e músculo. Só em gravações com pelo menos
    # `ica_min_seconds`: 15 componentes precisam de alguns milhares de amostras, e a
    # maior parte das fases do ASZED tem 7 s — essas seguem só filtradas.
    ica: bool = False
    ica_min_seconds: float = 20.0
    # Banda de transição do passa-baixa (Hz). None = padrão do MNE, que a 45 Hz é 11,25 Hz:
    # −6 dB em ~50,6 Hz, e a rede de 50 Hz passa com ~metade da amplitude. 5 Hz fecha a
    # banda de rejeição em 50 Hz (plano de limpeza, passo 3).
    h_trans: float | None = None
    # Destendência linear de cada trecho contínuo antes do filtro (passo 4).
    detrend: bool = False

    def tag(self) -> str:
        ica = f"_ica{self.ica_min_seconds:g}" if self.ica else ""
        trans = f"t{self.h_trans:g}" if self.h_trans else ""
        dt = "_dt" if self.detrend else ""
        return (f"m{len(self.channels)}_{int(self.target_sfreq)}hz_"
                f"bp{self.l_freq:g}-{self.h_freq:g}{trans}{dt}_{self.reference}{ica}")

    def without_ica(self) -> "HarmonizeConfig":
        from dataclasses import replace
        return replace(self, ica=False)


def _wanted_raw_names(channels: tuple[str, ...]) -> set[str]:
    """Nomes a ler do arquivo, incluindo os apelidos da 10-10 (T7 para T3 etc.)."""
    names = set(channels)
    names |= {old for old, new in ALIASES_1010.items() if new in channels}
    return names


def _filter_segments(sig: np.ndarray, sfreq: float, segments: list[tuple[int, int]],
                     l_freq: float | None, h_freq: float | None,
                     h_trans: float | None = None, detrend: bool = False) -> np.ndarray:
    """Filtra cada trecho contínuo separadamente, para o filtro não atravessar emendas."""
    import mne
    from scipy.signal import detrend as _detrend
    out = np.empty_like(sig)
    for a, b in segments:
        x = _detrend(sig[:, a:b], axis=-1, type="linear") if detrend else sig[:, a:b]
        out[:, a:b] = mne.filter.filter_data(x, sfreq=sfreq, l_freq=l_freq, h_freq=h_freq,
                                             h_trans_bandwidth="auto" if h_trans is None else h_trans,
                                             verbose="ERROR")
    return out


def harmonize(signal: np.ndarray, sfreq: float, channels, segments: list[tuple[int, int]],
              cfg: HarmonizeConfig) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Devolve (sinal (C, T') em µV a `cfg.target_sfreq`, trechos reescalados)."""
    from scipy.signal import resample_poly

    sig = select_channels(signal, channels, cfg.channels).astype(np.float64)
    # EDF lido pelo MNE chega em volts (EEG ~1e-5); .eea e .csv já vêm em µV (~10).
    if np.median(np.abs(sig)) < 1e-2:
        sig = sig * 1e6
    sig = _filter_segments(sig, sfreq, segments, cfg.l_freq, cfg.h_freq, cfg.h_trans, cfg.detrend)

    if abs(sfreq - cfg.target_sfreq) > 1e-6:
        ratio = Fraction(cfg.target_sfreq / sfreq).limit_denominator(1000)
        parts, new_segments, pos = [], [], 0
        for a, b in segments:
            piece = resample_poly(sig[:, a:b], ratio.numerator, ratio.denominator, axis=-1)
            parts.append(piece)
            new_segments.append((pos, pos + piece.shape[1]))
            pos += piece.shape[1]
        sig = np.concatenate(parts, axis=1)
        segments = new_segments

    if cfg.reference == "average":
        sig = sig - sig.mean(axis=0, keepdims=True)
    return sig.astype(np.float32), segments


MAX_ICA_EXCLUDED = 4


def apply_ica(sig: np.ndarray, sfreq: float, channels: tuple[str, ...],
              min_seconds: float) -> tuple[np.ndarray, int]:
    """Remove componentes de olho (proxy F7/F8) e de músculo. Devolve (sinal, nº removido).

    -1 = gravação curta demais, devolvida sem ICA. Nunca remove mais que
    `MAX_ICA_EXCLUDED` componentes: com só 16 canais, um limiar frouxo levaria
    atividade cerebral frontal junto.
    """
    import mne
    if sig.shape[1] < min_seconds * sfreq:
        return sig, -1
    info = mne.create_info(list(channels), sfreq, "eeg", verbose="ERROR")
    raw = mne.io.RawArray(sig.astype(np.float64) * 1e-6, info, verbose="ERROR")  # MNE usa volts
    raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
    ica = mne.preprocessing.ICA(n_components=len(channels) - 1, method="fastica",
                                random_state=0, max_iter="auto", verbose="ERROR")
    ica.fit(raw, verbose="ERROR")
    scored: dict[int, float] = {}
    for finder in (lambda: ica.find_bads_eog(raw, ch_name=["F7", "F8"], verbose="ERROR"),
                   lambda: ica.find_bads_muscle(raw, verbose="ERROR")):
        try:
            idx, scores = finder()
        except Exception:
            continue
        scores = np.abs(np.atleast_2d(scores)).max(axis=0)
        for i in idx:
            scored[int(i)] = max(scored.get(int(i), 0.0), float(scores[i]))
    ica.exclude = sorted(scored, key=scored.get, reverse=True)[:MAX_ICA_EXCLUDED]
    if not ica.exclude:
        return sig, 0
    cleaned = ica.apply(raw.copy(), verbose="ERROR").get_data() * 1e6
    return cleaned.astype(np.float32), len(ica.exclude)


def recording_key(rel_path: str) -> str:
    """'healthy/aszed/subset_1/subject_11/1/Phase 1.edf' → nome de arquivo estável."""
    return rel_path.replace("\\", "/").replace("/", "__").replace(" ", "_").rsplit(".", 1)[0]


def harmonize_one(job: dict) -> dict:
    """Processa uma gravação e grava o .npz. Roda em processo separado."""
    from .loaders import load_segments

    out_path = Path(job["out_path"])
    if out_path.exists():
        return {"key": job["key"], "status": "cached"}
    cfg = HarmonizeConfig(**job["cfg"])
    base_path = Path(job["base_path"]) if job.get("base_path") else None
    n_ica = -1
    try:
        if base_path is not None and base_path.exists():
            # ICA sobre o sinal já harmonizado: não precisa reler o bruto.
            d = np.load(base_path)
            sig, segs, sfreq = d["signal"], [tuple(x) for x in d["segments"]], float(d["orig_sfreq"])
        else:
            signal, sfreq, chs, segs = load_segments(Path(job["path"]),
                                                     channels=_wanted_raw_names(cfg.channels))
            sig, segs = harmonize(signal, sfreq, chs, segs, cfg)
        if cfg.ica:
            sig, n_ica = apply_ica(sig, cfg.target_sfreq, cfg.channels, cfg.ica_min_seconds)
    except Exception as e:  # gravação ruim não derruba o lote
        return {"key": job["key"], "status": "skip", "error": f"{type(e).__name__}: {e}"}
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(tmp, signal=sig, segments=np.asarray(segs, dtype=np.int64),
             sfreq=np.float32(cfg.target_sfreq), orig_sfreq=np.float32(sfreq),
             n_ica_excluded=np.int64(n_ica))
    tmp.replace(out_path)
    return {"key": job["key"], "status": "ok", "seconds": sig.shape[1] / cfg.target_sfreq}


def build_signals(root: Path, labels_csv: Path, datasets: tuple[str, ...],
                  cfg: HarmonizeConfig, workers: int = 4) -> Path:
    """Harmoniza todas as gravações do manifesto que ainda não estão no cache.

    Devolve o diretório do cache, que tem um `index.json` com uma entrada por
    gravação aproveitada (dataset, sujeito, rótulo, arquivo).
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .dataset import read_manifest

    out_dir = Path(root) / f"signals_{cfg.tag()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(root) / f"signals_{cfg.without_ica().tag()}" if cfg.ica else None
    recordings = read_manifest(Path(labels_csv), set(datasets))
    base = Path(labels_csv).parent
    jobs, meta = [], {}
    for rec in recordings:
        rel = rec.path.relative_to(base).as_posix()
        key = recording_key(rel)
        meta[key] = {"dataset": rec.dataset, "subject": f"{rec.dataset}__{rec.subject_id}",
                     "label": rec.label, "path": rel}
        jobs.append({"key": key, "path": str(rec.path), "out_path": str(out_dir / f"{key}.npz"),
                     "base_path": str(base_dir / f"{key}.npz") if base_dir else None,
                     "cfg": {"target_sfreq": cfg.target_sfreq, "l_freq": cfg.l_freq,
                             "h_freq": cfg.h_freq, "reference": cfg.reference,
                             "channels": cfg.channels, "ica": cfg.ica,
                             "ica_min_seconds": cfg.ica_min_seconds,
                             "h_trans": cfg.h_trans, "detrend": cfg.detrend}})

    # Os CSVs do archive (500 MB cada) vão primeiro, para não sobrarem no fim.
    jobs.sort(key=lambda j: not j["path"].endswith(".csv"))
    skipped = {}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(harmonize_one, j) for j in jobs]
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            if r["status"] == "skip":
                skipped[r["key"]] = r["error"]
                print(f"  [skip] {r['key']}: {r['error']}", flush=True)
            if done % 100 == 0 or done == len(jobs):
                print(f"  harmonizadas {done}/{len(jobs)} gravações", flush=True)

    index = {k: v for k, v in meta.items() if (out_dir / f"{k}.npz").exists()}
    (out_dir / "index.json").write_text(json.dumps(
        {"config": cfg.tag(), "recordings": index, "skipped": skipped}, indent=1))
    print(f"[signals] {len(index)} gravações em {out_dir} ({len(skipped)} descartadas)")
    return out_dir
