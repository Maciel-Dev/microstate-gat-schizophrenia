"""Etapa 2 do pipeline v2: janelas → grafos densos de 16 nós, em tensores.

Todo grafo tem os mesmos 16 nós, na ordem de `montage.COMMON_16`, ligados a todos
os outros (240 arestas dirigidas). O que muda de janela para janela são as
features dos nós e os atributos das arestas:

    nó (11):    potência relativa nas 5 bandas, Hjorth (mobilidade, complexidade),
                entropia espectral, log das razões θ/α, θ/β, α/β
    aresta (11): PCC banda larga, PLV em 5 bandas, wPLI em 5 bandas

Em vez de um `InMemoryDataset` com um objeto `Data` por janela, tudo fica em
tensores contíguos (X: n×16×11, E: n×240×11). Como a estrutura do grafo é fixa, o
lote é montado por indexação na GPU (`GraphBatcher`) — sem colar milhares de
objetos Python por época, que era o gargalo do pipeline v1.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .connectivity import pcc_batch, phase_sync_batch
from .features import node_features_batch
from .harmonize import HarmonizeConfig, build_signals

CONN_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
EDGE_FEATURES = ("pcc",) + tuple(f"plv_{b}" for b in CONN_BANDS) + tuple(f"wpli_{b}" for b in CONN_BANDS)
EDGE_GROUPS = {
    "pcc": [0],
    "plv": list(range(1, 6)),
    "wpli": list(range(6, 11)),
}
NODE_FEATURES = ("rbp_delta", "rbp_theta", "rbp_alpha", "rbp_beta", "rbp_gamma",
                 "hjorth_mob", "hjorth_cplx", "spec_entropy",
                 "log_theta_alpha", "log_theta_beta", "log_alpha_beta")


@dataclass(frozen=True)
class GraphConfigV2:
    harmonize: HarmonizeConfig = field(default_factory=HarmonizeConfig)
    datasets: tuple[str, ...] = ("teenagers", "aszed", "archive", "olejarczyk")
    window_seconds: float = 2.0
    step_seconds: float | None = None
    # Margem descartada no começo e no fim de cada trecho contínuo, onde o filtro
    # deixa transiente. No archive (trials de 3 s) sobra exatamente 1 janela de 2 s
    # centrada no evento.
    margin_seconds: float = 0.5

    def tag(self) -> str:
        ds = "+".join(sorted(self.datasets))
        step = f"_s{self.step_seconds:g}" if self.step_seconds else ""
        return f"v2_{ds}_{self.harmonize.tag()}_w{self.window_seconds:g}{step}_mg{self.margin_seconds:g}"


def window_starts(segments, sfreq: float, cfg: GraphConfigV2) -> np.ndarray:
    win = int(round(cfg.window_seconds * sfreq))
    step = int(round((cfg.step_seconds or cfg.window_seconds) * sfreq))
    margin = int(round(cfg.margin_seconds * sfreq))
    starts = []
    for a, b in segments:
        a, b = a + margin, b - margin
        if b - a >= win:
            starts.extend(range(a, b - win + 1, step))
    return np.asarray(starts, dtype=np.int64)


def _band_analytic(sig: np.ndarray, sfreq: float, segments, lo: float, hi: float) -> np.ndarray:
    """Sinal analítico na banda [lo, hi], filtrando cada trecho separadamente."""
    import mne
    from scipy.signal import hilbert
    out = np.empty(sig.shape, np.complex64)
    for a, b in segments:
        x = mne.filter.filter_data(sig[:, a:b].astype(np.float64), sfreq=sfreq,
                                   l_freq=lo, h_freq=hi, verbose="ERROR")
        out[:, a:b] = hilbert(x, axis=-1)
    return out


def recording_to_tensors(sig: np.ndarray, segments, sfreq: float, cfg: GraphConfigV2):
    """(C, T) harmonizado → X (n, C, 11), E (n, C, C, 11). n pode ser 0."""
    starts = window_starts(segments, sfreq, cfg)
    C = sig.shape[0]
    win = int(round(cfg.window_seconds * sfreq))
    if starts.size == 0:
        return np.zeros((0, C, len(NODE_FEATURES)), np.float32), np.zeros((0, C, C, len(EDGE_FEATURES)), np.float32)
    take = starts[:, None] + np.arange(win)[None, :]          # (n, win)
    epochs = sig[:, take].transpose(1, 0, 2)                  # (n, C, win)

    X = node_features_batch(epochs, sfreq)
    E = np.empty((len(starts), C, C, len(EDGE_FEATURES)), np.float32)
    E[..., 0] = pcc_batch(epochs)
    for k, (lo, hi) in enumerate(CONN_BANDS.values()):
        z = _band_analytic(sig, sfreq, segments, lo, hi)
        plv, wpli = phase_sync_batch(z[:, take].transpose(1, 0, 2))
        E[..., 1 + k] = plv
        E[..., 6 + k] = wpli
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    E = np.nan_to_num(E, nan=0.0, posinf=0.0, neginf=0.0)
    return X.astype(np.float32), E


def _graphs_one(job: dict):
    d = np.load(job["path"])
    X, E = recording_to_tensors(d["signal"], [tuple(s) for s in d["segments"]],
                                float(d["sfreq"]), job["cfg"])
    return job["key"], X, E


@dataclass
class GraphTensors:
    """Todas as janelas do corpus. Índices de nó/aresta são fixos (ver `edge_index`)."""
    X: torch.Tensor            # (n, C, F) float32
    E: torch.Tensor            # (n, C*(C-1), De) float16
    y: torch.Tensor            # (n,) long
    subject: np.ndarray        # (n,) str — unidade de CV e de agregação
    dataset: np.ndarray        # (n,) str
    recording: np.ndarray      # (n,) str
    edge_index: torch.Tensor   # (2, C*(C-1)) — arestas de um grafo, i ≠ j
    channels: tuple[str, ...]
    site: np.ndarray | None = None  # (n,) str — base, ou base_equipamento (ver `recording_sites`)

    def __len__(self):
        return self.X.shape[0]

    @property
    def n_nodes(self) -> int:
        return self.X.shape[1]


def complete_edge_index(C: int) -> torch.Tensor:
    src, dst = np.where(~np.eye(C, dtype=bool))
    return torch.from_numpy(np.stack([src, dst])).long()


def _edf_n_eeg(path: Path) -> int:
    """Nº de sinais do EDF, sem o canal de anotações — lê só o cabeçalho."""
    with open(path, "rb") as f:
        head = f.read(256)
        ns = int(head[252:256].decode("ascii").strip())
        labels = f.read(16 * ns).decode("latin-1")
    names = [labels[i * 16:(i + 1) * 16].strip() for i in range(ns)]
    return sum(1 for n in names if n != "EDF Annotations")


def recording_sites(recordings: np.ndarray, sig_dir: Path, raw_root: Path) -> np.ndarray:
    """Sítio de cada janela: a base, exceto no ASZED, que vem em dois equipamentos.

    O ASZED foi gravado em um equipamento de 20 canais com referência na orelha
    ("EEG Fp1-LE"…) e em outro de 24, com EOG/EMG ("Fp1[1]"…). Cada sujeito está em
    um só, e o equipamento se associa ao diagnóstico (24 canais: 52 pacientes e 24
    controles; 20 canais: 31 e 67). Mesmo nos 16 canais comuns já harmonizados, o
    sinal identifica o equipamento com AUC 0,998 — por isso cada um é um sítio na
    normalização e no relatório (`aszed_20ch`, `aszed_24ch`). O resultado fica em
    `<sig_dir>/sites.json`.
    """
    cache_p = Path(sig_dir) / "sites.json"
    known = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    uniq, inv = np.unique(recordings, return_inverse=True)
    missing = [k for k in uniq if k not in known]
    if missing:
        index = json.loads((Path(sig_dir) / "index.json").read_text())["recordings"]
        for k in missing:
            ds = index[k]["dataset"]
            known[k] = f"aszed_{_edf_n_eeg(Path(raw_root) / index[k]['path'])}ch" if ds == "aszed" else ds
        cache_p.write_text(json.dumps(known, indent=0))
    return np.array([known[k] for k in uniq])[inv]


def _superset_cache(root: Path, cfg: GraphConfigV2) -> Path | None:
    """Cache com as mesmas opções e mais bases (ex.: as 4, quando se pedem 3)."""
    rest = cfg.tag().split("_", 2)[2]
    want = set(cfg.datasets)
    for p in sorted((root / "processed").glob(f"graphs_v2_*_{rest}.pt")):
        ds = p.name[len("graphs_v2_"):-len(f"_{rest}.pt")]
        if "_" not in ds and want <= set(ds.split("+")):
            return p
    return None


def _subset(data: GraphTensors, datasets) -> GraphTensors:
    mask = np.isin(data.dataset, list(datasets))
    idx = torch.from_numpy(np.flatnonzero(mask))
    return GraphTensors(X=data.X[idx], E=data.E[idx], y=data.y[idx], subject=data.subject[mask],
                        dataset=data.dataset[mask], recording=data.recording[mask],
                        edge_index=data.edge_index, channels=data.channels)


def subset_mask(data: GraphTensors, keep: np.ndarray, subject: np.ndarray | None = None) -> GraphTensors:
    """Janelas com `keep` verdadeiro (opcionalmente com `subject` já reescrito)."""
    idx = torch.from_numpy(np.flatnonzero(keep))
    return GraphTensors(X=data.X[idx], E=data.E[idx], y=data.y[idx],
                        subject=(data.subject if subject is None else subject)[keep],
                        dataset=data.dataset[keep], recording=data.recording[keep],
                        edge_index=data.edge_index, channels=data.channels,
                        site=None if data.site is None else data.site[keep])


def drop_sites(data: GraphTensors, sites: list[str]) -> GraphTensors:
    """Tira sítios inteiros do corpus (ex.: aszed_20ch, que após a deduplicação fica com
    3 pacientes para 47 controles — inutilizável como sítio e um atalho "equipamento = rótulo")."""
    keep = ~np.isin(data.site, list(sites))
    n_sub = len(set(data.subject[~keep].tolist()))
    print(f"[drop-sites] {sites}: {int((~keep).sum())} janelas de {n_sub} sujeitos removidas", flush=True)
    return subset_mask(data, keep)


def aszed_dedup(data: GraphTensors, root: Path) -> GraphTensors:
    """Remove do ASZED as gravações cujo sinal é idêntico, amostra por amostra, ao de OUTRO
    número de sujeito (lista em `data_processed/aszed_gravacoes_duplicadas.json`, gerada por
    `scripts/aszed_duplicatas.py`), e une o mesmo número de sujeito entre subsets
    (`aszed__subset_2__subject_101` e `aszed__subset_3__subject_101` são a mesma pessoa:
    compartilham gravações). Sem isso a divisão por sujeito vaza: a mesma janela cai em treino
    e teste com ids diferentes (e, em 5 famílias, com rótulos diferentes)."""
    import json
    import re
    lista = root / "aszed_gravacoes_duplicadas.json"
    if not lista.exists():
        raise FileNotFoundError(f"{lista}: rode `python -m scripts.aszed_duplicatas` antes")
    ruins = set(json.load(open(lista, encoding="utf-8")))
    keep = ~np.isin(data.recording, list(ruins))
    subject = np.array([re.sub(r"^aszed__subset_\d+__", "aszed__", s) for s in data.subject])
    n_antes, n_dep = len(set(data.subject[data.dataset == "aszed"])), len(set(subject[keep & (data.dataset == "aszed")]))
    print(f"[aszed-dedup] {int((~keep).sum())} janelas de {len(ruins)} gravações duplicadas removidas; "
          f"sujeitos do ASZED {n_antes} → {n_dep} (fusão por número + sem gravação limpa)", flush=True)
    return subset_mask(data, keep, subject)


def _missing_subjects(data: GraphTensors, labels_csv: Path, datasets) -> list[str]:
    """Sujeitos do manifesto que o cache não tem (o labels.csv cresceu)."""
    from .dataset import read_manifest
    want = {f"{r.dataset}__{r.subject_id}" for r in read_manifest(Path(labels_csv), set(datasets))}
    return sorted(want - set(np.unique(data.subject).tolist()))


def load_or_build(root: Path, labels_csv: Path, cfg: GraphConfigV2, workers: int = 4) -> GraphTensors:
    """Carrega o cache da etapa 2, construindo (etapa 1 e 2) o que faltar.

    Um subconjunto de bases sai filtrado do cache de um superconjunto, se houver. Se
    o manifesto ganhou sujeitos (ex.: o archive passou de 40 para 81 em 11/10/2026),
    só as gravações novas são calculadas e entram no cache, na mesma ordem que uma
    construção do zero teria.
    """
    root = Path(root)
    cache = root / "processed" / f"graphs_{cfg.tag()}.pt"
    if cache.exists():
        data = GraphTensors(**torch.load(cache, weights_only=False))
    elif (sup := _superset_cache(root, cfg)) is not None:
        print(f"[graphs] {sup.name} filtrado para {','.join(sorted(cfg.datasets))}")
        data = _subset(GraphTensors(**torch.load(sup, weights_only=False)), cfg.datasets)
    else:
        data = _build(root, labels_csv, cfg, workers)
    if missing := _missing_subjects(data, labels_csv, cfg.datasets):
        print(f"[graphs] {len(missing)} sujeitos do manifesto fora do cache "
              f"(ex.: {', '.join(missing[:3])}) — calculando só as gravações novas", flush=True)
        data = _build(root, labels_csv, cfg, workers, base=data)
    data.site = recording_sites(data.recording, root / f"signals_{cfg.harmonize.tag()}",
                                Path(labels_csv).parent)
    return data


def _build(root: Path, labels_csv: Path, cfg: GraphConfigV2, workers: int,
           base: GraphTensors | None = None) -> GraphTensors:
    from concurrent.futures import ProcessPoolExecutor

    cache = root / "processed" / f"graphs_{cfg.tag()}.pt"
    sig_dir = build_signals(root, labels_csv, cfg.datasets, cfg.harmonize, workers=workers)
    index = json.loads((sig_dir / "index.json").read_text())["recordings"]
    done = set(np.unique(base.recording).tolist()) if base is not None else set()
    keys = sorted(k for k, v in index.items() if v["dataset"] in cfg.datasets and k not in done)
    jobs = [{"key": k, "path": str(sig_dir / f"{k}.npz"), "cfg": cfg} for k in keys]

    Xs, Es, ys, subs, dss, recs = [], [], [], [], [], []
    C = len(cfg.harmonize.channels)
    src, dst = np.where(~np.eye(C, dtype=bool))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (key, X, E) in enumerate(pool.map(_graphs_one, jobs, chunksize=8), 1):
            if len(X):
                m = index[key]
                Xs.append(X)
                Es.append(E[:, src, dst, :].astype(np.float16))
                ys.append(np.full(len(X), m["label"], np.int64))
                subs.append(np.full(len(X), m["subject"], dtype=object))
                dss.append(np.full(len(X), m["dataset"], dtype=object))
                recs.append(np.full(len(X), key, dtype=object))
            if i % 200 == 0 or i == len(jobs):
                print(f"  grafos: {i}/{len(jobs)} gravações", flush=True)

    if base is not None:
        # anexa ao cache existente e reordena por gravação (ordenação estável), que é a
        # ordem de uma construção do zero — a ordem dos sujeitos define os folds
        Xs.insert(0, base.X.numpy()); Es.insert(0, base.E.numpy()); ys.insert(0, base.y.numpy())
        subs.insert(0, base.subject); dss.insert(0, base.dataset); recs.insert(0, base.recording)
    recording = np.concatenate(recs).astype(str)
    order = np.argsort(recording, kind="stable")
    # Construção do zero já sai em ordem (as chaves são processadas ordenadas): aí não
    # se reindexa, o que evitaria uma segunda cópia de X e E (~0,5 GB com 5 bases).
    em_ordem = bool(np.all(order == np.arange(len(order))))
    pega = (lambda a: a) if em_ordem else (lambda a: a[order])
    X = np.concatenate(Xs); del Xs
    X = pega(X)
    E = np.concatenate(Es); del Es
    E = pega(E)
    blob = {
        "X": torch.from_numpy(X),
        "E": torch.from_numpy(E),
        "y": torch.from_numpy(pega(np.concatenate(ys))),
        "subject": pega(np.concatenate(subs).astype(str)),
        "dataset": pega(np.concatenate(dss).astype(str)),
        "recording": pega(recording),
        "edge_index": complete_edge_index(C),
        "channels": tuple(cfg.harmonize.channels),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.replace(cache)
    print(f"[graphs] {len(blob['y'])} janelas -> {cache.name}"
          + (f" ({len(keys)} gravações novas)" if base is not None else ""))
    return GraphTensors(**blob)


# ----------------------------- normalização por fold ------------------------ #

class DatasetNormalizer:
    """z-score das features de nó por (base, canal, feature), ajustado no treino.

    Substitui o z-score por gravação (zrec) do pipeline v1. O zrec zera a média de
    cada sujeito — e a média do sujeito é justamente onde está o traço clínico
    (um paciente com mais teta frontal tem mais teta em *todas* as janelas). Aqui
    só se remove o que é da base/equipamento: média e desvio de cada base,
    calculados nos sujeitos de treino, com cada sujeito pesando igual.

    Base que não aparece no treino (validação leave-one-dataset-out) é
    normalizada com as próprias estatísticas, sem usar rótulo.

    `mode="site"` faz o mesmo por sítio (`GraphTensors.site`), que separa os dois
    equipamentos do ASZED. `mode="site_ctl"` estima média e desvio de cada sítio só com os
    CONTROLES do treino (lógica de escore normativo; plano de limpeza, passo 7): a
    proporção de pacientes, que varia entre sítios, deixa de mover a referência.
    """

    def __init__(self, mode: str = "dataset"):
        if mode not in ("dataset", "site", "site_ctl", "global", "none"):
            raise ValueError(mode)
        self.mode = mode
        self.stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _groups(self, data: GraphTensors, idx: np.ndarray) -> np.ndarray:
        if self.mode in ("site", "site_ctl"):
            if data.site is None:
                raise ValueError("normalização por sítio sem `site` nos dados")
            return data.site[idx]
        return data.dataset[idx]

    @staticmethod
    def _subject_balanced_stats(X: torch.Tensor, subjects: np.ndarray):
        uniq, inv = np.unique(subjects, return_inverse=True)
        inv_t = torch.from_numpy(inv)
        counts = torch.bincount(inv_t, minlength=len(uniq)).float()
        w = (1.0 / counts[inv_t])[:, None, None]
        w = w / w.sum()
        mu = (X * w).sum(0)
        var = ((X - mu) ** 2 * w).sum(0)
        return mu, var.clamp_min(1e-8).sqrt()

    def fit(self, data: GraphTensors, idx: np.ndarray):
        if self.mode == "none":
            return self
        if self.mode == "site_ctl":
            idx = idx[data.y[idx].numpy() == 0]
        X = data.X[idx]
        if self.mode == "global":
            self.stats["*"] = self._subject_balanced_stats(X, data.subject[idx])
            return self
        ds = self._groups(data, idx)
        for name in np.unique(ds):
            m = ds == name
            self.stats[name] = self._subject_balanced_stats(X[torch.from_numpy(m)], data.subject[idx][m])
        return self

    def transform(self, data: GraphTensors, idx: np.ndarray) -> torch.Tensor:
        X = data.X[idx].clone()
        if self.mode == "none":
            return X
        if self.mode == "global":
            mu, sd = self.stats["*"]
            return (X - mu) / sd
        ds = self._groups(data, idx)
        for name in np.unique(ds):
            m = torch.from_numpy(ds == name)
            if name not in self.stats:
                self.stats[name] = self._subject_balanced_stats(X[m], data.subject[idx][ds == name])
            mu, sd = self.stats[name]
            X[m] = (X[m] - mu) / sd
        return X


def normalize_edges(data: GraphTensors, mode: str, fit_idx: np.ndarray,
                    chunk: int = 2048) -> torch.Tensor:
    """z-score dos atributos de aresta por (grupo, aresta, atributo), como os nós.

    Sem isso o nível de sincronia carrega a assinatura do equipamento: o PLV/wPLI em
    gama do ASZED fica perto de 0,5, contra ~0,28 nas outras bases. As estatísticas
    vêm das janelas de `fit_idx` (cada sujeito pesando igual); grupo sem janela ali
    (a base nova do leave-one-dataset-out) usa as próprias, sem rótulo. Calcula em
    blocos e devolve float16, como `data.E`.
    """
    groups = data.site if mode in ("site", "site_ctl") else data.dataset
    if groups is None:
        raise ValueError("normalização por sítio sem `site` nos dados")
    out = torch.empty_like(data.E)
    fit_mask = np.zeros(len(data), bool)
    fit_mask[fit_idx] = True
    if mode == "site_ctl":           # referência só nos controles do treino (passo 7)
        fit_mask &= data.y.numpy() == 0
    for g in np.unique(groups):
        gi = np.flatnonzero(groups == g)
        fi = gi[fit_mask[gi]]
        if fi.size == 0:
            fi = gi
        uniq, inv = np.unique(data.subject[fi], return_inverse=True)
        w = torch.from_numpy(1.0 / (np.bincount(inv)[inv] * len(uniq)))
        s1 = torch.zeros(data.E.shape[1:], dtype=torch.float64)
        s2 = torch.zeros_like(s1)
        for a in range(0, fi.size, chunk):
            e = data.E[torch.from_numpy(fi[a:a + chunk])].double()
            wc = w[a:a + chunk, None, None]
            s1 += (e * wc).sum(0)
            s2 += (e * e * wc).sum(0)
        mu = s1
        sd = (s2 - mu ** 2).clamp_min(1e-12).sqrt().clamp_min(1e-4)
        mu, sd = mu.float(), sd.float()
        for a in range(0, gi.size, chunk):
            j = torch.from_numpy(gi[a:a + chunk])
            out[j] = ((data.E[j].float() - mu) / sd).half()
    return out


def zscore_per_recording(data: GraphTensors) -> torch.Tensor:
    """Equivalente ao zrec do v1 — só para ablação (ver `DatasetNormalizer`)."""
    X = data.X.clone()
    for rec in np.unique(data.recording):
        m = torch.from_numpy(data.recording == rec)
        x = X[m]
        X[m] = (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-8)
    return X


# ----------------------------- lotes na GPU --------------------------------- #

class GraphBatcher:
    """Monta lotes PyG-compatíveis (x, edge_index, batch, edge_attr) por indexação.

    Todos os grafos têm a mesma estrutura, então o edge_index de um lote é o do
    grafo-base deslocado de C em C — calculado uma vez por tamanho de lote.
    """

    def __init__(self, X: torch.Tensor, E: torch.Tensor, y: torch.Tensor,
                 edge_index: torch.Tensor, edge_cols: list[int], device):
        self.device = device
        self.X = X.to(device)
        self.E = E[:, :, edge_cols].to(device)
        self.y = y.to(device)
        self.C = X.shape[1]
        self.base_ei = edge_index.to(device)
        self._ei_cache: dict[int, torch.Tensor] = {}

    def _edge_index(self, B: int) -> torch.Tensor:
        ei = self._ei_cache.get(B)
        if ei is None:
            offs = (torch.arange(B, device=self.device) * self.C).repeat_interleave(self.base_ei.shape[1])
            ei = self.base_ei.repeat(1, B) + offs
            self._ei_cache[B] = ei
        return ei

    def batch(self, idx: torch.Tensor):
        """idx (B,) → um grafo por janela; idx (B, K) → um grafo por saco de K janelas.

        No saco, features e atributos de aresta são a média das K janelas (todas do
        mesmo sujeito): uma estimativa de PLV/wPLI em 2 s é ruidosa, e a média de K
        janelas se aproxima da conectividade estável do sujeito, que é onde está o
        traço clínico.
        """
        B = idx.shape[0]
        if idx.dim() == 1:
            x = self.X[idx]
            e = self.E[idx]
            y = self.y[idx]
        else:
            x = self.X[idx].mean(1)
            e = self.E[idx].float().mean(1)
            y = self.y[idx[:, 0]]
        x = x.reshape(B * self.C, -1)
        ea = e.reshape(-1, self.E.shape[-1]).float() if self.E.shape[-1] else None
        b = torch.arange(B, device=self.device).repeat_interleave(self.C)
        return x, self._edge_index(B), b, ea, y


class SubjectBags:
    """Sorteio e partição de janelas em sacos de K janelas do mesmo sujeito."""

    def __init__(self, idx: np.ndarray, subjects: np.ndarray, k: int, device):
        self.k = k
        self.device = device
        order = np.argsort(subjects[idx], kind="stable")
        self.sorted_idx = idx[order]
        names, starts, counts = np.unique(subjects[idx][order], return_index=True, return_counts=True)
        self.names = names
        self.starts = torch.from_numpy(starts).to(device)
        self.counts = torch.from_numpy(counts).to(device)
        self.sorted_t = torch.from_numpy(self.sorted_idx).to(device)

    def sample(self, n_bags: int, generator=None) -> torch.Tensor:
        """n_bags sacos; cada um de um sujeito sorteado com probabilidade igual."""
        s = torch.randint(len(self.names), (n_bags,), device=self.device, generator=generator)
        u = torch.rand((n_bags, self.k), device=self.device, generator=generator)
        pos = self.starts[s, None] + (u * self.counts[s, None]).long()
        return self.sorted_t[pos]

    def partition(self) -> tuple[torch.Tensor, np.ndarray]:
        """Todas as janelas de cada sujeito, em sacos consecutivos de K (o último
        completa dando a volta). Devolve (sacos (n, K), sujeito de cada saco)."""
        bags, owners = [], []
        for name, a, c in zip(self.names, self.starts.tolist(), self.counts.tolist()):
            n = max(1, -(-c // self.k))
            pos = a + (np.arange(n * self.k) % c)
            bags.append(self.sorted_idx[pos].reshape(n, self.k))
            owners.extend([name] * n)
        return torch.from_numpy(np.concatenate(bags)).to(self.device), np.asarray(owners)
