"""PyG dataset that materializes one graph per epoch (dynamic FC).

Pipeline per recording:
    raw → bandpass → ICA → epoching → (per epoch) → PSD features + FC graph

Subject-level metadata is preserved on every Data so we can do subject-level
cross-validation downstream (avoid window leakage).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset

from .loaders import load_recording
from .preprocess import PreprocConfig, preprocess
from .graph import build_dynamic_edges
from .features import band_power, node_features


@dataclass
class Recording:
    dataset: str
    subject_id: str
    label: int
    path: Path


@dataclass
class BuildConfig:
    edge_method: str = "pcc"         # "pcc" | "plv"
    edge_threshold: float = 0.2
    window_seconds: float = 2.0
    step_seconds: float | None = None
    bandpass: tuple[float, float] = (0.5, 45.0)
    apply_ica: bool = True
    datasets: tuple[str, ...] = ("teenagers", "aszed", "archive", "olejarczyk")
    relative_band_power: bool = True
    # Z-score node features across all epochs of the same recording. Forces the
    # model to learn within-recording deviations rather than each subject's
    # spectral fingerprint — main lever against cross-subject overfit.
    standardize_per_recording: bool = True
    # When True, node feature vector is 11-dim (band power + Hjorth + spectral
    # entropy + ratios). When False, just the 5 relative band powers (legacy).
    extra_features: bool = True

    def tag(self) -> str:
        ds = "+".join(sorted(self.datasets))
        ica = "ica" if self.apply_ica else "raw"
        norm = "zrec" if self.standardize_per_recording else ("rel" if self.relative_band_power else "log")
        feat = "fx" if self.extra_features else "bp"
        return f"{ds}_{self.edge_method}_w{self.window_seconds}s_{ica}_{norm}_{feat}"


RECORDING_SUFFIXES = (".edf", ".eea", ".csv", ".mat", ".vhdr", ".bdf", ".cdt", ".dat")


def read_manifest(labels_csv: Path, datasets: set[str]) -> list[Recording]:
    out: list[Recording] = []
    with open(labels_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset"] not in datasets:
                continue
            p = labels_csv.parent / row["relative_path"]
            label = 0 if row["class"] == "healthy" else 1
            if p.is_dir():
                # Pasta por sujeito: ASZED (Phase {1..4}.edf por sessão), ASEEG (EC.mat/EO.mat)…
                # Só os formatos que `loaders.load_recording` conhece; .vhdr vale pelo BrainVision.
                files = [f for f in sorted(p.rglob("*"))
                         if f.suffix.lower() in RECORDING_SUFFIXES and ".mne." not in f.name]
                for f in files:
                    out.append(Recording(row["dataset"], row["subject_id"], label, f))
            else:
                out.append(Recording(row["dataset"], row["subject_id"], label, p))
    return out


class EEGGraphDataset(InMemoryDataset):
    """One PyG Data per epoch. Cached under root/processed/<tag>.pt."""

    def __init__(self, root: Path, labels_csv: Path, cfg: BuildConfig, transform=None):
        self.labels_csv = Path(labels_csv)
        self.cfg = cfg
        super().__init__(str(root), transform=transform)
        self.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return [f"graphs_{self.cfg.tag()}.pt"]

    def process(self):
        recordings = read_manifest(self.labels_csv, set(self.cfg.datasets))
        if not recordings:
            raise RuntimeError(f"No recordings matched datasets={self.cfg.datasets}")

        data_list: list[Data] = []
        total_skipped = 0
        for i, rec in enumerate(recordings, 1):
            try:
                signal, sfreq, channels = load_recording(rec.path)
            except Exception as e:
                print(f"  [load skip {i}/{len(recordings)}] {rec.path.name}: {e}")
                total_skipped += 1
                continue

            pre_cfg = PreprocConfig(
                sfreq=sfreq,
                l_freq=self.cfg.bandpass[0], h_freq=self.cfg.bandpass[1],
                apply_ica=self.cfg.apply_ica,
                window_seconds=self.cfg.window_seconds,
                step_seconds=self.cfg.step_seconds,
            )
            try:
                epochs = preprocess(signal, sfreq, list(channels), pre_cfg)
            except Exception as e:
                print(f"  [preproc skip {i}/{len(recordings)}] {rec.path.name}: {e}")
                total_skipped += 1
                continue
            if epochs.size == 0:
                continue

            n_channels = epochs.shape[1]
            subj_global_id = f"{rec.dataset}__{rec.subject_id}"

            # Pass 1: compute node features for every epoch in this recording so
            # we can standardize across the recording before building Data objects.
            if self.cfg.extra_features:
                feats_all = np.stack(
                    [node_features(ep, sfreq, extra=True) for ep in epochs],
                    axis=0,
                )  # (n_epochs, C, 11)
            else:
                use_relative = self.cfg.relative_band_power and not self.cfg.standardize_per_recording
                feats_all = np.stack(
                    [band_power(ep, sfreq, relative=use_relative) for ep in epochs],
                    axis=0,
                )  # (n_epochs, C, 5)
            if self.cfg.standardize_per_recording:
                mu = feats_all.mean(axis=0, keepdims=True)
                sd = feats_all.std(axis=0, keepdims=True)
                feats_all = (feats_all - mu) / np.where(sd > 1e-8, sd, 1.0)
                feats_all = feats_all.astype(np.float32)

            for ep_i, ep in enumerate(epochs):
                edge_index, edge_attr = build_dynamic_edges(
                    ep, method=self.cfg.edge_method,
                    threshold=self.cfg.edge_threshold,
                )
                if edge_index.numel() == 0:
                    # avoid empty graphs (would break GNN ops) — add self loops
                    edge_index = torch.arange(n_channels).repeat(2, 1)
                    edge_attr = torch.ones(n_channels)
                data_list.append(Data(
                    x=torch.from_numpy(feats_all[ep_i]),
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=torch.tensor([rec.label], dtype=torch.long),
                    subject_global_id=subj_global_id,
                    dataset=rec.dataset,
                ))
            if i % 10 == 0:
                print(f"  processed {i}/{len(recordings)} recordings → {len(data_list)} graphs")

        if total_skipped:
            print(f"  warning: skipped {total_skipped} recordings (see log above)")
        self.save(data_list, self.processed_paths[0])
