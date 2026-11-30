"""Graph construction strategies (anteprojeto §3.2.2).

Primary methods (per epoch, dynamic functional connectivity):
    - "pcc"  : Pearson Correlation Coefficient
    - "plv"  : Phase Locking Value

Ablation / sanity-check method (per recording, static):
    - "spatial": k-NN over standard 10-20 electrode positions
"""
from __future__ import annotations

import numpy as np
import torch

from .connectivity import pcc_matrix, plv_matrix, adjacency_to_edge_index


def build_dynamic_edges(epoch: np.ndarray, method: str = "pcc",
                        threshold: float = 0.2,
                        keep_weights: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-epoch graph. Returns (edge_index, edge_attr) as torch tensors."""
    if method == "pcc":
        adj = pcc_matrix(epoch)
    elif method == "plv":
        adj = plv_matrix(epoch)
    else:
        raise ValueError(f"Unknown dynamic edge method: {method!r}")
    edge_index, edge_attr = adjacency_to_edge_index(
        adj, threshold=threshold, keep_weights=keep_weights, symmetric=True)
    ei = torch.from_numpy(edge_index)
    ea = torch.from_numpy(edge_attr) if edge_attr is not None else None
    return ei, ea


def build_spatial_edges(channels: list[str], k: int = 6) -> torch.Tensor:
    """Static k-NN over the standard_1020 montage positions (ablation only)."""
    import mne
    pos_lookup = {k.lower(): v for k, v in
                  mne.channels.make_standard_montage("standard_1020")
                  .get_positions()["ch_pos"].items()}
    kept_idx, coords = [], []
    for i, ch in enumerate(channels):
        v = pos_lookup.get(ch.lower())
        if v is not None:
            kept_idx.append(i)
            coords.append(v)
    if not coords:
        raise ValueError("No channels match the standard_1020 montage.")
    coords = np.asarray(coords)
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    k = min(k, len(coords) - 1)
    nbrs = np.argpartition(dist, k, axis=1)[:, :k]
    src = np.repeat(np.arange(len(coords)), k)
    dst = nbrs.reshape(-1)
    edge = np.unique(np.stack([np.concatenate([src, dst]),
                               np.concatenate([dst, src])], axis=0), axis=1)
    idx_map = np.asarray(kept_idx, dtype=np.int64)
    return torch.from_numpy(idx_map[edge]).long()
