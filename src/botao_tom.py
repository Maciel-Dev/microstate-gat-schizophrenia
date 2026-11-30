"""GAT sobre grafos de conectividade por condição no paradigma botão-tom (archive).

Três condições, em blocos (Ford et al., 2014):

    1  aperta o botão e ouve o tom      2  ouve o tom (reprodução)      3  aperta, sem tom

Cada grafo tem os 23 eletrodos de `data/erp.py` como nós, ligados todos com todos. Ele é
montado a partir de um *saco* de K trials de uma condição (`data/erp_conn.py`):

    aresta (12)  PLV e wPLI em teta, alfa e beta, nas janelas pré (−250..−50 ms) e pós
                 (50..250 ms), cada uma menos a janela de base (−600..−300 ms)
    nó (13)      potencial evocado médio em 7 janelas de 0 a 400 ms (µV) e potência em
                 3 bandas × 2 janelas, em dB relativos à base

Variantes (`VARIANTES`): uma condição sozinha (c1, c2, c3), o contraste entre duas (1−2:
a ação com som menos o som sem ação; 1−3: a ação com som menos a ação sem som) e as três
juntas (c123, features concatenadas). A pergunta H1 é se o contraste separa melhor os
grupos que cada condição sozinha.

Os hiperparâmetros são os da GAT de potenciais evocados (`erp_gat.ErpGatConfig`) e ficam
fixos: não há busca nem parada antecipada com 65 sujeitos de treino por fold.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data.graphs_v2 import complete_edge_index
from .models import GATv2Net

VARIANTES = ("c1", "c2", "c3", "1-2", "1-3", "c123")
CONDS = {"c1": (1,), "c2": (2,), "c3": (3,), "1-2": (1, 2), "1-3": (1, 3), "c123": (1, 2, 3)}


@dataclass(frozen=True)
class BotaoTomConfig:
    k: int = 40                   # trials por saco
    bags_per_subject: int = 16    # sacos por sujeito de treino, por época
    test_bags: int = 32
    norm_bags: int = 8            # sacos por sujeito de treino para média e desvio
    epochs: int = 40
    batch_size: int = 64
    hidden: int = 32
    heads: int = 4
    layers: int = 2
    dropout: float = 0.3
    node_emb: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.1


class ConnBank:
    """Estatísticas por trial de todos os sujeitos, empilhadas e ordenadas por (sujeito, condição),
    para sortear sacos por indexação no dispositivo."""

    def __init__(self, root: Path, subjects: list[int], device):
        U, IM, P, A, self.ranges = [], [], [], [], {}
        pos = 0
        for s in subjects:
            z = np.load(Path(root) / f"{s}.npz")
            cond = z["cond"].astype(int)
            for c in (1, 2, 3):
                idx = np.flatnonzero(cond == c)
                U.append(z["U"][idx]); IM.append(z["S"][idx].imag.astype(np.float32))
                P.append(z["P"][idx]); A.append(z["A"][idx])
                self.ranges[(s, c)] = (pos, len(idx))
                pos += len(idx)
            self.channels = [str(c) for c in z["channels"]]
        self.U = torch.from_numpy(np.concatenate(U)).to(device)          # (N, B, W, E) complexo
        self.IM = torch.from_numpy(np.concatenate(IM)).to(device)        # (N, B, W, E)
        self.P = torch.from_numpy(np.concatenate(P)).to(device)          # (N, B, W, C)
        self.A = torch.from_numpy(np.concatenate(A)).to(device)          # (N, C, J)
        self.device = device
        self.C = self.A.shape[1]
        iu, ju = np.triu_indices(self.C, 1)
        pid = np.full((self.C, self.C), -1)
        pid[iu, ju] = np.arange(len(iu)); pid[ju, iu] = np.arange(len(iu))
        ei = complete_edge_index(self.C)
        self.edge_index = ei.to(device)
        self.dir2pair = torch.from_numpy(pid[ei[0].numpy(), ei[1].numpy()]).long().to(device)
        self.n_pairs = len(iu)

    def sample(self, subjects, c: int, rng: np.random.Generator, k: int) -> torch.Tensor:
        """Índices (B, k) de um saco por sujeito; com reposição só se o sujeito tiver < k trials."""
        rows = []
        for s in subjects:
            a, n = self.ranges[(s, c)]
            rows.append(a + rng.choice(n, k, replace=n < k))
        return torch.from_numpy(np.stack(rows)).long().to(self.device)

    def features(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sacos (B, k) → nós (B, C, 13) e arestas por par (B, E, 12)."""
        plv = self.U[idx].mean(1).abs()                                   # (B, 3, 3, E)
        im = self.IM[idx]
        wpli = im.mean(1).abs() / im.abs().mean(1).clamp_min(1e-12)
        edge = torch.cat([(m[:, :, 1:] - m[:, :, :1]).flatten(1, 2) for m in (plv, wpli)], 1)  # (B, 12, E)
        p = self.P[idx].mean(1)                                           # (B, 3, 3, C)
        db = 10 * torch.log10(p[:, :, 1:] / p[:, :, :1].clamp_min(1e-20))  # (B, 3, 2, C)
        node = torch.cat([self.A[idx].mean(1), db.flatten(1, 2).transpose(1, 2)], -1)  # (B, C, 13)
        return node, edge.transpose(1, 2)

    def variant(self, subjects, variante: str, rng, k: int):
        """Features da variante para um saco por sujeito."""
        feats = {c: self.features(self.sample(subjects, c, rng, k)) for c in CONDS[variante]}
        if variante in ("1-2", "1-3"):
            a, b = (feats[c] for c in CONDS[variante])
            return a[0] - b[0], a[1] - b[1]
        return (torch.cat([feats[c][0] for c in CONDS[variante]], -1),
                torch.cat([feats[c][1] for c in CONDS[variante]], -1))


def _graph(bank: ConnBank, node, edge):
    B, C, Fn = node.shape
    x = node.reshape(B * C, Fn)
    ea = edge[:, bank.dir2pair].reshape(-1, edge.shape[-1])
    E = bank.edge_index.shape[1]
    offs = (torch.arange(B, device=node.device) * C).repeat_interleave(E)
    ei = bank.edge_index.repeat(1, B) + offs
    b = torch.arange(B, device=node.device).repeat_interleave(C)
    return x, ei, b, ea


def subject_means(bank: ConnBank, subjects, variante, rng, k, n_bags):
    """Média de n_bags sacos por sujeito: (S, C, Fn) e (S, E, Fe) em numpy."""
    acc_n, acc_e = 0, 0
    for _ in range(n_bags):
        n, e = bank.variant(subjects, variante, rng, k)
        acc_n, acc_e = acc_n + n, acc_e + e
    return (acc_n / n_bags).cpu().numpy(), (acc_e / n_bags).cpu().numpy()


def train_predict(bank: ConnBank, variante: str, train: list[int], y_train, test: list[int],
                  seed: int, cfg: BotaoTomConfig = BotaoTomConfig(), explain: bool = False):
    """Treina numa variante e devolve {sujeito: P(paciente)} e, se explain, por sujeito de teste
    a atenção média da última camada por aresta dirigida (E,) e o gradiente × entrada das
    arestas por par (E_pares,)."""
    dev = bank.device
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n0, e0 = subject_means(bank, train, variante, rng, cfg.k, cfg.norm_bags)
    mu_n = torch.from_numpy(n0.mean(0)).to(dev); sd_n = torch.from_numpy(n0.std(0) + 1e-6).to(dev)
    mu_e = torch.from_numpy(e0.mean((0, 1))).to(dev); sd_e = torch.from_numpy(e0.std((0, 1)) + 1e-6).to(dev)
    norm = lambda n, e: ((n - mu_n) / sd_n, (e - mu_e) / sd_e)
    model = GATv2Net(in_dim=n0.shape[-1], edge_dim=e0.shape[-1], n_nodes=bank.C, hidden_dim=cfg.hidden,
                     n_heads=cfg.heads, n_layers=cfg.layers, dropout=cfg.dropout,
                     node_emb_dim=cfg.node_emb, readout="flatten").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = int(np.ceil(len(train) * cfg.bags_per_subject / cfg.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps, pct_start=0.1)
    train, y_arr = np.asarray(train), np.asarray(y_train)
    for _ in range(cfg.epochs):
        model.train()
        owners = np.repeat(np.arange(len(train)), cfg.bags_per_subject)
        rng.shuffle(owners)
        for a in range(0, len(owners), cfg.batch_size):
            o = owners[a:a + cfg.batch_size]
            with torch.no_grad():
                n, e = norm(*bank.variant(train[o].tolist(), variante, rng, cfg.k))
            x, ei, b, ea = _graph(bank, n, e)
            y = torch.from_numpy(y_arr[o]).long().to(dev)
            loss = F.cross_entropy(model(x, ei, b, ea), y, label_smoothing=cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    prob, attn, sal = {}, {}, {}
    E = bank.edge_index.shape[1]
    for s in test:
        with torch.no_grad():
            n, e = norm(*bank.variant([s] * cfg.test_bags, variante, rng, cfg.k))
        x, ei, b, ea = _graph(bank, n, e)
        if not explain:
            with torch.no_grad():
                prob[s] = float(torch.softmax(model(x, ei, b, ea), -1)[:, 1].mean())
            continue
        ea = ea.clone().requires_grad_(True)
        z, att = model.embed(x, ei, b, ea, return_attention=True)
        logit = model.head(z)
        prob[s] = float(torch.softmax(logit.detach(), -1)[:, 1].mean())
        (logit[:, 1] - logit[:, 0]).sum().backward()
        a_last = att[-1][1][: cfg.test_bags * E].reshape(cfg.test_bags, E, -1).mean((0, 2))
        attn[s] = a_last.detach().cpu().numpy()
        gx = (ea.grad * ea).detach().reshape(cfg.test_bags, E, -1).sum(-1).mean(0)       # (E dirigidas,)
        sal[s] = torch.zeros(bank.n_pairs, device=dev).index_add_(0, bank.dir2pair, gx).cpu().numpy()
    return prob, attn, sal
