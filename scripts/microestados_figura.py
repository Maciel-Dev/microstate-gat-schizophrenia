"""Caminho A: figura do cruzamento microestados × GAT (no estilo de Zhao et al., 2024).

    python -m scripts.microestados_figura
    python -m scripts.microestados_figura --gat runs\\_microestados_gat --condicao EC

Linha 1: mapas-modelo A–D (topografias). Linha 2: saliência da GAT treinada só com as amostras de
cada microestado (sujeitos de teste): cor do eletrodo = saliência do nó (atributos do nó + força das
arestas), linhas = as 15 arestas de maior saliência. Linha 3: o mesmo para o modelo com pesos
aleatórios (checagem). Saída: <gat>/figura_cruzamento_<condição>.png e .pdf.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def topo(ax, valores, P, cmap="RdBu_r", simetrico=True, titulo=""):
    import matplotlib.pyplot as plt
    from scipy.interpolate import Rbf
    gx, gy = np.meshgrid(np.linspace(-1.05, 1.05, 140), np.linspace(-1.05, 1.05, 140))
    Z = Rbf(P[:, 0], P[:, 1], valores, function="thin_plate", smooth=0.01)(gx, gy)
    Z[gx ** 2 + gy ** 2 > 1.0] = np.nan
    v = np.nanmax(np.abs(Z))
    kw = dict(vmin=-v, vmax=v) if simetrico else dict(vmin=np.nanmin(Z), vmax=np.nanmax(Z))
    ax.contourf(gx, gy, Z, 24, cmap=cmap, **kw)
    cabeca(ax)
    ax.scatter(P[:, 0], P[:, 1], s=5, c="k", zorder=3)
    ax.set_title(titulo, fontsize=10)


def cabeca(ax):
    import matplotlib.pyplot as plt
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=1, color="0.2"))
    ax.plot([-0.1, 0, 0.1], [0.99, 1.12, 0.99], color="0.2", lw=1)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.15, 1.2); ax.set_aspect("equal"); ax.axis("off")


def rede(ax, no, aresta, P, canais, n_top=15, titulo=""):
    import matplotlib.pyplot as plt
    from matplotlib import cm
    iu, ju = np.triu_indices(len(canais), 1)
    cabeca(ax)
    top = np.argsort(-aresta)[:n_top]
    w = aresta[top] / aresta[top].max()
    for e, wi in zip(top, w):
        ax.plot(P[[iu[e], ju[e]], 0], P[[iu[e], ju[e]], 1], color="0.15", lw=0.5 + 3 * wi, alpha=0.35 + 0.5 * wi, zorder=1)
    cor = (no - no.min()) / (no.max() - no.min() + 1e-12)
    ax.scatter(P[:, 0], P[:, 1], s=40 + 160 * cor, c=cm.Reds(0.15 + 0.85 * cor), edgecolors="0.3", linewidths=0.5, zorder=3)
    for i, c in enumerate(canais):
        ax.text(P[i, 0], P[i, 1] - 0.11, c, ha="center", va="top", fontsize=5.5, color="0.3")
    ax.set_title(titulo, fontsize=10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mapas", default=str(ROOT / "runs" / "_microestados_aseeg" / "mapas.npz"))
    p.add_argument("--gat", default=str(ROOT / "runs" / "_microestados_gat"))
    p.add_argument("--condicao", default="EC")
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.microestados import CANAIS_19, CLASSES, xy

    P = xy(CANAIS_19)
    mapas = np.load(args.mapas)["modelos"]
    sal = np.load(Path(args.gat) / "saliencia.npz")
    iu, ju = np.triu_indices(len(CANAIS_19), 1)
    fig, ax = plt.subplots(3, 4, figsize=(11, 8.6))
    for j, c in enumerate(CLASSES):
        topo(ax[0, j], mapas[j], P, titulo=f"Microestado {c}")
        for lin, tipo, rot in ((1, "treinado", "GAT"), (2, "aleatorio", "pesos aleatórios")):
            chave = f"{args.condicao}__{c}__"
            if chave + tipo not in sal:
                ax[lin, j].axis("off"); continue
            no = np.nanmean(sal[chave + tipo], 0)
            ar = np.nanmean(sal[chave + "ar_" + tipo], 0)
            forca = np.zeros(len(CANAIS_19)); np.add.at(forca, iu, ar); np.add.at(forca, ju, ar)
            perfil = no / no.sum() + forca / forca.sum()
            rede(ax[lin, j], perfil, ar, P, CANAIS_19, titulo=f"{rot}, estado {c}")
    nome = {"EC": "olhos fechados", "EO": "olhos abertos"}.get(args.condicao, args.condicao)
    fig.suptitle(f"Microestados e saliência da GAT por microestado ({nome})", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(Path(args.gat) / f"figura_cruzamento_{args.condicao}.{ext}", dpi=200)
    print(f"[figura] {Path(args.gat) / f'figura_cruzamento_{args.condicao}.png'}")


if __name__ == "__main__":
    main()
