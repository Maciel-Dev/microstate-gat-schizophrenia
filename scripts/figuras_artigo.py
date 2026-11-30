"""Figuras do manuscrito (Frontiers), com rótulos em inglês.

    python -m scripts.figuras_artigo                 # todas
    python -m scripts.figuras_artigo --so 1 3 S1     # só algumas

Lê apenas resultados já gravados em runs/ e data_processed/ (não roda nenhuma análise) e grava em
runs/_artigo/ cada figura em PNG e TIFF (300 dpi) e em PDF. Largura de 180 mm (página inteira da
Frontiers). Cores: controles azul, pacientes laranja (paleta validada com validate_palette.js); os cinco
mapas da Figura S3 usam cinco outras cores validadas em todos os pares, sempre com rótulo direto.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "_artigo"

W = 7.087                                                         # 180 mm
CTL, PAC = "#2a78d6", "#eb6834"
TINTA, SUAVE, GRADE = "#1f1f1e", "#6b6a66", "#d9d8d4"
COR_MAPA = {"M1": "#1baf7a", "M2": "#eda100", "M3": "#6250d6", "M4": "#e34948", "M5": "#008300"}
AZUIS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGENTE = ["#0d366b", "#256abf", "#86b6ef", "#f0efec", "#f2aaa3", "#d03b3b", "#7a1b1b"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": True})
    return plt


def cmaps():
    from matplotlib.colors import LinearSegmentedColormap
    return (LinearSegmentedColormap.from_list("div", DIVERGENTE, N=256),
            LinearSegmentedColormap.from_list("seq", AZUIS, N=256))


def salvar(fig, nome: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{nome}.png", dpi=300, facecolor="white")
    fig.savefig(OUT / f"{nome}.tiff", dpi=300, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / f"{nome}.pdf", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"[figura] {OUT / (nome + '.png')}")


def estilo(ax, grade="y") -> None:
    if grade:
        ax.grid(axis=grade, color=GRADE, lw=0.5)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(SUAVE)
    ax.tick_params(colors=TINTA, width=0.6, length=2.5)
    ax.xaxis.label.set_color(TINTA); ax.yaxis.label.set_color(TINTA)


def letra(fig, x: float, y: float, s: str) -> None:
    fig.text(x, y, s, fontsize=12, fontweight="bold", color=TINTA, ha="left", va="top")


def topo(ax, v, P, cmap, vlim=None, niveis=28, pontos=2.5) -> object:
    """Topografia interpolada (placa fina) dentro do círculo da cabeça; nariz para cima."""
    import matplotlib.pyplot as plt
    from scipy.interpolate import Rbf
    gx, gy = np.meshgrid(np.linspace(-1.02, 1.02, 180), np.linspace(-1.02, 1.02, 180))
    Z = Rbf(P[:, 0], P[:, 1], v, function="thin_plate", smooth=0.01)(gx, gy)
    Z[gx ** 2 + gy ** 2 > 1.0] = np.nan
    if vlim is None:
        a = float(np.nanmax(np.abs(Z))); vlim = (-a, a)
    cs = ax.contourf(gx, gy, np.clip(Z, vlim[0], vlim[1]), np.linspace(vlim[0], vlim[1], niveis + 1), cmap=cmap)
    for c in getattr(cs, "collections", []):
        c.set_edgecolor("face")
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.8, color=TINTA))
    ax.plot([-0.09, 0, 0.09], [0.995, 1.11, 0.995], color=TINTA, lw=0.8)
    for s in (-1, 1):
        ax.plot([s * 1.0, s * 1.06, s * 1.06, s * 1.0], [0.14, 0.10, -0.10, -0.14], color=TINTA, lw=0.8)
    if pontos:
        ax.scatter(P[:, 0], P[:, 1], s=pontos, c=TINTA, lw=0, zorder=3)
    ax.set_xlim(-1.14, 1.14); ax.set_ylim(-1.1, 1.18); ax.set_aspect("equal"); ax.axis("off")
    return cs


def d_cohen(a, b) -> float:
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def fdr(p) -> np.ndarray:
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1)
    return out


def ic95(v) -> float:
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def media_ic(ax, x, v, cor, s=26) -> None:
    h = ic95(v)
    ax.plot([x, x], [v.mean() - h, v.mean() + h], color=TINTA, lw=1.3, solid_capstyle="round", zorder=4)
    ax.scatter([x], [v.mean()], s=s, color=cor, edgecolor="white", lw=0.9, zorder=5)


# ------------------------------------------------------------------------------------------ dados
def deltas_aseeg() -> tuple[dict[str, np.ndarray], np.ndarray, list[str]]:
    """EO − EC por sujeito para os 12 parâmetros (só quem tem as duas condições)."""
    with open(ROOT / "runs" / "_microestados_aseeg" / "parametros.csv", encoding="utf-8") as fh:
        L = list(csv.DictReader(fh))
    por = {(l["sujeito"], l["condicao"]): l for l in L}
    suj = sorted({s for s, c in por if (s, "EC") in por and (s, "EO") in por})
    y = np.array([int(por[(s, "EC")]["grupo"]) for s in suj])
    chaves = [f"{m}_{c}" for m in ("cobertura", "ocorrencia", "duracao") for c in "ABCD"]
    D = {k: np.array([float(por[(s, "EO")][k]) - float(por[(s, "EC")][k]) for s in suj]) for k in chaves}
    return D, y, suj


def matriz_cruzamento(sal, mapas: np.ndarray, cond: str, cfgs: list[str], tipo: str):
    """R[i, j] = r(perfil de saliência do modelo i, |mapa j|); média da diagonal e p por permutação dos mapas."""
    C = mapas.shape[1]
    iu, ju = np.triu_indices(C, 1)
    k = len(cfgs)
    R = np.zeros((k, k)); perfis = []
    for i, cfg in enumerate(cfgs):
        no = np.nanmean(sal[f"{cond}__{cfg}__{tipo}"], 0)
        ar = np.nanmean(sal[f"{cond}__{cfg}__ar_{tipo}"], 0)
        forca = np.zeros(C); np.add.at(forca, iu, ar); np.add.at(forca, ju, ar)
        perfil = no / no.sum() + forca / forca.sum()
        perfis.append(perfil)
        R[i] = [stats.pearsonr(perfil, np.abs(mapas[j]))[0] for j in range(k)]
    diag = float(np.trace(R) / k)
    nul = np.array([np.mean([R[i, pp[i]] for i in range(k)]) for pp in itertools.permutations(range(k))])
    return R, diag, float(np.mean(nul >= diag - 1e-12)), np.array(perfis)


ANINHADO = ROOT / "runs" / "_microestados_aninhado" / "figuras.npz"


def matriz_aninhada(an, cond: str, tipo: str):
    """Matriz da análise com templates aninhados (perfil agregado × média dos templates dos folds), diagonal, p e perfis."""
    R = an[f"R__{cond}__{tipo}"]
    k = len(R)
    diag = float(np.trace(R) / k)
    nul = np.array([np.mean([R[i, pp[i]] for i in range(k)]) for pp in itertools.permutations(range(k))])
    return R, diag, float(np.mean(nul >= diag - 1e-12)), an[f"perfil__{cond}__{tipo}"]


def desenhar_matriz(ax, R, linhas, colunas, titulo, cmap, vmax=0.9):
    im = ax.imshow(R, cmap=cmap, vmin=-vmax, vmax=vmax)
    k = len(R)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, sn(R[i, j]), ha="center", va="center", fontsize=7.5,
                    color="white" if abs(R[i, j]) > 0.55 else TINTA, fontweight="bold" if i == j else "normal")
        ax.add_patch(__import__("matplotlib").patches.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=TINTA, lw=1.3))
    ax.set_xticks(range(k)); ax.set_xticklabels(colunas)
    ax.set_yticks(range(k)); ax.set_yticklabels(linhas)
    ax.tick_params(length=0, colors=TINTA)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(titulo, loc="left", color=TINTA, fontsize=8.5)
    return im


def sn(x: float, casas: int = 2) -> str:
    """Número com sinal, menos tipográfico e sem zero negativo."""
    t = f"{x:+.{casas}f}"
    if float(t) == 0:
        t = f"{0:.{casas}f}"
    return t.replace("-", "\u2212")


def fmt_p(p: float) -> str:
    return f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"


# ---------------------------------------------------------------------------------------- Figura 1
def figura1():
    plt = _plt()
    from src.microestados import CANAIS_19, xy
    DIV, _ = cmaps()
    M = np.load(ROOT / "runs" / "_microestados_aseeg" / "mapas.npz")["modelos"]
    P = xy(CANAIS_19)
    D, y, suj = deltas_aseeg()
    chaves = list(D)
    t = {k: stats.ttest_ind(D[k][y == 1], D[k][y == 0]) for k in chaves}
    q = dict(zip(chaves, fdr([t[k].pvalue for k in chaves])))
    print(f"Figura 1: {len(suj)} sujeitos ({int((y == 0).sum())} controles, {int(y.sum())} pacientes)")
    for k in chaves:
        print(f"   {k:14s} Δctl {D[k][y == 0].mean():+7.2f}  Δpac {D[k][y == 1].mean():+7.2f}  "
              f"d {d_cohen(D[k][y == 1], D[k][y == 0]):+.2f}  p {t[k].pvalue:.4f}  q {q[k]:.4f}")

    fig = plt.figure(figsize=(W, 5.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 2.25], left=0.085, right=0.985, top=0.93, bottom=0.085, hspace=0.32, wspace=0.34)
    sub = gs[0, :].subgridspec(1, 6, width_ratios=[0.9, 1, 1, 1, 1, 0.9], wspace=0.08)
    for j, c in enumerate("ABCD"):
        ax = fig.add_subplot(sub[0, j + 1])
        cs = topo(ax, M[j] / np.abs(M[j]).max(), P, DIV, vlim=(-1, 1))
        ax.set_title(f"Class {c}", fontsize=9, color=TINTA, pad=2)
    cax = fig.add_axes([0.875, 0.74, 0.011, 0.15])
    cb = fig.colorbar(cs, cax=cax, ticks=[-1, 0, 1]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7); cb.set_label("Normalized\npotential", fontsize=7, color=TINTA)

    nomes = {"cobertura": ("Coverage", "Change in coverage (percentage points)"),
             "ocorrencia": ("Occurrence", "Change in occurrence (per second)"),
             "duracao": ("Mean duration", "Change in duration (ms)")}
    rng = np.random.default_rng(0)
    for col, (m, (tit, yl)) in enumerate(nomes.items()):
        ax = fig.add_subplot(gs[1, col])
        topo_y = []
        for j, c in enumerate("ABCD"):
            v = D[f"{m}_{c}"]
            for g, cor, dx in ((0, CTL, -0.2), (1, PAC, 0.2)):
                vg = v[y == g]
                ax.scatter(j + dx + rng.uniform(-0.085, 0.085, len(vg)), vg, s=5, color=cor, alpha=0.38, lw=0, zorder=2)
                media_ic(ax, j + dx, vg, cor)
            topo_y.append(v.max())
        ax.axhline(0, color=TINTA, lw=0.7, zorder=1)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.10 * (hi - lo))
        for j, c in enumerate("ABCD"):
            if q[f"{m}_{c}"] < 0.05:
                ax.text(j, hi + 0.035 * (hi - lo), "*", ha="center", va="center", fontsize=13, color=TINTA)
        ax.set_xticks(range(4)); ax.set_xticklabels(list("ABCD"))
        ax.set_xlim(-0.55, 3.55)
        ax.set_xlabel("Microstate class"); ax.set_ylabel(yl)
        ax.set_title(tit, loc="left", color=TINTA)
        estilo(ax)
        ax.tick_params(axis="x", length=0)
        if col == 0:
            for g, cor, nome in ((0, CTL, "Controls"), (1, PAC, "Patients")):
                ax.scatter([], [], s=26, color=cor, edgecolor="white", lw=0.9, label=f"{nome} (n = {int((y == g).sum())})")
            ax.legend(frameon=False, loc="lower left", handletextpad=0.2, borderaxespad=0.2)
    letra(fig, 0.008, 0.99, "A"); letra(fig, 0.008, 0.665, "B")
    fig.text(0.985, 0.655, "Eyes open minus eyes closed; markers show the mean and 95% CI", ha="right", va="top", fontsize=7.5, color=SUAVE)
    salvar(fig, "Figure1")


# ---------------------------------------------------------------------------------------- Figura 2
def figura2():
    plt = _plt()
    an = np.load(ANINHADO)                      # análise principal: templates estimados só no treino de cada fold
    rot = {"EC": "Eyes\nclosed", "EO": "Eyes\nopen", "REAT": "Reactivity\n(open − closed)", "ECEO": "Both\nconcatenated"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.35), gridspec_kw={"width_ratios": [1.22, 1], "left": 0.075, "right": 0.985,
                                                                         "top": 0.9, "bottom": 0.2, "wspace": 0.27})
    rng = np.random.default_rng(0)
    print("Figura 2A (AUC por fold, média ± DP):")
    for j, cond in enumerate(("EC", "EO", "REAT", "ECEO")):
        for dx, modelo, marca, cheio in ((-0.17, "gat", "o", True), (0.17, "logreg", "s", False)):
            v = an[f"auc__{cond}__{modelo}"]
            print(f"   {cond:5s} {modelo:7s} n = {len(v)}  {v.mean():.3f} ± {v.std(ddof=1):.3f}")
            a1.scatter(j + dx + rng.uniform(-0.07, 0.07, len(v)), v, s=6, color=SUAVE, alpha=0.45, lw=0, zorder=2)
            a1.plot([j + dx] * 2, [v.mean() - v.std(ddof=1), v.mean() + v.std(ddof=1)], color=TINTA, lw=1.3, zorder=3)
            a1.scatter([j + dx], [v.mean()], s=34, marker=marca, color=TINTA if cheio else "white", edgecolor=TINTA, lw=1.1, zorder=4,
                       label={"gat": "Graph attention network", "logreg": "Logistic regression"}[modelo] if j == 0 else None)
            a1.text(j + dx, 1.035, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=7.5, color=TINTA)
    a1.axhline(0.5, color=SUAVE, lw=0.8, ls=(0, (4, 3)), zorder=1)
    a1.text(3.52, 0.508, "chance", fontsize=7, color=SUAVE, ha="right", va="bottom")
    a1.set_xticks(range(4)); a1.set_xticklabels([rot[c] for c in ("EC", "EO", "REAT", "ECEO")])
    a1.set_ylim(0.36, 1.09); a1.set_xlim(-0.55, 3.55); a1.set_yticks(np.arange(0.4, 1.01, 0.1))
    a1.set_ylabel("AUC per cross-validation fold")
    a1.set_xlabel("Input to the classifier")
    a1.legend(frameon=False, loc="lower left", handletextpad=0.3, borderaxespad=0.2, ncol=1)
    estilo(a1); a1.tick_params(axis="x", length=0)

    e, yy, s_e = an["escore"], an["y"].astype(int), [str(s) for s in an["sujeito"]]
    D, y, suj = deltas_aseeg()
    idx = [suj.index(s) for s in s_e]
    assert np.array_equal(y[idx], yy), "grupos não batem"
    d = D["ocorrencia_B"][idx]
    for g, cor in ((0, CTL), (1, PAC)):
        a2.scatter(d[yy == g], e[yy == g], s=15, color=cor, edgecolor="white", lw=0.6, zorder=3)
    r = {nome: stats.spearmanr(e[m], d[m]) for nome, m in (("All", np.ones(len(e), bool)), ("Controls", yy == 0), ("Patients", yy == 1))}
    print("Figura 2B:", {k: (round(v[0], 2), round(v[1], 4)) for k, v in r.items()})
    y0 = 0.97
    for nome, cor in (("All", TINTA), ("Controls", CTL), ("Patients", PAC)):
        a2.scatter([0.56], [y0 - 0.012], s=15, color=cor, edgecolor="white", lw=0.6, transform=a2.transAxes, clip_on=False,
                   zorder=5, alpha=0 if nome == "All" else 1)
        a2.text(0.60, y0, f"{nome}: ρ = {sn(r[nome][0])}", transform=a2.transAxes, ha="left", va="top", fontsize=7.5, color=TINTA)
        y0 -= 0.07
    a2.set_xlabel("Change in class B occurrence\non eye opening (per second)")
    a2.set_ylabel("Reactivity score (out-of-sample logit)")
    estilo(a2, grade="both")
    letra(fig, 0.006, 0.99, "A"); letra(fig, 0.565, 0.99, "B")
    salvar(fig, "Figure2")


# ---------------------------------------------------------------------------------------- Figura 3
def figura3():
    plt = _plt()
    from src.microestados import CANAIS_19, xy
    DIV, SEQ = cmaps()
    P = xy(CANAIS_19)
    an = np.load(ANINHADO)
    M = an["Tm"]                                # média, sobre os 25 folds, da topografia absoluta dos templates de treino
    res = {tipo: matriz_aninhada(an, "EC", tipo) for tipo in ("aleatorio", "treinado")}
    for tipo, (R, diag, p, _) in res.items():
        fora = (R.sum() - np.trace(R)) / 12
        print(f"Figura 3, EC, {tipo}: diagonal {diag:+.2f}, fora {fora:+.2f}, p = {p:.3f}")

    fig = plt.figure(figsize=(W, 7.25))
    cima = fig.add_gridspec(3, 4, left=0.2, right=0.9, top=0.955, bottom=0.44, hspace=0.12, wspace=0.05)
    linhas = [("Template\n(absolute value)", None), ("Saliency,\nrandom weights", "aleatorio"), ("Saliency,\ntrained network", "treinado")]
    for i, (rot, tipo) in enumerate(linhas):
        for j, c in enumerate("ABCD"):
            ax = fig.add_subplot(cima[i, j])
            v = np.abs(M[j]) if tipo is None else res[tipo][3][j]
            v = (v - v.min()) / (v.max() - v.min())
            cs = topo(ax, v, P, SEQ, vlim=(0, 1))
            if i == 0:
                ax.set_title(f"Class {c}", fontsize=9, color=TINTA, pad=2)
            if j == 0:
                ax.text(-1.32, 0, rot, ha="right", va="center", fontsize=8, color=TINTA, transform=ax.transData)
    cax = fig.add_axes([0.925, 0.60, 0.011, 0.2])
    cb = fig.colorbar(cs, cax=cax, ticks=[0, 1]); cb.outline.set_visible(False)
    cb.ax.set_yticklabels(["min", "max"]); cb.ax.tick_params(length=0, labelsize=7)
    cb.set_label("Scaled within each map", fontsize=7, color=TINTA)

    baixo = fig.add_gridspec(1, 2, left=0.2, right=0.9, top=0.355, bottom=0.045, wspace=0.42)
    for j, (tipo, nome) in enumerate((("aleatorio", "Random weights"), ("treinado", "Trained network"))):
        R, diag, p, _ = res[tipo]
        ax = fig.add_subplot(baixo[0, j])
        im = desenhar_matriz(ax, R, [f"Model {c}" for c in "ABCD"], list("ABCD"),
                             f"{nome}\ndiagonal mean {sn(diag)}, {fmt_p(p)}", DIV)
        ax.set_xlabel("Template of class")
    cax = fig.add_axes([0.925, 0.085, 0.011, 0.2])
    cb = fig.colorbar(im, cax=cax, ticks=[-0.9, 0, 0.9]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7); cb.set_label("Pearson r", fontsize=7, color=TINTA)
    letra(fig, 0.008, 0.995, "A"); letra(fig, 0.008, 0.415, "B")
    salvar(fig, "Figure3")


# ------------------------------------------------------------------- Figura S3 (antes, Figura 4)
def figura_s3():
    plt = _plt()
    from scripts.erp_microestados import segmentos, xy as xy_erp
    DIV, _ = cmaps()
    z = np.load(ROOT / "runs" / "_erp_microestados" / "mapas.npz")
    M, canais, nomes, tj, lab, gfp = z["modelos"], [str(c) for c in z["canais"]], [str(n) for n in z["nomes"]], z["tempos"], z["rotulos_ga"], z["gfp_ga"]
    P = xy_erp(canais)
    papel = {"M1": "motor preparation", "M2": "N1", "M3": "no tone", "M4": "press", "M5": "P2"}

    fig = plt.figure(figsize=(W, 6.5))
    cima = fig.add_gridspec(1, 5, left=0.07, right=0.9, top=0.93, bottom=0.71, wspace=0.05)
    for m in range(len(M)):
        ax = fig.add_subplot(cima[0, m])
        cs = topo(ax, M[m] / np.abs(M[m]).max(), P, DIV, vlim=(-1, 1))
        ax.set_title(f"{nomes[m]}: {papel[nomes[m]]}", fontsize=8, color=TINTA, pad=2)
        ax.plot([-0.8, 0.8], [-1.2, -1.2], color=COR_MAPA[nomes[m]], lw=4, solid_capstyle="butt", clip_on=False)
    cax = fig.add_axes([0.925, 0.75, 0.011, 0.14])
    cb = fig.colorbar(cs, cax=cax, ticks=[-1, 0, 1]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7); cb.set_label("Normalized\npotential", fontsize=7, color=TINTA)

    esq = fig.add_gridspec(3, 1, left=0.07, right=0.6, top=0.615, bottom=0.085, hspace=0.42)
    cond = ["Press + tone", "Tone only (passive)", "Press only"]
    ymax = float(gfp[:3].max()) * 1.22
    for c in range(3):
        ax = fig.add_subplot(esq[c, 0])
        for m, a, b in segmentos(lab[c], tj):
            ax.axvspan(a + 1.5, b - 1.5, color=COR_MAPA[nomes[m]], alpha=0.42, lw=0)
            if b - a >= 38:
                ax.text((a + b) / 2, ymax * 0.975, nomes[m], ha="center", va="top", fontsize=7, color=TINTA)
        ax.plot(tj, gfp[c], color=TINTA, lw=1.2)
        ax.plot([0, 0], [0, ymax * 0.84], color=TINTA, lw=0.7, ls=(0, (4, 3)))
        ax.set_ylim(0, ymax); ax.set_xlim(tj[0], tj[-1] + (tj[1] - tj[0]))
        ax.set_ylabel("GFP (µV)")
        ax.set_title(cond[c], loc="left", color=TINTA, fontsize=8.5, pad=3)
        estilo(ax, grade=None)
        if c == 2:
            ax.set_xlabel("Time from the press or the tone (ms)")
        else:
            ax.set_xticklabels([])

    t = np.load(ROOT / "runs" / "_erp_microestados" / "teta_por_estado.npz")
    V, est, g = t["V"], [str(e) for e in t["estados"]], t["grupo"].astype(int)
    con = V[:, 0, :] - V[:, 1, :]
    ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.7, right=0.985, top=0.615, bottom=0.085)[0, 0])
    rng = np.random.default_rng(0)
    print("Figura S3C (teta wPLI, 1 − 2):")
    ps = []
    for j, e in enumerate(est):
        for gg, cor, dx in ((0, CTL, -0.2), (1, PAC, 0.2)):
            v = con[g == gg, j]
            ax.scatter(j + dx + rng.uniform(-0.08, 0.08, len(v)), v, s=5, color=cor, alpha=0.38, lw=0, zorder=2)
            media_ic(ax, j + dx, v, cor)
        tt = stats.ttest_ind(con[g == 1, j], con[g == 0, j]); ps.append(tt.pvalue)
        print(f"   {e}: controles {con[g == 0, j].mean():+.4f}, pacientes {con[g == 1, j].mean():+.4f}, d {d_cohen(con[g == 1, j], con[g == 0, j]):+.2f}, p {tt.pvalue:.4f}")
    ax.axhline(0, color=TINTA, lw=0.7, zorder=1)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.08 * (hi - lo))
    ax.text(est.index("M1"), hi + 0.02 * (hi - lo), "*", ha="center", va="center", fontsize=13, color=TINTA)
    ax.set_xticks(range(len(est))); ax.set_xticklabels([f"{e}\n{papel[e].replace('motor preparation', 'motor prep.')}" for e in est])
    ax.set_xlim(-0.55, len(est) - 0.45)
    ax.set_ylabel("Theta wPLI: press + tone minus tone only")
    for gg, cor, nome in ((0, CTL, "Controls"), (1, PAC, "Patients")):
        ax.scatter([], [], s=26, color=cor, edgecolor="white", lw=0.9, label=f"{nome} (n = {int((g == gg).sum())})")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    estilo(ax); ax.tick_params(axis="x", length=0)
    letra(fig, 0.008, 0.995, "A"); letra(fig, 0.008, 0.665, "B"); letra(fig, 0.635, 0.665, "C")
    salvar(fig, "FigureS3")


# ------------------------------------------------------------------- Figura S4 (antes, Figura 5)
def figura_s4():
    plt = _plt()
    from scripts.microestados_meta import COORTES, efeitos_de, meta
    ingles = {"aseeg": "ASEEG, Tehran", "olejarczyk": "Warsaw", "racz": "Budapest", "teenagers": "Moscow, adolescents",
              "pittsburgh": "Pittsburgh, first episode"}
    paineis = [("cobertura_C", "Coverage of class C"), ("cobertura_D", "Coverage of class D"),
               ("ocorrencia_C", "Occurrence of class C"), ("duracao_D", "Duration of class D")]
    fig, eixos = plt.subplots(2, 2, figsize=(W, 6.3), gridspec_kw={"left": 0.235, "right": 0.87, "top": 0.94, "bottom": 0.075,
                                                                    "wspace": 0.62, "hspace": 0.36})
    print("Figura S4:")
    for ax, (k, titulo) in zip(eixos.ravel(), paineis):
        ef = efeitos_de(k, COORTES); m = meta(ef)
        print(f"   {k}: crônicos {m['crônico']['g']:+.2f} (p {m['crônico']['p']:.3f}), início {m['início']['g']:+.2f} (p {m['início']['p']:.3f}), "
              f"todas {m['todas']['g']:+.2f} (p {m['todas']['p']:.3f}), entre estágios p {m['entre']['p']:.3f}")
        linhas = []
        for est, nome in (("crônico", "Established illness"), ("início", "Early course")):
            sub = [e for e in ef if e["estagio"] == est]
            wt = 1 / (np.array([e["v"] for e in sub]) + m[est]["tau2"])
            for e, w in zip(sub, wt):
                se = np.sqrt(e["v"])
                linhas.append((f"{ingles[e['base']]} ({e['n1']} / {e['n0']})", e["g"], e["g"] - 1.96 * se, e["g"] + 1.96 * se, "c", w))
            linhas.append((f"{nome}, pooled", m[est]["g"], m[est]["lo"], m[est]["hi"], "d", None))
        linhas.append(("All cohorts, pooled", m["todas"]["g"], m["todas"]["lo"], m["todas"]["hi"], "d", None))
        ypos, yy = [], 0.0
        for l in linhas:
            ypos.append(yy); yy -= 1.0 if l[4] == "c" else 1.45
        wmax = max(l[5] for l in linhas if l[5] is not None)
        for (rot, g, lo, hi, tipo, w), yv in zip(linhas, ypos):
            if tipo == "c":
                ax.plot([lo, hi], [yv, yv], color=SUAVE, lw=1.2, solid_capstyle="round", zorder=2)
                ax.scatter([g], [yv], s=10 + 34 * w / wmax, marker="s", color=SUAVE, edgecolor="white", lw=0.8, zorder=3)
            else:
                ax.fill([lo, g, hi, g], [yv, yv + 0.3, yv, yv - 0.3], color=TINTA, zorder=3, lw=0)
            ax.text(1.03, yv, f"{sn(g)} [{sn(lo)}, {sn(hi)}]", transform=ax.get_yaxis_transform(), va="center", fontsize=6.8,
                    color=TINTA, fontweight="bold" if tipo == "d" else "normal")
        ax.axvline(0, color=TINTA, lw=0.7, zorder=1)
        ax.set_yticks(ypos)
        if ax in eixos[:, 0]:
            ax.set_yticklabels([l[0] for l in linhas], fontsize=7.3, color=TINTA)
            for tk, l in zip(ax.get_yticklabels(), linhas):
                if l[4] == "d":
                    tk.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"{titulo}\nbetween stages: {fmt_p(m['entre']['p'])}", loc="left", color=TINTA, fontsize=8.5)
        ax.set_xlabel("Hedges' g (patients minus controls)")
        ax.set_xlim(-1.35, 1.35); ax.set_ylim(min(ypos) - 0.8, 0.8)
        ax.grid(axis="x", color=GRADE, lw=0.5); ax.set_axisbelow(True)
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color(SUAVE)
        ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=TINTA, width=0.6, length=2.5)
    letra(fig, 0.008, 0.995, "A"); letra(fig, 0.008, 0.505, "B")
    salvar(fig, "FigureS4")


# --------------------------------------------------------------------------------------- Figura S1
def figura_s1():
    plt = _plt()
    DIV, _ = cmaps()
    r = ROOT / "runs"
    erp = np.load(r / "_erp_microestados" / "mapas.npz")
    nomes_erp = [str(n) for n in erp["nomes"]]
    sal_erp = {}
    for d in ("_erp_microestados_gat", "_erp_microestados_gat_b"):
        zz = np.load(r / d / "saliencia.npz"); sal_erp.update({k: zz[k] for k in zz.files})
    est_erp = ["M1", "M2", "M4", "M5"]
    bases = [("ASEEG, eyes open", None, None, "EO", list("ABCD")),      # None: análise com templates aninhados
             ("Warsaw, eyes closed", np.load(r / "_microestados_gat_olejarczyk" / "saliencia.npz"), np.load(r / "_microestados_olejarczyk_v3" / "mapas.npz")["modelos"], "EC", list("ABCD")),
             ("Pittsburgh, eyes open", np.load(r / "_microestados_gat_pittsburgh" / "saliencia.npz"), np.load(r / "_microestados_pittsburgh" / "mapas.npz")["modelos"], "EO", list("ABCD")),
             ("Button-tone task, press + tone", sal_erp, erp["modelos"][[nomes_erp.index(e) for e in est_erp]], "C1", est_erp)]
    fig = plt.figure(figsize=(W, 9.3))
    gs = fig.add_gridspec(4, 2, left=0.17, right=0.86, top=0.925, bottom=0.04, hspace=0.5, wspace=0.5)
    print("Figura S1:")
    for i, (nome, sal, mapas, cond, cfgs) in enumerate(bases):
        for j, (tipo, rot) in enumerate((("aleatorio", "Random weights"), ("treinado", "Trained network"))):
            R, diag, p, _ = matriz_aninhada(np.load(ANINHADO), cond, tipo) if sal is None else matriz_cruzamento(sal, mapas, cond, cfgs, tipo)
            print(f"   {nome}, {tipo}: diagonal {diag:+.2f}, p = {p:.3f}")
            ax = fig.add_subplot(gs[i, j])
            im = desenhar_matriz(ax, R, ["Model " + c for c in cfgs], cfgs, f"{nome}\ndiagonal mean {sn(diag)}, {fmt_p(p)}", DIV)
            if i == 0:
                ax.text(0.5, 1.33, rot, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=TINTA)
            if i == 3:
                ax.set_xlabel("Template")
    cax = fig.add_axes([0.9, 0.42, 0.012, 0.16])
    cb = fig.colorbar(im, cax=cax, ticks=[-0.9, 0, 0.9]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7); cb.set_label("Pearson r", fontsize=7, color=TINTA)
    salvar(fig, "FigureS1")


# --------------------------------------------------------------------------------------- Figura S2
def figura_s2(raiz: Path):
    plt = _plt()
    from scripts.microestados_sintomas import GLOBAIS_SANS, fenotipo_pittsburgh, num, pacientes, spearman
    feno = fenotipo_pittsburgh(raiz)
    Pp = pacientes("pittsburgh")
    D = np.array([num(l["duracao_D"]) for l in Pp])
    N = np.array([np.sum([feno.get(l["sujeito"], {}).get(k, np.nan) for k in GLOBAIS_SANS]) for l in Pp])
    r, p, n = spearman(D, N)
    print(f"Figura S2: ρ = {r:+.2f}, p = {p:.5f}, n = {n}")
    m = np.isfinite(D) & np.isfinite(N)
    fig, ax = plt.subplots(figsize=(3.54, 3.1), gridspec_kw={"left": 0.16, "right": 0.97, "top": 0.9, "bottom": 0.15})
    rng = np.random.default_rng(0)
    ax.scatter(N[m] + rng.uniform(-0.18, 0.18, m.sum()), D[m], s=16, color=PAC, edgecolor="white", lw=0.7, zorder=3)
    niveis = np.unique(N[m])
    ax.plot(niveis, [np.median(D[m][N[m] == v]) for v in niveis], color=TINTA, lw=1.4, zorder=4, label="Median at each score")
    ax.set_xlabel("SANS, sum of the five global ratings")
    ax.set_ylabel("Mean duration of class D (ms)")
    ax.set_title(f"First-episode psychosis (n = {int(m.sum())}): ρ = {sn(r)}, {fmt_p(p)}", loc="left", color=TINTA, fontsize=8.5)
    ax.legend(frameon=False, loc="upper right")
    ax.set_xticks(range(0, 21, 5))
    estilo(ax, grade="both")
    salvar(fig, "FigureS2")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--so", nargs="*", default=None, help="quais figuras (1 2 3 S1 S2 S3 S4); padrão: todas")
    a.add_argument("--raiz", default=str(ROOT), help="pasta com database_novas/pittsburgh/*/phenotype (Figura S2)")
    args = a.parse_args()
    todas = {"1": figura1, "2": figura2, "3": figura3, "S1": figura_s1,
             "S2": lambda: figura_s2(Path(args.raiz)), "S3": figura_s3, "S4": figura_s4}
    for k in (args.so or list(todas)):
        todas[k]()


if __name__ == "__main__":
    main()
