"""Figuras 1 a 3 do manuscrito na estrutura do projeto da Karin (30/11): três figuras compostas.

    python -m scripts.figuras_karin            # todas
    python -m scripts.figuras_karin --so 2     # só uma

Mesmo layout de painéis das figuras do projeto dela, mas tudo desenhado a partir dos resultados gravados
em runs/ (nenhum valor digitado à mão e nenhuma imagem pronta). Para o ASEEG, classificação e saliência
vêm da análise com templates estimados só no treino de cada fold (runs/_microestados_aninhado/); Varsóvia,
Pittsburgh e a tarefa vêm das análises com templates de todos os participantes. Grava em
runs/_artigo_karin/ (PNG e TIFF a 300 dpi, e PDF).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

from scripts import figuras_artigo as F
from scripts.figuras_artigo import (ANINHADO, COR_MAPA, CTL, GRADE, PAC, ROOT, SUAVE, TINTA, W, cmaps, d_cohen, deltas_aseeg,
                                    desenhar_matriz, estilo, fdr, fmt_p, letra, matriz_aninhada, matriz_cruzamento, media_ic, sn, topo)

SAIDA = ROOT / "runs" / "_artigo_karin"


def titulo_painel(fig, x: float, y: float, l: str, t: str) -> None:
    letra(fig, x, y, l)
    fig.text(x + 0.032, y - 0.004, t, fontsize=9.5, fontweight="bold", color=TINTA, ha="left", va="top")


def delta_tabela_s3() -> dict[str, list[tuple[float, float]]]:
    """'Network minus any state (p)' da Tabela S3 (primeira análise) para Varsóvia e Pittsburgh: A, B, C, D, janelas."""
    md = (ROOT / "runs" / "_artigo" / "supplementary_tables.md").read_text(encoding="utf-8")
    s3 = md[md.index("## Table S3"):md.index("## Table S4")]
    out = {}
    for chave, nome in (("Warsaw", "**Warsaw, eyes closed**"), ("Pittsburgh", "**Pittsburgh, eyes open**")):
        bloco = s3[s3.index(nome):].split("\n\n")[1]
        v = {}
        for l in bloco.split("\n")[2:]:
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            m = re.match(r"([+−-]?\d\.\d+) \((\d\.\d+)\)", c[3])
            if m:
                v[c[0]] = (float(m.group(1).replace("−", "-")), float(m.group(2)))
        out[chave] = [v[k] for k in ("Class A", "Class B", "Class C", "Class D", "Contiguous windows")]
    return out


# ---------------------------------------------------------------------------------------- Figura 1
def figura1():
    plt = F._plt()
    from src.microestados import CANAIS_19, xy
    DIV, _ = cmaps()
    M = np.load(ROOT / "runs" / "_microestados_aseeg" / "mapas.npz")["modelos"]
    P = xy(CANAIS_19)
    D, y, suj = deltas_aseeg()
    an = np.load(ANINHADO)
    J = json.loads((ROOT / "runs" / "_microestados_aninhado" / "resumo.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(W, 8.75))
    # A: templates
    titulo_painel(fig, 0.008, 0.995, "A", "Resting-state microstate topographies (ASEEG)")
    sub = fig.add_gridspec(1, 4, left=0.2, right=0.74, top=0.945, bottom=0.805, wspace=0.08)
    for j, c in enumerate("ABCD"):
        ax = fig.add_subplot(sub[0, j])
        cs = topo(ax, M[j] / np.abs(M[j]).max(), P, DIV, vlim=(-1, 1))
        ax.set_title(f"Class {c}", fontsize=9, color=TINTA, pad=2)
    cax = fig.add_axes([0.775, 0.825, 0.011, 0.1])
    cb = fig.colorbar(cs, cax=cax, ticks=[-1, 0, 1]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7); cb.set_label("Normalized\npotential", fontsize=7, color=TINTA)

    # B: d e q dos 12 parâmetros
    titulo_painel(fig, 0.008, 0.775, "B", "EC-to-EO reactivity: group differences")
    ax = fig.add_axes([0.19, 0.455, 0.2, 0.275])
    ordem = [(c, m) for c in "ABCD" for m in ("cobertura", "ocorrencia", "duracao")]
    nome = {"cobertura": "Coverage", "ocorrencia": "Occurrence", "duracao": "Duration"}
    chaves = list(D)
    p = {k: stats.ttest_ind(D[k][y == 1], D[k][y == 0]).pvalue for k in chaves}
    q = dict(zip(chaves, fdr([p[k] for k in chaves])))
    pre = {"cobertura_B", "ocorrencia_B", "duracao_A"}
    print("Figura 1B (d; q):")
    for i, (c, m) in enumerate(ordem):
        k = f"{m}_{c}"
        d = d_cohen(D[k][y == 1], D[k][y == 0])
        sig = q[k] < 0.05
        ax.scatter([d], [i], s=30, zorder=3, lw=1.1, edgecolor=TINTA if (sig and k in pre) else SUAVE,
                   color=TINTA if (sig and k in pre) else (SUAVE if sig else "white"))
        peso = "bold" if sig else "normal"
        ax.text(1.24, i, sn(d), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=TINTA, fontweight=peso)
        ax.text(1.5, i, f"{q[k]:.3f}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=TINTA, fontweight=peso)
        print(f"   {c} {nome[m]:10s} {d:+.2f}  {q[k]:.3f}")
    ax.text(1.24, -0.95, "d", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=SUAVE, style="italic")
    ax.text(1.5, -0.95, "q", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=SUAVE, style="italic")
    for i in (2.5, 5.5, 8.5):
        ax.axhline(i, color=GRADE, lw=0.6)
    ax.axvline(0, color=SUAVE, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(12)); ax.set_yticklabels([f"{c}  {nome[m]}" for c, m in ordem])
    ax.set_ylim(11.6, -0.6); ax.set_xlim(-1.0, 1.0); ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("Cohen's d (patients − controls)")
    estilo(ax, grade=None); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    for (rot, cheio, borda) in (("Pre-specified, q < 0.05", TINTA, TINTA), ("Additional, q < 0.05", SUAVE, SUAVE), ("q ≥ 0.05", "white", SUAVE)):
        ax.scatter([], [], s=30, color=cheio, edgecolor=borda, lw=1.1, label=rot)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.62, -0.17), ncol=3, handletextpad=0.1, columnspacing=0.9, borderaxespad=0)

    # C: AUC por entrada (templates por fold)
    titulo_painel(fig, 0.535, 0.775, "C", "Classification across input representations")
    a1 = fig.add_axes([0.6, 0.455, 0.385, 0.265])
    rot = {"EC": "Eyes\nclosed", "EO": "Eyes\nopen", "REAT": "Reactivity\n(open − closed)", "ECEO": "Both\nconcatenated"}
    rng = np.random.default_rng(0)
    print("Figura 1C (AUC por fold, média ± DP):")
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
    a1.set_xticks(range(4)); a1.set_xticklabels([rot[c] for c in ("EC", "EO", "REAT", "ECEO")], fontsize=7)
    a1.set_ylim(0.36, 1.09); a1.set_xlim(-0.55, 3.55); a1.set_yticks(np.arange(0.4, 1.01, 0.1))
    a1.set_ylabel("AUC per cross-validation fold")
    a1.legend(frameon=False, loc="lower left", handletextpad=0.3, borderaxespad=0.2, ncol=1)
    estilo(a1); a1.tick_params(axis="x", length=0)

    # D: ΔAUC por classe contra 'qualquer estado'
    titulo_painel(fig, 0.008, 0.36, "D", "Microstate-specific change in AUC")
    ax = fig.add_axes([0.16, 0.065, 0.29, 0.25])
    s3 = delta_tabela_s3()
    col = {}
    for cond in ("EC", "EO"):
        t4 = J["tabela4"][cond]
        col[f"ASEEG\n{cond}"] = [t4[k]["menos_qualquer"] for k in ("A", "B", "C", "D", "janela")]
    col["Warsaw\nEC"] = s3["Warsaw"]; col["Pittsburgh\nEO"] = s3["Pittsburgh"]
    Z = np.array([[v[0] for v in col[c]] for c in col]).T
    Pv = np.array([[v[1] for v in col[c]] for c in col]).T
    print("Figura 1D (ΔAUC da rede contra 'qualquer estado', pareado por fold; menor p):", np.round(Z, 3).tolist(), round(float(Pv.min()), 3))
    im = ax.imshow(Z, cmap=DIV, vmin=-0.08, vmax=0.08, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, sn(Z[i, j], 3), ha="center", va="center", fontsize=7.5, color=TINTA)
    ax.set_xticks(range(4)); ax.set_xticklabels(list(col))
    ax.set_yticks(range(5)); ax.set_yticklabels(["Class A", "Class B", "Class C", "Class D", "Contiguous"])
    ax.tick_params(length=0, colors=TINTA)
    for s in ax.spines.values():
        s.set_visible(False)
    cax = fig.add_axes([0.462, 0.09, 0.011, 0.2])
    cb = fig.colorbar(im, cax=cax, ticks=[-0.08, 0, 0.08]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7); cb.set_label("ΔAUC vs any state", fontsize=7, color=TINTA)

    # E: escore de reatividade × Δ ocorrência de B
    titulo_painel(fig, 0.535, 0.36, "E", "Reactivity score and class B occurrence")
    a2 = fig.add_axes([0.63, 0.085, 0.33, 0.23])
    e, yy, s_e = an["escore"], an["y"].astype(int), [str(s) for s in an["sujeito"]]
    idx = [suj.index(s) for s in s_e]
    assert np.array_equal(y[idx], yy), "grupos não batem"
    d = D["ocorrencia_B"][idx]
    for g, cor in ((0, CTL), (1, PAC)):
        a2.scatter(d[yy == g], e[yy == g], s=15, color=cor, edgecolor="white", lw=0.6, zorder=3)
    r = {n_: stats.spearmanr(e[m], d[m]) for n_, m in (("All", np.ones(len(e), bool)), ("Controls", yy == 0), ("Patients", yy == 1))}
    print("Figura 1E:", {k: (round(v[0], 2), round(v[1], 5)) for k, v in r.items()})
    y0 = 0.97
    for n_, cor in (("All", TINTA), ("Controls", CTL), ("Patients", PAC)):
        a2.scatter([0.56], [y0 - 0.014], s=15, color=cor, edgecolor="white", lw=0.6, transform=a2.transAxes, clip_on=False,
                   zorder=5, alpha=0 if n_ == "All" else 1)
        a2.text(0.60, y0, f"{n_}: ρ = {sn(r[n_][0])}", transform=a2.transAxes, ha="left", va="top", fontsize=7.5, color=TINTA)
        y0 -= 0.075
    a2.set_xlabel("Change in class B occurrence\non eye opening (per second)")
    a2.set_ylabel("Reactivity score (out-of-sample logit)")
    estilo(a2, grade="both")
    salvar(fig, "Figure1")


# ---------------------------------------------------------------------------------------- Figura 2
def figura2():
    plt = F._plt()
    from src.microestados import CANAIS_19, xy
    DIV, SEQ = cmaps()
    P = xy(CANAIS_19)
    an = np.load(ANINHADO)
    M = an["Tm"]
    res = {tipo: matriz_aninhada(an, "EC", tipo) for tipo in ("aleatorio", "treinado")}

    fig = plt.figure(figsize=(W, 8.3))
    titulo_painel(fig, 0.008, 0.995, "A", "Microstate templates and saliency profiles (ASEEG, eyes closed)")
    cima = fig.add_gridspec(3, 4, left=0.24, right=0.86, top=0.94, bottom=0.5, hspace=0.12, wspace=0.05)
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
    cax = fig.add_axes([0.885, 0.63, 0.011, 0.18])
    cb = fig.colorbar(cs, cax=cax, ticks=[0, 1]); cb.outline.set_visible(False)
    cb.ax.set_yticklabels(["min", "max"]); cb.ax.tick_params(length=0, labelsize=7)
    cb.set_label("Scaled within each map", fontsize=7, color=TINTA)

    titulo_painel(fig, 0.008, 0.455, "B", "Correlation between saliency profiles and templates")
    baixo = fig.add_gridspec(1, 2, left=0.1, right=0.575, top=0.375, bottom=0.095, wspace=0.42)
    print("Figura 2B (ASEEG, EC):")
    for j, (tipo, nome) in enumerate((("aleatorio", "Random weights"), ("treinado", "Trained network"))):
        R, diag, p, _ = res[tipo]
        print(f"   {tipo}: diagonal {diag:+.2f}, fora {(R.sum() - np.trace(R)) / 12:+.2f}, p = {p:.3f}")
        ax = fig.add_subplot(baixo[0, j])
        im = desenhar_matriz(ax, R, [f"Model {c}" for c in "ABCD"] if j == 0 else ["", "", "", ""], list("ABCD"),
                             f"{nome}\ndiagonal mean {sn(diag)}, {fmt_p(p)}", DIV)
        ax.set_xlabel("Template of class")
    cax = fig.add_axes([0.1, 0.028, 0.2, 0.009])
    cb = fig.colorbar(im, cax=cax, ticks=[-0.9, 0, 0.9], orientation="horizontal"); cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7)
    fig.text(0.31, 0.032, "Pearson r", fontsize=7, color=TINTA, va="center")

    # C: média da diagonal por base e condição
    titulo_painel(fig, 0.635, 0.455, "C", "Across cohorts and conditions")
    ax = fig.add_axes([0.76, 0.095, 0.215, 0.275])
    r = ROOT / "runs"
    bases = [("ASEEG EC", None, None, "EC"), ("ASEEG EO", None, None, "EO"),
             ("Warsaw EC", np.load(r / "_microestados_gat_olejarczyk" / "saliencia.npz"), np.load(r / "_microestados_olejarczyk_v3" / "mapas.npz")["modelos"], "EC"),
             ("Pittsburgh EO", np.load(r / "_microestados_gat_pittsburgh" / "saliencia.npz"), np.load(r / "_microestados_pittsburgh" / "mapas.npz")["modelos"], "EO")]
    print("Figura 2C (média da diagonal; p):")
    for i, (nome, sal, mapas, cond) in enumerate(bases):
        v = {}
        for tipo in ("aleatorio", "treinado"):
            _, diag, p, _ = matriz_aninhada(an, cond, tipo) if sal is None else matriz_cruzamento(sal, mapas, cond, list("ABCD"), tipo)
            v[tipo] = (diag, p)
        print(f"   {nome}: aleatório {v['aleatorio'][0]:+.2f} (p = {v['aleatorio'][1]:.3f}), treinado {v['treinado'][0]:+.2f} (p = {v['treinado'][1]:.3f})")
        ax.plot([v["treinado"][0], v["aleatorio"][0]], [i, i], color=GRADE, lw=1.6, zorder=1, solid_capstyle="round")
        ax.scatter([v["aleatorio"][0]], [i], s=34, color=TINTA, edgecolor=TINTA, lw=1.1, zorder=3, label="Random weights" if i == 0 else None)
        ax.scatter([v["treinado"][0]], [i], s=34, marker="s", color="white", edgecolor=TINTA, lw=1.1, zorder=3, label="Trained network" if i == 0 else None)
        ax.text(v["aleatorio"][0], i - 0.24, sn(v["aleatorio"][0]) + ("*" if v["aleatorio"][1] < 0.05 else ""), ha="center", va="bottom", fontsize=7.5, color=TINTA)
        ax.text(v["treinado"][0], i - 0.24, sn(v["treinado"][0]) + ("*" if v["treinado"][1] < 0.05 else ""), ha="center", va="bottom", fontsize=7.5, color=TINTA)
    ax.axvline(0, color=SUAVE, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.set_yticks(range(4)); ax.set_yticklabels([b[0] for b in bases])
    ax.set_ylim(3.5, -0.75); ax.set_xlim(-0.4, 0.8); ax.set_xticks([-0.4, 0, 0.4, 0.8])
    ax.set_xlabel("Mean diagonal correlation")
    estilo(ax, grade="x"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.55, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    salvar(fig, "Figure2")


# ---------------------------------------------------------------------------------------- Figura 3
def figura3():
    plt = F._plt()
    from scripts.erp_microestados import segmentos, xy as xy_erp
    DIV, _ = cmaps()
    z = np.load(ROOT / "runs" / "_erp_microestados" / "mapas.npz")
    M, canais, nomes, tj, lab, gfp = z["modelos"], [str(c) for c in z["canais"]], [str(n) for n in z["nomes"]], z["tempos"], z["rotulos_ga"], z["gfp_ga"]
    P = xy_erp(canais)
    papel = {"M1": "motor preparation", "M2": "N1", "M3": "no tone", "M4": "press", "M5": "P2"}

    fig = plt.figure(figsize=(W, 7.6))
    titulo_painel(fig, 0.008, 0.995, "A", "Task microstate topographies")
    cima = fig.add_gridspec(1, 5, left=0.03, right=0.53, top=0.925, bottom=0.79, wspace=0.05)
    for m in range(len(M)):
        ax = fig.add_subplot(cima[0, m])
        cs = topo(ax, M[m] / np.abs(M[m]).max(), P, DIV, vlim=(-1, 1), pontos=1.5)
        ax.set_title(f"{nomes[m]}\n{papel[nomes[m]].replace('motor preparation', 'motor prep.')}", fontsize=7.5, color=TINTA, pad=2)
        ax.plot([-0.8, 0.8], [-1.22, -1.22], color=COR_MAPA[nomes[m]], lw=4, solid_capstyle="butt", clip_on=False)
    cax = fig.add_axes([0.545, 0.81, 0.009, 0.1])
    cb = fig.colorbar(cs, cax=cax, ticks=[-1, 0, 1]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=6.5)

    titulo_painel(fig, 0.008, 0.715, "B", "Global field power and dominant microstates")
    esq = fig.add_gridspec(3, 1, left=0.075, right=0.55, top=0.645, bottom=0.075, hspace=0.42)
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
    titulo_painel(fig, 0.615, 0.995, "C", "Theta wPLI: press + tone\nminus tone only")
    con = V[:, 0, :] - V[:, 1, :]
    ax = fig.add_axes([0.71, 0.775, 0.275, 0.135])
    rng = np.random.default_rng(0)
    for j, e in enumerate(est):
        for gg, cor, dx in ((0, CTL, -0.2), (1, PAC, 0.2)):
            v = con[g == gg, j]
            ax.scatter(j + dx + rng.uniform(-0.08, 0.08, len(v)), v, s=4, color=cor, alpha=0.38, lw=0, zorder=2)
            media_ic(ax, j + dx, v, cor, s=22)
    ax.axhline(0, color=TINTA, lw=0.7, zorder=1)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.1 * (hi - lo))
    ax.text(est.index("M1"), hi + 0.02 * (hi - lo), "*", ha="center", va="center", fontsize=13, color=TINTA)
    ax.set_xticks(range(len(est))); ax.set_xticklabels([f"{e}\n{papel[e].replace('motor preparation', 'motor prep.')}" for e in est])
    ax.set_xlim(-0.55, len(est) - 0.45)
    ax.set_ylabel("Δ theta wPLI")
    for gg, cor, nome in ((0, CTL, "Controls"), (1, PAC, "Patients")):
        ax.scatter([], [], s=22, color=cor, edgecolor="white", lw=0.9, label=f"{nome} (n = {int((g == gg).sum())})")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.02, 1.0), ncol=1, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
    estilo(ax); ax.tick_params(axis="x", length=0)

    # D: d dos oito contrastes (os testes da Tabela S11)
    titulo_painel(fig, 0.615, 0.715, "D", "Group differences in theta\nconnectivity (eight contrasts)")
    ax = fig.add_axes([0.79, 0.075, 0.105, 0.545])
    linhas = [(e, c2) for e in ("M1", "M4", "M2", "M5") for c2 in (1, 2)]
    ds, ps, ics = [], [], []
    for e, c2 in linhas:
        j = est.index(e)
        v = V[:, 0, j] - V[:, c2, j]
        a, b = v[g == 1], v[g == 0]
        d = d_cohen(a, b); ds.append(d); ps.append(stats.ttest_ind(a, b).pvalue)
        ics.append(1.96 * np.sqrt((len(a) + len(b)) / (len(a) * len(b)) + d ** 2 / (2 * (len(a) + len(b)))))
    qs = fdr(ps)
    print("Figura 3D (d; p; q):")
    for i, ((e, c2), d, p, q_, h) in enumerate(zip(linhas, ds, ps, qs, ics)):
        print(f"   {e} 1 − {c2 + 1}: d {d:+.2f}, p {p:.3f}, q {q_:.3f}")
        sig = q_ < 0.05
        ax.plot([d - h, d + h], [i, i], color=TINTA if sig else SUAVE, lw=1.3, solid_capstyle="round", zorder=2)
        ax.scatter([d], [i], s=30, color=TINTA if sig else "white", edgecolor=TINTA if sig else SUAVE, lw=1.1, zorder=3)
        peso = "bold" if sig else "normal"
        ax.text(1.42, i, sn(d), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=TINTA, fontweight=peso)
        ax.text(1.92, i, f"{q_:.3f}" + ("*" if sig else ""), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=TINTA, fontweight=peso)
    ax.text(1.42, -0.85, "d", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=SUAVE, style="italic")
    ax.text(1.92, -0.85, "q", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=SUAVE, style="italic")
    for i in (1.5, 3.5, 5.5):
        ax.axhline(i, color=GRADE, lw=0.6)
    ax.axvline(0, color=SUAVE, lw=0.8, ls=(0, (4, 3)), zorder=1)
    nomes_c = {1: "tone only", 2: "press only"}
    ax.set_yticks(range(8)); ax.set_yticklabels([f"{e} {papel[e].replace('motor preparation', 'motor prep.')},\nminus {nomes_c[c2]}" for e, c2 in linhas], fontsize=7)
    ax.set_ylim(7.6, -0.6); ax.set_xlim(-1.3, 0.5); ax.set_xticks([-1, -0.5, 0, 0.5]); ax.set_xticklabels(["−1", "", "0", ""])
    ax.set_xlabel("Cohen's d\n(patients − controls)")
    estilo(ax, grade=None); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    salvar(fig, "Figure3")


def salvar(fig, nome: str) -> None:
    import matplotlib.pyplot as plt
    SAIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA / f"{nome}.png", dpi=300, facecolor="white")
    fig.savefig(SAIDA / f"{nome}.tiff", dpi=300, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(SAIDA / f"{nome}.pdf", facecolor="white")
    plt.close(fig)
    print(f"[figura] {SAIDA / (nome + '.png')}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--so", nargs="*", default=None, help="quais figuras (1 2 3); padrão: todas")
    args = a.parse_args()
    todas = {"1": figura1, "2": figura2, "3": figura3}
    for k in (args.so or list(todas)):
        todas[k]()


if __name__ == "__main__":
    main()
