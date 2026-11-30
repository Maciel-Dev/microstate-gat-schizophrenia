"""Caminho C × A: microestados nos potenciais evocados do paradigma botão-tom, grafo por
microestado e cruzamento com a saliência da GAT.

    python -m scripts.erp_microestados --etapa segmentar
    python -m scripts.erp_microestados --etapa grafos
    python -m scripts.microestados_gat --grafos data_processed/erp_grafos_microestados.npz \
        --mapas runs/_erp_microestados/mapas.npz --condicoes C1 --configs <lista impressa pela etapa grafos> \
        --saida runs/_erp_microestados_gat
    python -m scripts.erp_microestados --etapa resumir

Plano fixado antes de rodar (doc, 24/11 20h). Base: 81 sujeitos (32 controles, 49 pacientes),
épocas de −1 a +1 s a 128 Hz em 23 eletrodos (`data_processed/erp_archive_epochs`, de
`scripts.botao_tom`). Condições: 1 aperta o botão e ouve o tom; 2 ouve o tom; 3 aperta, sem tom.

Segmentação: potencial médio por sujeito e condição (passa-baixa de 20 Hz, linha de base de −600
a −500 ms, referência média); k-means COM polaridade (em potenciais evocados o sinal do mapa
importa) sobre as médias gerais das três condições, com peso igual por grupo, de −400 a +400 ms.
k = menor valor entre 3 e 10 a partir do qual um mapa a mais acrescenta menos de 2 pontos de GEV.
Segmentos de pelo menos 3 amostras (23 ms).

E1  o mapa dominante na janela do N1 do tom passivo perde força quando o tom é autogerado
    (condição 1 − 3), e essa supressão é menor nos pacientes. Força = projeção do potencial do
    sujeito no mapa, média na janela do mapa.
E2  grafo por microestado na condição 1: 16 sacos de 40 trials por sujeito; arestas = PLV e wPLI
    em teta, alfa e beta; nós = amplitude evocada e log da potência por banda; tudo calculado só
    nas amostras em que a média geral da condição 1 está naquele microestado. Controles: janela
    de base (−700 a −450 ms) e a janela inteira (−400 a +400 ms). Previsão: o estado de preparo
    motor classifica melhor que a janela de base.
E3  cruzamento saliência × |mapa| com permutação e com o controle de pesos aleatórios.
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
from scripts.microestados_aseeg import fdr  # noqa: E402
from src.data.erp import epoch_times_ms  # noqa: E402
from src.data.erp_conn import BANDS, morlet  # noqa: E402
from src.microestados import POSICOES  # noqa: E402

POS = dict(POSICOES) | {"FCz": (18, 0), "CPz": (18, 180), "FC3": (40, -62), "FC4": (40, 62),
                         "CP3": (40, -118), "CP4": (40, 118)}
JANELA_MS = (-400.0, 400.0)
BASE_ERP_MS = (-600.0, -500.0)
BASE_GRAFO_MS = (-700.0, -450.0)
K_TRIALS, N_SACOS = 40, 16
COND_NOME = {1: "aperto + tom", 2: "só tom", 3: "só aperto", 13: "1 − 3 (tom autogerado)"}


def xy(canais) -> np.ndarray:
    p = np.radians([POS[c][0] for c in canais]); a = np.radians([POS[c][1] for c in canais])
    return np.column_stack([np.sin(p) * np.sin(a), np.sin(p) * np.cos(a)])


def demografia(raiz: Path) -> dict[int, dict]:
    out = {}
    with open(raiz / "healthy" / "archive" / "demographic.csv", encoding="utf-8") as fh:
        for l in csv.DictReader(fh, skipinitialspace=True):
            out[int(l["subject"])] = {"grupo": int(l["group"]), "sexo": l["gender"].strip(), "idade": float(l["age"])}
    return out


def carregar(raiz: Path):
    """→ sujeitos (lista), y, lista de (X (n, C, T) float32 µV, cond (n,)), canais."""
    d = raiz / "data_processed" / "erp_archive_epochs"
    demo = demografia(raiz)
    suj = sorted(int(f.stem) for f in d.glob("*.npz"))
    dados, canais = [], None
    for s in suj:
        z = np.load(d / f"{s}.npz")
        dados.append((z["X"].astype(np.float32), z["cond"].astype(int)))
        canais = [str(c) for c in z["channels"]]
    return suj, np.array([demo[s]["grupo"] for s in suj]), dados, canais, demo


def erps(X: np.ndarray, cond: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(4, C, T): condições 1, 2, 3 e 1 − 3; 20 Hz, linha de base, referência média."""
    from scipy.signal import butter, sosfiltfilt
    m = np.stack([X[cond == c].astype(np.float64).mean(0) for c in (1, 2, 3)])
    sos = butter(4, 20.0 / (0.5 * 1000.0 / (t[1] - t[0])), btype="low", output="sos")
    m = sosfiltfilt(sos, m, axis=-1)
    m -= m[..., (t >= BASE_ERP_MS[0]) & (t < BASE_ERP_MS[1])].mean(-1, keepdims=True)
    m -= m.mean(1, keepdims=True)
    return np.concatenate([m, (m[0] - m[2])[None]])


# ---------------------------------------------------------------- segmentação
def kmeans_polaridade(X: np.ndarray, k: int, n_init: int = 100, max_iter: int = 300, rng=0):
    """X (n, C) com referência média, não normalizado. Mapas (k, C) de norma 1, rótulos e GEV.
    Como o k-means modificado de Pascual-Marqui, mas a atribuição usa a projeção COM sinal."""
    rng = np.random.default_rng(rng)
    var = np.sum(X ** 2)
    melhor = (None, None, -np.inf)
    for _ in range(n_init):
        M = X[rng.choice(len(X), k, replace=False)].copy()
        M /= np.linalg.norm(M, axis=1, keepdims=True)
        ant = -np.inf
        for _ in range(max_iter):
            lab = np.argmax(X @ M.T, 1)
            for j in range(k):
                Xj = X[lab == j]
                if len(Xj) == 0:
                    M[j] = X[rng.integers(len(X))]; M[j] /= np.linalg.norm(M[j]); continue
                v = np.linalg.eigh(Xj.T @ Xj)[1][:, -1]
                M[j] = v if (Xj @ v).sum() >= 0 else -v
            gev = np.sum(np.clip(np.max(X @ M.T, 1), 0, None) ** 2) / var
            if gev - ant < 1e-7:
                break
            ant = gev
        if gev > melhor[2]:
            melhor = (M.copy(), np.argmax(X @ M.T, 1), gev)
    return melhor


def rotular(x: np.ndarray, M: np.ndarray, min_amostras: int = 3) -> np.ndarray:
    """x (C, T) → rótulo por amostra (maior projeção com sinal), sem segmentos curtos: cada
    segmento menor que `min_amostras` vai para o vizinho cujo mapa projeta mais nele."""
    P = M @ x                                                  # (k, T)
    lab = np.argmax(P, 0)
    for _ in range(10 * len(lab)):
        troca = np.flatnonzero(np.diff(lab)) + 1
        ini, fim = np.r_[0, troca], np.r_[troca, len(lab)]
        curtos = np.flatnonzero((fim - ini) < min_amostras)
        if len(curtos) == 0 or len(ini) == 1:
            break
        j = curtos[np.argmin((fim - ini)[curtos])]
        viz = [lab[ini[j] - 1]] if j > 0 else []
        viz += [lab[fim[j]]] if j < len(ini) - 1 else []
        lab[ini[j]:fim[j]] = max(viz, key=lambda m: P[m, ini[j]:fim[j]].mean())
    return lab


def segmentos(lab: np.ndarray, t: np.ndarray) -> list[tuple[int, float, float]]:
    troca = np.flatnonzero(np.diff(lab)) + 1
    ini, fim = np.r_[0, troca], np.r_[troca, len(lab)]
    passo = t[1] - t[0]
    return [(int(lab[a]), float(t[a]), float(t[b - 1] + passo)) for a, b in zip(ini, fim)]


def cohen_d(a, b):
    return (b.mean() - a.mean()) / np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))


def segmentar(args):
    raiz, out = Path(args.raiz), ROOT / "runs" / "_erp_microestados"
    out.mkdir(parents=True, exist_ok=True)
    R = []
    pr = lambda s="": (print(s), R.append(s))
    suj, y, dados, canais, demo = carregar(raiz)
    t = epoch_times_ms()
    jan = (t >= JANELA_MS[0]) & (t < JANELA_MS[1])
    tj = t[jan]
    E = np.stack([erps(X, c, t) for X, c in dados])            # (S, 4, C, T)
    GA = 0.5 * E[y == 0].mean(0) + 0.5 * E[y == 1].mean(0)     # peso igual por grupo
    Xk = np.concatenate([GA[c][:, jan].T for c in range(3)])   # (3·T_j, C)

    pr("# Microestados nos potenciais evocados (botão-tom)\n")
    pr(f"{len(suj)} sujeitos ({int((y == 0).sum())} controles, {int((y == 1).sum())} pacientes), {len(canais)} eletrodos, "
       f"janela de {JANELA_MS[0]:.0f} a {JANELA_MS[1]:.0f} ms em relação ao aperto/tom.\n")
    gevs = {}
    for k in range(3, 11):
        gevs[k] = kmeans_polaridade(Xk, k, rng=k)
    pr("GEV por número de mapas: " + ", ".join(f"k = {k}: {gevs[k][2]:.1%}" for k in gevs) + ".")
    k = next((k for k in range(3, 10) if gevs[k + 1][2] - gevs[k][2] < 0.02), 10)
    M = gevs[k][0]
    pr(f"Regra fixada (menor k a partir do qual um mapa a mais acrescenta menos de 2 pontos): **k = {k}**.\n")

    lab_ga = np.stack([rotular(GA[c][:, jan], M) for c in range(4)])       # (4, T_j)
    # ordena os mapas pelo instante médio em que aparecem nas três condições
    centro = [np.mean(np.concatenate([tj[lab_ga[c] == m] for c in range(3)])) if any((lab_ga[c] == m).any() for c in range(3))
              else np.inf for m in range(k)]
    ordem = np.argsort(centro)
    M = M[ordem]
    inv = np.argsort(ordem)
    lab_ga = inv[lab_ga]
    nomes = [f"M{i + 1}" for i in range(k)]
    gfp = GA[:, :, jan].std(1)

    pr("## Sequência nas médias gerais\n")
    for c, cod in enumerate((1, 2, 3, 13)):
        pr(f"- **{COND_NOME[cod]}:** " + "; ".join(f"{nomes[m]} {a:.0f} a {b:.0f} ms" for m, a, b in segmentos(lab_ga[c], tj)))
    pr("")
    gev_c = [np.sum(np.clip(np.max(M @ GA[c][:, jan], 0), 0, None) ** 2) / np.sum(GA[c][:, jan] ** 2) for c in range(3)]
    pr("GEV das médias gerais com os mapas finais: " + ", ".join(f"{COND_NOME[c]} {g:.0%}" for c, g in zip((1, 2, 3), gev_c)) + ".\n")

    # ---- E1: supressão do mapa do N1
    n1win = (tj >= 70) & (tj < 130)
    m_n1 = int(np.bincount(lab_ga[1][n1win], minlength=k).argmax())
    seg_n1 = [s for s in segmentos(lab_ga[1], tj) if s[0] == m_n1 and s[1] < 130 and s[2] > 70]
    a_n1, b_n1 = seg_n1[0][1], seg_n1[-1][2]
    w_n1 = (tj >= a_n1) & (tj < b_n1)
    forca = lambda c, m, w: np.einsum("sct,c->st", E[:, c][:, :, jan], M[m])[:, w].mean(1)
    f2, f13 = forca(1, m_n1, w_n1), forca(3, m_n1, w_n1)
    sup = f2 - f13
    pr("## E1: supressão do estado do N1\n")
    pr(f"Mapa do N1 = {nomes[m_n1]} (dominante de 70 a 130 ms no tom passivo; janela do segmento: {a_n1:.0f} a {b_n1:.0f} ms). "
       "Força = projeção do potencial no mapa (µV), média na janela.\n")
    pr("| grupo | tom passivo | tom autogerado (1 − 3) | supressão | supressão > 0 (p) |")
    pr("|---|---|---|---|---|")
    for g, nome in ((0, "controles"), (1, "pacientes")):
        pr(f"| {nome} | {f2[y == g].mean():.2f} ± {f2[y == g].std(ddof=1):.2f} | {f13[y == g].mean():.2f} ± {f13[y == g].std(ddof=1):.2f} | "
           f"{sup[y == g].mean():.2f} ± {sup[y == g].std(ddof=1):.2f} | {stats.ttest_1samp(sup[y == g], 0).pvalue:.4f} |")
    tt = stats.ttest_ind(sup[y == 1], sup[y == 0])
    pr(f"\n**Supressão, pacientes − controles: d = {cohen_d(sup[y == 0], sup[y == 1]):+.2f}, t = {tt.statistic:.2f}, p = {tt.pvalue:.4f}.**")
    idade = np.array([demo[s]["idade"] for s in suj]); masc = np.array([demo[s]["sexo"] == "M" for s in suj], float)
    Xd = np.column_stack([np.ones(len(y)), y, idade, masc])
    b = np.linalg.lstsq(Xd, sup, rcond=None)[0]
    res = sup - Xd @ b
    se = np.sqrt(res.var(ddof=4) * np.linalg.inv(Xd.T @ Xd)[1, 1])
    pr(f"Ajustado por idade e sexo: b = {b[1]:+.2f} µV, p = {2 * stats.t.sf(abs(b[1] / se), len(y) - 4):.4f}. "
       f"Tom passivo sozinho: d = {cohen_d(f2[y == 0], f2[y == 1]):+.2f} (p = {stats.ttest_ind(f2[y == 1], f2[y == 0]).pvalue:.4f}).\n")

    # ---- parâmetros por sujeito (exploratório)
    linhas = []
    for i, s in enumerate(suj):
        lin = {"sujeito": s, "grupo": int(y[i]), "idade": demo[s]["idade"], "sexo": demo[s]["sexo"],
               "forca_N1_passivo": f2[i], "forca_N1_autogerado": f13[i], "supressao_N1": sup[i]}
        for c, cod in enumerate((1, 2, 3)):
            x = E[i, c][:, jan]
            lab = rotular(x, M)
            proj = np.clip(np.max(M @ x, 0), 0, None)
            for m in range(k):
                lin[f"presenca_{nomes[m]}_c{cod}"] = 1000.0 * (lab == m).sum() / 128.0
                lin[f"gev_{nomes[m]}_c{cod}"] = float(np.sum(proj[lab == m] ** 2) / np.sum(x ** 2))
        linhas.append(lin)
    with open(out / "parametros.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)
    pr("## Exploratório: presença de cada mapa por sujeito (ms na janela), pacientes − controles\n")
    chaves = [f"presenca_{n}_c{cod}" for cod in (1, 2, 3) for n in nomes]
    ps, ds = [], []
    for kx in chaves:
        v = np.array([l[kx] for l in linhas])
        ps.append(stats.ttest_ind(v[y == 1], v[y == 0]).pvalue); ds.append(cohen_d(v[y == 0], v[y == 1]))
    q = fdr(ps)
    pr("| condição | " + " | ".join(nomes) + " |")
    pr("|---|" + "---|" * k)
    for ci, cod in enumerate((1, 2, 3)):
        pr(f"| {COND_NOME[cod]} | " + " | ".join(
            f"{ds[ci * k + m]:+.2f}" + ("*" if q[ci * k + m] < 0.05 else "") for m in range(k)) + " |")
    pr("\nd de Cohen; * = q < 0,05 (FDR sobre todas as células).\n")

    np.savez(out / "mapas.npz", modelos=M, canais=np.array(canais), nomes=np.array(nomes), tempos=tj,
             rotulos_ga=lab_ga, gfp_ga=gfp, mapa_n1=m_n1, janela_n1=np.array([a_n1, b_n1]), ga=GA[:, :, jan])
    figura_mapas(out, M, canais, nomes, tj, lab_ga, gfp, m_n1, f2, f13, y)
    (out / "resumo.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print(f"\n→ {out}")


CORES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8e5bd0", "#d6457a", "#4a9aa8", "#7a7a6a", "#b0572a", "#3c5fa8"]


def figura_mapas(out, M, canais, nomes, tj, lab_ga, gfp, m_n1, f2, f13, y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.microestados_figura import topo
    TINTA, SUAVE, GRADE, FUNDO = "#1f1f1e", "#6b6a66", "#d9d8d4", "#fcfcfb"
    k = len(M)
    P = xy(canais)
    fig = plt.figure(figsize=(max(11, 1.7 * k + 4.5), 7.6))
    gs = fig.add_gridspec(4, k + 3, height_ratios=[1.25, 1, 1, 1], hspace=0.55, wspace=0.3)
    for m in range(k):
        ax = fig.add_subplot(gs[0, m])
        topo(ax, M[m], P, titulo="")
        ax.set_title(nomes[m] + (" (N1)" if m == m_n1 else ""), fontsize=10, color=TINTA)
        ax.plot([-0.9, 0.9], [-1.22, -1.22], color=CORES[m], lw=5, solid_capstyle="butt", clip_on=False)
    for c, cod in enumerate((1, 2, 3)):
        ax = fig.add_subplot(gs[1 + c, :k])
        ax.plot(tj, gfp[c], color=TINTA, lw=1.6)
        for m, a, b in segmentos(lab_ga[c], tj):
            ax.axvspan(a, b, color=CORES[m], alpha=0.28, lw=0)
            if b - a >= 45:
                ax.text((a + b) / 2, gfp[:3].max() * 1.02, nomes[m], ha="center", va="bottom", fontsize=8, color=TINTA)
        ax.axvline(0, color=SUAVE, lw=1, ls=(0, (4, 3)))
        ax.set_ylim(0, gfp[:3].max() * 1.2); ax.set_xlim(tj[0], tj[-1])
        ax.set_ylabel("GFP (µV)", fontsize=8.5, color=SUAVE)
        ax.set_title(COND_NOME[cod], fontsize=9.5, color=TINTA, loc="left")
        if c == 2:
            ax.set_xlabel("Tempo em relação ao aperto / tom (ms)", fontsize=9, color=SUAVE)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(GRADE)
        ax.tick_params(colors=SUAVE, labelsize=8)
    ax = fig.add_subplot(gs[:, k + 1:])
    rng = np.random.default_rng(0)
    for g, cor, x0 in ((0, "#2a78d6", 0), (1, "#eb6834", 1)):
        for dx, v, marca in ((-0.17, f2[y == g], "o"), (0.17, f13[y == g], "s")):
            ax.scatter(x0 + dx + rng.uniform(-0.06, 0.06, len(v)), v, s=16, color=cor, marker=marca, edgecolor=FUNDO, lw=0.8, zorder=3)
            ax.plot([x0 + dx - 0.11, x0 + dx + 0.11], [v.mean()] * 2, color=TINTA, lw=2.2, zorder=4)
    ax.scatter([], [], s=16, color=SUAVE, marker="o", label="tom passivo")
    ax.scatter([], [], s=16, color=SUAVE, marker="s", label="tom autogerado (1 − 3)")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["controles", "pacientes"], fontsize=9, color=TINTA)
    ax.set_ylabel(f"Força do mapa {nomes[m_n1]} na janela do N1 (µV)", fontsize=9, color=SUAVE)
    ax.set_title("Supressão do estado do N1", fontsize=10, color=TINTA, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", color=GRADE, lw=0.6); ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(GRADE)
    ax.tick_params(colors=SUAVE, labelsize=8.5); ax.tick_params(axis="x", length=0)
    fig.savefig(out / "figura_mapas.png", dpi=180, facecolor=FUNDO, bbox_inches="tight")
    fig.savefig(out / "figura_mapas.pdf", facecolor=FUNDO, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- grafos por microestado
def grafos(args):
    raiz, out = Path(args.raiz), ROOT / "runs" / "_erp_microestados"
    mz = np.load(out / "mapas.npz")
    nomes, tj, lab1 = [str(n) for n in mz["nomes"]], mz["tempos"], mz["rotulos_ga"][0]
    suj, y, dados, canais, _ = carregar(raiz)
    t = epoch_times_ms()
    i0 = int(np.flatnonzero(np.isclose(t, tj[0]))[0])
    janelas = {nomes[m]: i0 + np.flatnonzero(lab1 == m) for m in range(len(nomes)) if (lab1 == m).sum() >= 3}
    janelas["base"] = np.flatnonzero((t >= BASE_GRAFO_MS[0]) & (t < BASE_GRAFO_MS[1]))
    janelas["tudo"] = np.flatnonzero((t >= JANELA_MS[0]) & (t < JANELA_MS[1]))
    print("janelas (amostras):", {k: len(v) for k, v in janelas.items()})
    C = len(canais)
    iu, ju = np.triu_indices(C, 1)
    base_erp = (t >= BASE_ERP_MS[0]) & (t < BASE_ERP_MS[1])
    nos = {k: [] for k in janelas}; ares = {k: [] for k in janelas}
    for i, (s, (X, cond)) in enumerate(zip(suj, dados)):
        x = X[cond == 1].astype(np.float32)                                  # (n, C, T)
        n = len(x)
        U = {k: np.empty((n, len(BANDS), len(iu)), np.complex64) for k in janelas}
        Sx = {k: np.empty((n, len(BANDS), len(iu)), np.complex64) for k in janelas}
        Pw = {k: np.empty((n, len(BANDS), C), np.float32) for k in janelas}
        for b, freqs in enumerate(BANDS.values()):
            for a in range(0, n, 48):
                z = morlet(x[a:a + 48], freqs)                              # (m, C, F, T)
                for k, idx in janelas.items():
                    zw = z[..., idx]
                    uw = zw / np.maximum(np.abs(zw), 1e-9)
                    norm = 1.0 / (zw.shape[-1] * zw.shape[-2])
                    U[k][a:a + 48, b] = np.einsum("nift,njft->nij", uw, uw.conj())[:, iu, ju] * norm
                    Sx[k][a:a + 48, b] = np.einsum("nift,njft->nij", zw, zw.conj())[:, iu, ju] * norm
                    Pw[k][a:a + 48, b] = (np.abs(zw) ** 2).mean((-1, -2))
        xr = x - x.mean(1, keepdims=True)                                    # referência média, como os mapas
        xr = xr - xr[..., base_erp].mean(-1, keepdims=True)
        rng = np.random.default_rng(1000 + s)
        sacos = [rng.choice(n, K_TRIALS, replace=False) for _ in range(N_SACOS)]
        for k, idx in janelas.items():
            amp = xr[..., idx].mean(-1)                                      # (n, C)
            N_, A_ = [], []
            for sc in sacos:
                plv = np.abs(U[k][sc].mean(0))                               # (B, E)
                im = Sx[k][sc].imag
                wpli = np.abs(im.mean(0)) / np.maximum(np.abs(im).mean(0), 1e-12)
                A_.append(np.concatenate([plv, wpli]).T)                     # (E, 6)
                N_.append(np.column_stack([amp[sc].mean(0), np.log(Pw[k][sc].mean(0)).T]))   # (C, 4)
            nos[k].append(np.stack(N_)); ares[k].append(np.stack(A_))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(suj)} sujeitos", flush=True)
    dados_out = {"sujeito": np.array([str(s) for s in suj]), "grupo": y, "condicao": np.array(["C1"] * len(suj)),
                 "canais": np.array(canais), "nomes_no": np.array(["amplitude", *(f"logpot_{b}" for b in BANDS)]),
                 "nomes_aresta": np.array([*(f"plv_{b}" for b in BANDS), *(f"wpli_{b}" for b in BANDS)])}
    for k in janelas:
        dados_out[f"nos_{k}"] = np.stack(nos[k]).astype(np.float32)
        dados_out[f"arestas_{k}"] = np.stack(ares[k]).astype(np.float32)
        dados_out[f"amostras_{k}"] = janelas[k]
    destino = Path(args.grafos)
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destino, **dados_out)
    print(f"{len(suj)} sujeitos, nós {dados_out['nos_tudo'].shape}, arestas {dados_out['arestas_tudo'].shape} → {destino}")
    print("configs:", ",".join(janelas))


# ---------------------------------------------------------------- E2b: teta por microestado, contrastes
def teta(args):
    """wPLI teta (janela do microestado − base, média das arestas, 200 sacos de 40 trials) por
    condição; contrastes 1 − 2 e 1 − 3 entre grupos. A mesma medida de `botao_tom_mecanismo`,
    com a janela de cada microestado da condição 1 no lugar da janela fixa."""
    raiz, out = Path(args.raiz), ROOT / "runs" / "_erp_microestados"
    mz = np.load(out / "mapas.npz")
    nomes, tj, lab1 = [str(n) for n in mz["nomes"]], mz["tempos"], mz["rotulos_ga"][0]
    suj, y, dados, canais, demo = carregar(raiz)
    t = epoch_times_ms()
    i0 = int(np.flatnonzero(np.isclose(t, tj[0]))[0])
    janelas = {nomes[m]: i0 + np.flatnonzero(lab1 == m) for m in range(len(nomes)) if (lab1 == m).sum() >= 3}
    base = np.flatnonzero((t >= BASE_GRAFO_MS[0]) & (t < BASE_GRAFO_MS[1]))
    C = len(canais)
    iu, ju = np.triu_indices(C, 1)
    V = np.zeros((len(suj), 3, len(janelas)))                               # sujeito × condição × estado
    for i, (s_, (X, cond)) in enumerate(zip(suj, dados)):
        rng = np.random.default_rng(2000 + s_)
        for ci, c in enumerate((1, 2, 3)):
            x = X[cond == c].astype(np.float32)
            n = len(x)
            im = {k: np.empty((n, len(iu)), np.float32) for k in (*janelas, "base")}
            for a in range(0, n, 48):
                z = morlet(x[a:a + 48], BANDS["theta"])
                for k, idx in (*janelas.items(), ("base", base)):
                    zw = z[..., idx]
                    im[k][a:a + 48] = (np.einsum("nift,njft->nij", zw, zw.conj())[:, iu, ju] / (zw.shape[-1] * zw.shape[-2])).imag
            acc = np.zeros(len(janelas))
            for _ in range(200):
                b = rng.choice(n, K_TRIALS, replace=n < K_TRIALS)
                w = {k: np.abs(v[b].mean(0)) / np.maximum(np.abs(v[b]).mean(0), 1e-12) for k, v in im.items()}
                acc += np.array([(w[k] - w["base"]).mean() for k in janelas])
            V[i, ci] = acc / 200
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(suj)} sujeitos", flush=True)
    np.savez(out / "teta_por_estado.npz", V=V, estados=np.array(list(janelas)), sujeito=np.array(suj), grupo=y)
    R = ["", "## E2b: conectividade teta por microestado, contrastes entre condições\n",
         "wPLI teta na janela do estado menos o da base (−700 a −450 ms), média das 253 arestas, 200 sacos de 40 trials. "
         "Contraste entre condições por sujeito; pacientes − controles. Mesmos dados do achado de ontem, com a janela "
         "de cada microestado no lugar da janela fixa de −250 a −50 ms.\n",
         "| estado | janela na condição 1 (ms) | contraste | controles | pacientes | d | p | q (FDR) |", "|---|---|---|---|---|---|---|---|"]
    linhas, ps = [], []
    for j, k in enumerate(janelas):
        jan = "; ".join(f"{a:.0f} a {b:.0f}" for m, a, b in segmentos(lab1, tj) if nomes[m] == k)
        for nome, v in (("1 − 2", V[:, 0, j] - V[:, 1, j]), ("1 − 3", V[:, 0, j] - V[:, 2, j])):
            a, b = v[y == 0], v[y == 1]
            p = stats.ttest_ind(b, a).pvalue
            ps.append(p); linhas.append((k, jan, nome, a.mean(), b.mean(), cohen_d(a, b), p))
    q = fdr(ps)
    for (k, jan, nome, ma, mb, d, p), qq in zip(linhas, q):
        R.append(f"| {k} | {jan} | {nome} | {ma:+.4f} | {mb:+.4f} | {d:+.2f} | {p:.4f} | {qq:.3f} |")
    R.append("")
    print("\n".join(R))
    (out / "teta_por_estado.md").write_text("\n".join(R) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- resumo da GAT e cruzamento
def cruzamento(sal: dict, mapas: np.ndarray, cond: str, cfgs: list[str], tipo: str, rng=0):
    """R[i, j] = r entre o perfil de saliência (nós + força das arestas) do modelo do microestado i
    e |mapa j|; média da diagonal e p por permutação das colunas."""
    C = mapas.shape[1]
    iu, ju = np.triu_indices(C, 1)
    k = len(cfgs)
    R = np.zeros((k, k))
    for i, c in enumerate(cfgs):
        no = np.nanmean(sal[f"{cond}__{c}__{tipo}"], 0)
        ar = np.nanmean(sal[f"{cond}__{c}__ar_{tipo}"], 0)
        forca = np.zeros(C); np.add.at(forca, iu, ar); np.add.at(forca, ju, ar)
        perfil = no / no.sum() + forca / forca.sum()
        R[i] = [stats.pearsonr(perfil, np.abs(mapas[j]))[0] for j in range(k)]
    diag = np.trace(R) / k
    if k <= 7:
        perms = list(itertools.permutations(range(k)))
    else:
        g = np.random.default_rng(rng); perms = [g.permutation(k) for _ in range(20000)]
    nul = np.array([np.mean([R[i, p[i]] for i in range(k)]) for p in perms])
    return R, diag, float(np.mean(nul >= diag - 1e-12)), len(perms)


def resumir(args):
    from scripts.microestados_gat import nb_ttest
    from scripts.microestados_reatividade import aucs, saliencia
    out = ROOT / "runs" / "_erp_microestados"
    R = (out / "resumo.md").read_text(encoding="utf-8").split("\n## E2")[0].rstrip("\n").split("\n")
    if (out / "teta_por_estado.md").exists():
        R += (out / "teta_por_estado.md").read_text(encoding="utf-8").rstrip("\n").split("\n")
    pr = lambda s="": (print(s), R.append(s))
    mz = np.load(out / "mapas.npz")
    M, nomes, tj, lab1 = mz["modelos"], [str(n) for n in mz["nomes"]], mz["tempos"], mz["rotulos_ga"][0]
    z = np.load(args.grafos)
    canais = [str(c) for c in z["canais"]]
    y = z["grupo"].astype(int); S = len(y)
    n_tr, n_te = S * 0.8, S * 0.2
    gat = ROOT / args.gat
    cfgs = [k[4:] for k in z.files if k.startswith("nos_")]
    estados = [c for c in cfgs if c in nomes]
    pr("\n## E2: GAT com um grafo por microestado (condição 1, aperto + tom)\n")
    pr(f"{S} sujeitos, {N_SACOS} sacos de {K_TRIALS} trials cada, 5 × 5-fold; AUC por fold (média ± DP); p pelo t corrigido "
       "de Nadeau e Bengio. A janela de cada estado são as amostras em que a média geral da condição 1 está nele.\n")
    pr("| grafo | janela (ms) | amostras | GAT | contra o acaso (p) | logística | GAT − base (p) |")
    pr("|---|---|---|---|---|---|---|")
    A = {c: (aucs(gat, "C1", c, "gat"), aucs(gat, "C1", c, "logreg")) for c in cfgs}
    t = epoch_times_ms()
    for c in cfgs:
        g, l = A[c]
        if len(g) == 0:
            continue
        idx = z[f"amostras_{c}"]
        jan = "; ".join(f"{a:.0f} a {b:.0f}" for _, a, b in segmentos(lab1, tj) if c in nomes and nomes[_] == c) if c in nomes \
            else f"{t[idx[0]]:.0f} a {t[idx[-1]] + 7.8125:.0f}"
        cel = "—"
        if c != "base" and len(A["base"][0]):
            d, p = nb_ttest(g - A["base"][0], n_tr, n_te); cel = f"{d:+.3f} ({p:.3f})"
        pr(f"| {c} | {jan} | {len(idx)} | {g.mean():.3f} ± {g.std(ddof=1):.3f} | {nb_ttest(g - 0.5, n_tr, n_te)[1]:.4f} | "
           f"{l.mean():.3f} ± {l.std(ddof=1):.3f} | {cel} |")
    pr("")
    sal = saliencia(gat)
    prontos = [c for c in estados if f"C1__{c}__treinado" in sal]
    if len(prontos) >= 3:
        Mi = M[[nomes.index(c) for c in prontos]]
        pr("## E3: cruzamento saliência × mapa do microestado\n")
        pr("r de Pearson entre o perfil de saliência por eletrodo (nós + força das arestas, sujeitos de teste) do modelo de "
           "cada microestado e o valor absoluto de cada mapa. Diagonal = modelo do estado i com o mapa i; p por permutação "
           "das colunas.\n")
        guard = {}
        for tipo, rot in (("treinado", "modelo treinado"), ("aleatorio", "pesos aleatórios (nunca treinado)")):
            Rm, diag, pv, nperm = cruzamento(sal, Mi, "C1", prontos, tipo)
            guard[tipo] = (Rm, diag, pv)
            pr(f"**{rot}:**\n")
            pr("| | " + " | ".join(f"mapa {c}" for c in prontos) + " |")
            pr("|---|" + "---|" * len(prontos))
            for i, c in enumerate(prontos):
                pr(f"| modelo {c} | " + " | ".join(f"{Rm[i, j]:+.2f}" for j in range(len(prontos))) + " |")
            fora = (Rm.sum() - np.trace(Rm)) / (Rm.size - len(prontos))
            pr(f"\nmédia da diagonal {diag:+.2f}; fora da diagonal {fora:+.2f}; p = {pv:.4f} ({nperm} permutações)\n")
        rs = []
        for c in prontos + [c for c in ("base", "tudo") if f"C1__{c}__treinado" in sal]:
            a, b = np.nanmean(sal[f"C1__{c}__treinado"], 0), np.nanmean(sal[f"C1__{c}__aleatorio"], 0)
            rs.append(f"{c} {stats.pearsonr(a, b)[0]:+.2f}")
        pr("Correlação entre a saliência por eletrodo do modelo treinado e a do aleatório: " + ", ".join(rs) + ".\n")
        figura_cruzamento(out, sal, Mi, prontos, canais, guard)
    (out / "resumo.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print(f"\n→ {out}")


def figura_cruzamento(out, sal, M, cfgs, canais, guard):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.microestados_figura import topo
    P = xy(canais)
    C = len(canais)
    iu, ju = np.triu_indices(C, 1)
    k = len(cfgs)
    fig, eixos = plt.subplots(3, k, figsize=(2.1 * k, 6.6))
    rotulos = ["Mapa do microestado", "Saliência, GAT treinada", "Saliência, pesos aleatórios"]
    for i, c in enumerate(cfgs):
        topo(eixos[0, i], M[i], P, titulo=c)
        for r, tipo in ((1, "treinado"), (2, "aleatorio")):
            no = np.nanmean(sal[f"C1__{c}__{tipo}"], 0); ar = np.nanmean(sal[f"C1__{c}__ar_{tipo}"], 0)
            forca = np.zeros(C); np.add.at(forca, iu, ar); np.add.at(forca, ju, ar)
            topo(eixos[r, i], no / no.sum() + forca / forca.sum(), P, cmap="magma", simetrico=False,
                 titulo=f"r = {guard[tipo][0][i, i]:+.2f}")
    for r in range(3):
        eixos[r, 0].text(-1.45, 0, rotulos[r], rotation=90, va="center", ha="center", fontsize=9)
    fig.suptitle(f"Diagonal: treinado {guard['treinado'][1]:+.2f} (p = {guard['treinado'][2]:.3f}); "
                 f"aleatório {guard['aleatorio'][1]:+.2f} (p = {guard['aleatorio'][2]:.3f})", fontsize=10)
    fig.savefig(out / "figura_cruzamento.png", dpi=180, facecolor="#fcfcfb", bbox_inches="tight")
    fig.savefig(out / "figura_cruzamento.pdf", facecolor="#fcfcfb", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--etapa", required=True, choices=("segmentar", "grafos", "teta", "resumir"))
    p.add_argument("--raiz", default=str(ROOT))
    p.add_argument("--grafos", default=str(ROOT / "data_processed" / "erp_grafos_microestados.npz"))
    p.add_argument("--gat", default="runs/_erp_microestados_gat")
    args = p.parse_args()
    {"segmentar": segmentar, "grafos": grafos, "teta": teta, "resumir": resumir}[args.etapa](args)


if __name__ == "__main__":
    main()
