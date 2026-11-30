"""Caminho C, mecanismo: preparo motor (LRP), sincronia teta antes do aperto e supressão do N1.

    python -m scripts.botao_tom_mecanismo
    python -m scripts.botao_tom_mecanismo --saida runs\\_botao_tom_mecanismo

Pergunta: a sincronia de fase entre eletrodos em teta antes do aperto (o marcador do piloto)
é o mesmo sinal que o preparo motor (LRP) e que a supressão do N1, ou é um componente à parte?

    LRP            C3 − C4 (esquerdo − direito; sujeitos destros), média de −100 a 0 ms, linha
                   de base −600..−500 ms, passa-baixa 15 Hz — como em Ford et al. (2014)
    supressão N1   Fz, 80–120 ms: (c1 − c3) − c2; positivo = N1 menor ao tom do botão
    teta pré       wPLI teta, janela −250..−50 menos −600..−300 ms, média das 253 arestas,
                   200 sacos de 40 trials; contrastes c1 − c2 e c1 − c3

Checagens: janela pré estrita (−300..−150 ms, onde a wavelet não alcança o tom), só trials com
intervalo desde o aperto anterior ≥ 1,5 s (mergedTrialData.csv), sem os sujeitos 31 e 51 (poucos
trials na condição 3) e lateralização (força do nó em C3 × C4).

Classificação (20 × 5-fold): cada marcador de um número, e os três juntos com o bloco de
conectividade escolhido *dentro* de cada fold de treino entre 60 (sem olhar o teste).

Entradas: data_processed/erp_archive_epochs, data_processed/erp_archive_conn (construído por
`python -m scripts.botao_tom`), healthy/archive/demographic.csv e mergedTrialData.csv.
Saída: runs/_botao_tom_mecanismo/{console.log, sujeitos.csv, resumo.md}. Só CPU, poucos minutos.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from scripts.botao_tom import (CONN, EPOCHS, ROOT, Log, cohen_d, demografia, logreg_auc_folds,
                               n1p2, nb_ttest)

K, N_BAGS = 40, 200
LRP_BASE, LRP_WIN = (-600.0, -500.0), (-100.0, 0.0)
N1_WIN, N1_BASE = (80.0, 120.0), (-100.0, 0.0)
JANELAS_TETA = {"base": (-600.0, -300.0), "pre": (-250.0, -50.0), "estrita": (-300.0, -150.0)}
ITI_MIN = 1500.0


# ----------------------------------------------------------------------------- dados por trial

ORDEM = ROOT / "data_processed" / "erp_archive_ordem"


def ordem_trials(s: int) -> np.ndarray:
    """(trial, condição) de cada trial do sujeito, na ordem do cache de épocas. O CSV por sujeito não
    vem em ordem numérica de trial (está ordenado como texto), então a ordem é lida do próprio CSV
    (linhas com sample = 1) e guardada em data_processed/erp_archive_ordem/<s>.txt."""
    f = ORDEM / f"{s}.txt"
    if not f.exists():
        csv_ = next(p for d in ("healthy", "schizophrenia") for p in [ROOT / d / "archive" / f"{s}.csv"] if p.exists())
        linhas = []
        with open(csv_, encoding="utf-8") as fh:
            for ln in fh:
                c = ln.split(",", 4)
                if float(c[3]) == 1.0:
                    linhas.append(f"{c[1]},{c[2]}")
        ORDEM.mkdir(parents=True, exist_ok=True)
        f.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return np.loadtxt(f, delimiter=",", ndmin=2).astype(int)


def tabela_trials(suj, conds):
    """Por sujeito, alinhado aos trials do cache de épocas: intervalo desde o aperto anterior (ms) e o
    N1 em Fz publicado no mergedTrialData.csv (para conferir o alinhamento)."""
    import pandas as pd
    df = pd.read_csv(ROOT / "healthy" / "archive" / "mergedTrialData.csv")
    df.columns = [c.strip() for c in df.columns]
    df = df.set_index(["subject", "trial", "condition"]).sort_index()
    out = {}
    for s, cond in zip(suj, conds):
        o = ordem_trials(s)
        if len(o) != len(cond) or not np.array_equal(o[:, 1], cond):
            out[s] = None
            continue
        d = df.loc[s].loc[[tuple(x) for x in o]]
        out[s] = (d.ITI.to_numpy(float), d.Fz_N100.to_numpy(float))
    return out


def filtro_15hz(x, sfreq):
    from scipy.signal import butter, filtfilt
    b, a = butter(4, 15.0 / (sfreq / 2.0))
    return filtfilt(b, a, x, axis=-1)


def medidas_erp(X, cond, chans, t, sel=None):
    """LRP (C3 − C4) e N1 em Fz por condição, a partir dos trials contínuos (n, C, T)."""
    from src.data.erp import EPOCH_SFREQ
    win = lambda a, b: (t >= a) & (t < b)
    i3, i4, fz = chans.index("C3"), chans.index("C4"), chans.index("Fz")
    pares = [(chans.index(a), chans.index(b)) for a, b in (("FC3", "FC4"), ("C3", "C4"), ("CP3", "CP4"))]
    lrp, lrp3, n1 = {}, {}, {}
    for c in (1, 2, 3):
        m = cond == c if sel is None else (cond == c) & sel
        e = X[m].astype(np.float64).mean(0)                          # (C, T)
        el = filtro_15hz(e, EPOCH_SFREQ)
        el = el - el[:, win(*LRP_BASE)].mean(-1, keepdims=True)
        lrp[c] = (el[i3] - el[i4])[win(*LRP_WIN)].mean()
        lrp3[c] = np.mean([(el[a] - el[b])[win(*LRP_WIN)].mean() for a, b in pares])
        en = e - e[:, win(*N1_BASE)].mean(-1, keepdims=True)
        n1[c] = en[fz, (t >= N1_WIN[0]) & (t <= N1_WIN[1])].mean()
    return lrp, lrp3, n1


def wpli_bags(im_pre, im_base, rng, k=K, n_bags=N_BAGS):
    """Parte imaginária do espectro cruzado por trial (n, E) nas duas janelas → média, sobre sacos
    de k trials, de wPLI(pre) − wPLI(base), média das arestas; também por aresta (E,)."""
    n = len(im_pre)
    acc = 0.0
    for _ in range(n_bags):
        b = rng.choice(n, k, replace=n < k)
        w = [np.abs(x[b].mean(0)) / np.maximum(np.abs(x[b]).mean(0), 1e-12) for x in (im_pre, im_base)]
        acc = acc + (w[0] - w[1])
    acc = acc / n_bags
    return float(acc.mean()), acc


def teta_estrita(X, cond):
    """Parte imaginária do espectro cruzado em teta, janelas base e estrita, por trial (n, E)."""
    from src.data.erp import epoch_times_ms
    from src.data.erp_conn import BANDS, morlet, pairs
    t = epoch_times_ms()
    iu, ju = pairs(X.shape[1])
    out = {w: np.empty((len(X), len(iu)), np.float32) for w in ("base", "estrita")}
    for a in range(0, len(X), 48):
        z = morlet(X[a:a + 48].astype(np.float32), BANDS["theta"])
        for w in out:
            zw = z[..., (t >= JANELAS_TETA[w][0]) & (t < JANELAS_TETA[w][1])]
            s = np.einsum("nift,njft->nij", zw, zw.conj())[:, iu, ju] / (zw.shape[-1] * zw.shape[-2])
            out[w][a:a + 48] = s.imag
    return out


def blocos_conectividade(z, rng):
    """60 resumos por sujeito: (PLV, wPLI) × (teta, alfa, beta) × (pré, pós) × (c1, c2, c3, 1−2, 1−3),
    cada um a janela menos a base, média das arestas, sacos de K trials."""
    cond = z["cond"]
    out = {}
    for c in (1, 2, 3):
        idx = np.flatnonzero(cond == c)
        U, S = z["U"][idx], z["S"][idx]
        acc = np.zeros((2, 3, 3))
        for _ in range(N_BAGS):
            b = rng.choice(len(idx), K, replace=len(idx) < K)
            plv = np.abs(U[b].mean(0))
            im = S[b].imag
            wpli = np.abs(im.mean(0)) / np.maximum(np.abs(im).mean(0), 1e-12)
            acc += np.stack([plv, wpli]).mean(-1)                   # (2, banda, janela)
        out[c] = (acc / N_BAGS)[:, :, 1:] - (acc / N_BAGS)[:, :, :1]   # (2, 3, 2) janela − base
    v, nomes = [], []
    for nome, x in (("c1", out[1]), ("c2", out[2]), ("c3", out[3]), ("1−2", out[1] - out[2]),
                    ("1−3", out[1] - out[3])):
        for m, mn in enumerate(("PLV", "wPLI")):
            for b, bn in enumerate(("teta", "alfa", "beta")):
                for w, wn in enumerate(("pré", "pós")):
                    v.append(x[m, b, w]); nomes.append(f"{mn} {bn} {wn} {nome}")
    return np.array(v), nomes


# ----------------------------------------------------------------------------- estatística

def ols(yv, cols, nomes):
    from scipy import stats
    X = np.column_stack([np.ones(len(yv))] + cols)
    b, *_ = np.linalg.lstsq(X, yv, rcond=None)
    r = yv - X @ b
    gl = len(yv) - X.shape[1]
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (r @ r) / gl)
    tt = b / se
    return {n: (b[i + 1], tt[i + 1], 2 * stats.t.sf(abs(tt[i + 1]), gl)) for i, n in enumerate(nomes)}


def zs(x):
    return (x - x.mean()) / x.std(ddof=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--saida", default=str(Path("runs") / "_botao_tom_mecanismo"))
    args = p.parse_args()
    from scipy import stats
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from src.data.erp import epoch_times_ms

    out = ROOT / args.saida
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "console.log")
    t0 = time.time()
    log(f"[mecanismo] {time.strftime('%d/%m/%Y %H:%M')} → {out}")
    suj, y, idade, sexo = demografia()
    trials = tabela_trials(suj, [np.load(EPOCHS / f"{s}.npz")["cond"].astype(int) for s in suj])
    log(f"[mecanismo] ordem dos trials alinhada em {sum(v is not None for v in trials.values())}/{len(suj)} sujeitos")
    t = epoch_times_ms()
    S = len(suj)
    R = {k: np.zeros(S) for k in ("lrp1", "lrp2", "lrp3", "lrp3p_1", "lrp3p_3", "n1_1", "n1_2", "n1_3",
                                  "teta12", "teta13", "teta_c1", "teta_c2", "teta_c3", "est12", "est13",
                                  "iti_lrp1", "iti_lrp3", "iti_teta12", "iti_teta13", "iti_frac",
                                  "alinh_r", "no_c3", "no_c4", "iti_med")}
    blocos, nomes_blocos = [], None
    nos = None
    rng = np.random.default_rng(0)
    for i, s in enumerate(suj):
        ze = np.load(EPOCHS / f"{s}.npz")
        X, cond = ze["X"], ze["cond"].astype(int)
        chans = [str(c) for c in ze["channels"]]
        zc = np.load(CONN / f"{s}.npz")
        assert np.array_equal(zc["cond"].astype(int), cond), f"sujeito {s}: condições fora de ordem"
        lrp, lrp3, n1 = medidas_erp(X, cond, chans, t)
        R["lrp1"][i], R["lrp2"][i], R["lrp3"][i] = lrp[1], lrp[2], lrp[3]
        R["lrp3p_1"][i], R["lrp3p_3"][i] = lrp3[1], lrp3[3]
        R["n1_1"][i], R["n1_2"][i], R["n1_3"][i] = n1[1], n1[2], n1[3]
        # alinhamento com o mergedTrialData: N1 por trial em Fz (deles × nosso)
        fz = chans.index("Fz")
        xb = X[:, fz].astype(np.float64)
        xb = xb - xb[:, (t >= -100) & (t < 0)].mean(-1, keepdims=True)
        n1_trial = xb[:, (t >= 80) & (t <= 120)].mean(-1)
        iti_s, n1_pub = trials[s] if trials[s] is not None else (np.full(len(cond), np.nan),) * 2
        m_ = (cond < 3) & np.isfinite(n1_pub)
        R["alinh_r"][i] = stats.pearsonr(n1_trial[m_], n1_pub[m_])[0] if m_.sum() > 10 else np.nan
        # teta: janela principal (cache) e estrita (recalculada)
        im = zc["S"][:, 0].imag                                       # teta: (n, janelas, E)
        tt = {}
        est = teta_estrita(X, cond)
        por_aresta = {}
        for c in (1, 2, 3):
            m = cond == c
            tt[c], por_aresta[c] = wpli_bags(im[m, 1], im[m, 0], rng)
            tt[("e", c)], _ = wpli_bags(est["estrita"][m], est["base"][m], rng)
        R["teta_c1"][i], R["teta_c2"][i], R["teta_c3"][i] = tt[1], tt[2], tt[3]
        R["teta12"][i], R["teta13"][i] = tt[1] - tt[2], tt[1] - tt[3]
        R["est12"][i], R["est13"][i] = tt[("e", 1)] - tt[("e", 2)], tt[("e", 1)] - tt[("e", 3)]
        # lateralização: força do nó (média das arestas do nó) no contraste 1−3
        iu, ju = np.triu_indices(len(chans), 1)
        d13 = por_aresta[1] - por_aresta[3]
        for no, ch in (("no_c3", "C3"), ("no_c4", "C4")):
            k = chans.index(ch)
            R[no][i] = d13[(iu == k) | (ju == k)].mean()
        # só trials com intervalo ≥ 1,5 s desde o aperto anterior (o primeiro de cada bloco entra)
        sel = np.isnan(iti_s) | (iti_s >= ITI_MIN)
        R["iti_frac"][i] = sel.mean()
        R["iti_med"][i] = np.nanmedian(iti_s[cond != 2])
        if min(((cond == c) & sel).sum() for c in (1, 2, 3)) >= K:
            lrp_s, _, _ = medidas_erp(X, cond, chans, t, sel)
            R["iti_lrp1"][i], R["iti_lrp3"][i] = lrp_s[1], lrp_s[3]
            ti = {c: wpli_bags(im[(cond == c) & sel, 1], im[(cond == c) & sel, 0], rng)[0] for c in (1, 2, 3)}
            R["iti_teta12"][i], R["iti_teta13"][i] = ti[1] - ti[2], ti[1] - ti[3]
        else:                                   # menos de K trials em alguma condição: fica de fora
            for k_ in ("iti_lrp1", "iti_lrp3", "iti_teta12", "iti_teta13"):
                R[k_][i] = np.nan
        v, nomes_blocos = blocos_conectividade(zc, rng)
        blocos.append(v)
        if (i + 1) % 20 == 0:
            log(f"  {i + 1}/{S} sujeitos ({time.time() - t0:.0f} s)")
    B = np.stack(blocos)
    np.savez(out / "blocos.npz", B=B, nomes=np.array(nomes_blocos), sujeitos=np.array(suj), y=y)
    R["sup"] = (R["n1_1"] - R["n1_3"]) - R["n1_2"]
    R["lrp13"] = R["lrp1"] - R["lrp3"]
    resumo = []
    rlog = lambda s="": (log(s), resumo.append(s))
    ctl, pac = y == 0, y == 1

    def linha_grupo(nome, x, unid=""):
        a, b = x[ctl & np.isfinite(x)], x[pac & np.isfinite(x)]
        nome = nome if np.isfinite(x).all() else f"{nome} ({len(a)} ctl, {len(b)} pac)"
        tt_ = stats.ttest_ind(b, a)
        return (f"| {nome} | {a.mean():+.3f} ± {a.std(ddof=1):.3f}{unid} | {b.mean():+.3f} ± {b.std(ddof=1):.3f}{unid} | "
                f"{cohen_d(b, a):+.2f} | {tt_.pvalue:.4f} |")

    rlog(f"Alinhamento com o mergedTrialData (N1 em Fz por trial, deles × nosso): r mediano "
         f"{np.nanmedian(R['alinh_r']):.2f} (mínimo {np.nanmin(R['alinh_r']):.2f}). Intervalo mediano entre apertos "
         f"{np.median(R['iti_med']):.0f} ms; trials com intervalo ≥ {ITI_MIN / 1000:.1f} s: "
         f"{np.median(R['iti_frac']):.0%} (mediana por sujeito).\n")

    rlog("## 1. LRP (C3 − C4, −100..0 ms; negativo = preparo da mão direita)\n")
    rlog("| medida | controles | pacientes | d (pac − ctl) | p |")
    rlog("|---|---|---|---|---|")
    for nome, x in (("c1 apertar + tom", R["lrp1"]), ("c3 só apertar", R["lrp3"]), ("c2 só tom (sem aperto)", R["lrp2"]),
                    ("c1 − c3", R["lrp13"]), ("c1, média FC/C/CP", R["lrp3p_1"]), ("c3, média FC/C/CP", R["lrp3p_3"])):
        rlog(linha_grupo(nome, x, " µV"))
    for nome, g in (("controles", ctl), ("pacientes", pac)):
        tt_ = stats.ttest_rel(R["lrp1"][g], R["lrp3"][g])
        rlog(f"- {nome}: c1 × c3 pareado t = {tt_.statistic:+.2f}, p = {tt_.pvalue:.4f}; LRP c1 ≠ 0: "
             f"p = {stats.ttest_1samp(R['lrp1'][g], 0).pvalue:.2g}")
    rlog("\nInteração grupo × condição = teste do c1 − c3 entre grupos (linha acima). Ford et al. (2014): "
         "LRP antes do aperto que gera tom maior nos controles, interação F(1,46) = 6,46.")

    rlog("\n## 2. Supressão do N1 e LRP\n")
    rlog(linha_grupo("supressão do N1 (Fz)", R["sup"], " µV").replace("| supressão", "| supressão").replace("|", "|", 1))
    for nome, x in (("LRP c1", R["lrp1"]), ("LRP c1 − c3", R["lrp13"])):
        ra = stats.pearsonr(x, R["sup"])
        rc, rp = stats.pearsonr(x[ctl], R["sup"][ctl]), stats.pearsonr(x[pac], R["sup"][pac])
        rlog(f"- {nome} × supressão: todos r = {ra[0]:+.2f} (p = {ra[1]:.3f}) | controles {rc[0]:+.2f} "
             f"(p = {rc[1]:.3f}) | pacientes {rp[0]:+.2f} (p = {rp[1]:.3f})")
    o = ols(R["sup"], [R["lrp1"], y.astype(float), R["lrp1"] * y], ["LRP", "grupo", "LRP × grupo"])
    rlog("- supressão ~ LRP c1 + grupo + LRP × grupo: " + "; ".join(f"{k} b = {v[0]:+.3f} (p = {v[2]:.3f})" for k, v in o.items()))

    rlog("\n## 3. Sincronia teta antes do aperto × LRP × supressão do N1\n")
    rlog("| medida | controles | pacientes | d (pac − ctl) | p |")
    rlog("|---|---|---|---|---|")
    for nome, x in (("teta pré c1", R["teta_c1"]), ("teta pré c2", R["teta_c2"]), ("teta pré c3", R["teta_c3"]),
                    ("teta pré 1−2", R["teta12"]), ("teta pré 1−3", R["teta13"])):
        rlog(linha_grupo(nome, x))
    rlog("\nCorrelações entre os marcadores (todos os sujeitos; entre parênteses, controles | pacientes):\n")
    marc = {"teta 1−2": R["teta12"], "teta 1−3": R["teta13"], "LRP c1": R["lrp1"], "LRP c1−c3": R["lrp13"],
            "supressão N1": R["sup"]}
    nomes = list(marc)
    rlog("| | " + " | ".join(nomes[1:]) + " |")
    rlog("|---" * len(nomes) + "|")
    for a_ in nomes[:-1]:
        cel = []
        for b_ in nomes[1:]:
            if nomes.index(b_) <= nomes.index(a_):
                cel.append("")
                continue
            r_ = stats.pearsonr(marc[a_], marc[b_])
            rc = stats.pearsonr(marc[a_][ctl], marc[b_][ctl])[0]
            rp = stats.pearsonr(marc[a_][pac], marc[b_][pac])[0]
            cel.append(f"{r_[0]:+.2f} (p = {r_[1]:.3f}; {rc:+.2f} \\| {rp:+.2f})")
        rlog(f"| {a_} | " + " | ".join(cel) + " |")
    rlog("\nO efeito de grupo na teta sobrevive ao controle pelos outros marcadores? (regressão, preditores em z)\n")
    rlog("| modelo | grupo: b (t, p) | outros termos |")
    rlog("|---|---|---|")
    sx = (sexo == "M").astype(float)
    for alvo in ("teta12", "teta13"):
        for nome, cols, ns in (("só grupo", [], []),
                               ("+ idade + sexo", [zs(idade), sx], ["idade", "sexo"]),
                               ("+ LRP c1", [zs(R["lrp1"])], ["LRP c1"]),
                               ("+ LRP c1 − c3", [zs(R["lrp13"])], ["LRP c1−c3"]),
                               ("+ supressão N1", [zs(R["sup"])], ["supressão"]),
                               ("+ LRP c1 + LRP c1−c3 + supressão + idade + sexo",
                                [zs(R["lrp1"]), zs(R["lrp13"]), zs(R["sup"]), zs(idade), sx],
                                ["LRP c1", "LRP c1−c3", "supressão", "idade", "sexo"])):
            o = ols(zs(R[alvo]), [y.astype(float)] + cols, ["grupo"] + ns)
            g = o["grupo"]
            rlog(f"| teta {alvo[-2]}−{alvo[-1]} {nome} | {g[0]:+.2f} DP (t = {g[1]:+.2f}, p = {g[2]:.5f}) | "
                 + "; ".join(f"{k} {v[0]:+.2f} (p = {v[2]:.3f})" for k, v in o.items() if k != "grupo") + " |")

    rlog("\n## 4. Checagens do marcador de teta\n")
    rlog("| versão | controles | pacientes | d (pac − ctl) | p |")
    rlog("|---|---|---|---|---|")
    ok = ~np.isin(suj, [31, 51])
    rlog(linha_grupo("1−2, janela estrita −300..−150 ms", R["est12"]))
    rlog(linha_grupo("1−3, janela estrita −300..−150 ms", R["est13"]))
    rlog(linha_grupo(f"1−2, só intervalo ≥ {ITI_MIN / 1000:.1f} s", R["iti_teta12"]))
    rlog(linha_grupo(f"1−3, só intervalo ≥ {ITI_MIN / 1000:.1f} s", R["iti_teta13"]))
    rlog(linha_grupo(f"LRP c1 − c3, só intervalo ≥ {ITI_MIN / 1000:.1f} s", R["iti_lrp1"] - R["iti_lrp3"], " µV"))
    a, b = R["teta12"][ok & ctl], R["teta12"][ok & pac]
    rlog(f"| 1−2, sem os sujeitos 31 e 51 | {a.mean():+.3f} | {b.mean():+.3f} | {cohen_d(b, a):+.2f} | "
         f"{stats.ttest_ind(b, a).pvalue:.4f} |")
    rlog(f"\nO intervalo entre apertos difere entre grupos? mediana por sujeito: controles "
         f"{R['iti_med'][ctl].mean():.0f} ms, pacientes {R['iti_med'][pac].mean():.0f} ms "
         f"(p = {stats.ttest_ind(R['iti_med'][pac], R['iti_med'][ctl]).pvalue:.3f}); correlação com teta 1−2: "
         f"r = {stats.pearsonr(R['iti_med'], R['teta12'])[0]:+.2f}.")
    lat = R["no_c3"] - R["no_c4"]
    rlog(f"\nLateralização (força do nó no contraste 1−3, C3 − C4): controles {lat[ctl].mean():+.4f} "
         f"(p = {stats.ttest_1samp(lat[ctl], 0).pvalue:.3f}), pacientes {lat[pac].mean():+.4f} "
         f"(p = {stats.ttest_1samp(lat[pac], 0).pvalue:.3f}); grupo d = {cohen_d(lat[pac], lat[ctl]):+.2f} "
         f"(p = {stats.ttest_ind(lat[pac], lat[ctl]).pvalue:.3f}). Força do nó C3: d = "
         f"{cohen_d(R['no_c3'][pac], R['no_c3'][ctl]):+.2f}; C4: d = {cohen_d(R['no_c4'][pac], R['no_c4'][ctl]):+.2f}.")

    # ---- classificação
    rlog(f"\n## 5. Classificação por sujeito ({args.reps} × 5-fold, regressão logística)\n")
    from src.data.erp import epoch_times_ms as _et
    from scripts.botao_tom import erp_por_sujeito
    ERP, tt_erp = erp_por_sujeito(suj)
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=args.reps, random_state=0).split(np.zeros(S), y))

    def welch_t(Xb, yy):
        a, b = Xb[yy == 1], Xb[yy == 0]
        return (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))

    def cv_custom(montar):
        P = np.full((len(splits), S), np.nan)
        escolhas = {}
        for k, (tr, te) in enumerate(splits):
            Xtr, Xte, nome = montar(tr, te)
            if nome:
                escolhas[nome] = escolhas.get(nome, 0) + 1
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(Xtr), y[tr])
            P[k, te] = clf.predict_proba(sc.transform(Xte))[:, 1]
        return P, escolhas

    def fixo(cols):
        Xf = np.column_stack(cols)
        return lambda tr, te: (Xf[tr], Xf[te], None)

    def com_bloco(cols):
        Xf = np.column_stack(cols) if cols else np.zeros((S, 0))
        def m(tr, te):
            k = int(np.argmax(np.abs(welch_t(B[tr], y[tr]))))
            return np.column_stack([Xf[tr], B[tr, k]]), np.column_stack([Xf[te], B[te, k]]), nomes_blocos[k]
        return m

    modelos = {"N1/P2, 23 canais (138 medidas; referência)": (logreg_auc_folds(n1p2(ERP, tt_erp), y, splits), None),
               "supressão do N1 (1 número)": cv_custom(fixo([R["sup"]])),
               "LRP c1 e c1 − c3 (2 números)": cv_custom(fixo([R["lrp1"], R["lrp13"]])),
               "bloco de conectividade escolhido no treino (1 número)": cv_custom(com_bloco([])),
               "supressão + LRP (3 números)": cv_custom(fixo([R["sup"], R["lrp1"], R["lrp13"]])),
               "supressão + LRP + bloco escolhido no treino (4 números)": cv_custom(com_bloco([R["sup"], R["lrp1"], R["lrp13"]]))}

    def auc_rep(P):
        return np.array([roc_auc_score(y, np.nanmean(P[r * 5:(r + 1) * 5], 0)) for r in range(args.reps)])

    def fold_aucs(P):
        return np.array([roc_auc_score(y[te], P[k, te]) for k, (_, te) in enumerate(splits)])

    ref = modelos["N1/P2, 23 canais (138 medidas; referência)"][0]
    base3 = modelos["supressão + LRP (3 números)"][0]
    n_te = S / 5
    rlog("| modelo | AUC | Δ vs. N1/P2 (p) | Δ vs. supressão + LRP (p) |")
    rlog("|---|---|---|---|")
    for nome, (P, esc) in modelos.items():
        a = auc_rep(P)
        d1 = fold_aucs(P) - fold_aucs(ref)
        d2 = fold_aucs(P) - fold_aucs(base3)
        c1_ = "—" if P is ref else f"{d1.mean():+.3f} (p = {nb_ttest(d1, S - n_te, n_te)[1]:.3f})"
        c2_ = "—" if P is base3 or P is ref else f"{d2.mean():+.3f} (p = {nb_ttest(d2, S - n_te, n_te)[1]:.3f})"
        rlog(f"| {nome} | {a.mean():.3f} ± {a.std():.3f} | {c1_} | {c2_} |")
        if esc:
            top = sorted(esc.items(), key=lambda kv: -kv[1])[:3]
            rlog(f"|   ↳ blocos escolhidos | " + ", ".join(f"{k} ({v / len(splits):.0%})" for k, v in top) + " | | |")
    rlog("\np: t corrigido de Nadeau e Bengio sobre as diferenças de AUC por fold.")

    with open(out / "sujeitos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["lrp1", "lrp2", "lrp3", "lrp13", "n1_1", "n1_2", "n1_3", "sup", "teta_c1", "teta_c2", "teta_c3",
                "teta12", "teta13", "est12", "est13", "iti_teta12", "iti_teta13", "iti_lrp1", "iti_lrp3",
                "no_c3", "no_c4", "iti_med", "iti_frac", "alinh_r"]
        w.writerow(["sujeito", "grupo", "idade", "sexo"] + cols)
        for i, s in enumerate(suj):
            w.writerow([s, y[i], idade[i], sexo[i]] + [f"{R[c][i]:.5f}" for c in cols])
    (out / "resumo.md").write_text("# Botão-tom: preparo motor, sincronia teta e supressão do N1\n\n"
                                   + "\n".join(resumo) + "\n", encoding="utf-8")
    log(f"\n[mecanismo] fim em {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
