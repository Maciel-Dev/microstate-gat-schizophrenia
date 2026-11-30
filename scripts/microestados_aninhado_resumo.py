"""Resumo da análise principal com templates aninhados (ASEEG).

    python -m scripts.microestados_aninhado --etapa resumir [--logistica externa|interna]

Lê runs/_microestados_aninhado/fold_XX.npz (25 folds) e grava, na mesma pasta:
  resumo.md    tabelas e números em português, para o documento de trabalho;
  resumo.json  os mesmos números, para as tabelas do artigo;
  figuras.npz  dados das Figuras 2, 3 e S1 (scripts/figuras_artigo.py).

Logística: 'externa' usa as probabilidades gravadas na rodada (C escolhido por validação interna com os templates
do fold, estimados com todos os participantes de treino). 'interna' refaz a escolha de C com templates estimados
dentro de cada partição interna (arquivos interno_KK_I.npz), de modo que os participantes da validação interna
também não entrem nos templates; o modelo final de cada fold usa os templates do fold. Padrão: 'interna' se os
100 arquivos existirem.
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.microestados_gat import nb_ttest  # noqa: E402
from scripts.microestados_reatividade import PARAMS, POSTERIORES, aucs  # noqa: E402

VAZ = ROOT / "runs" / "_microestados_vazamento"
OUT = ROOT / "runs" / "_microestados_aninhado"
CONFS = ("A", "B", "C", "D", "qualquer")
CS = np.logspace(-4, 1, 11)


# ---------------------------------------------------------------------------------------------- logística
def colunas(sem_total: bool = False, sem_fp: bool = False) -> np.ndarray:
    """Máscara das 1292 medidas (19 × 5 de nó, depois 171 × 7 de aresta) para os controles do escore."""
    from src.microestados import CANAIS_19
    C = 19
    iu, ju = np.triu_indices(C, 1)
    no = np.ones((C, 5), bool); ar = np.ones((len(iu), 7), bool)
    if sem_total:
        no[:, 4] = False
    if sem_fp:
        fp = [CANAIS_19.index(c) for c in ("Fp1", "Fp2")]
        no[fp] = False
        ar[np.isin(iu, fp) | np.isin(ju, fp)] = False
    return np.concatenate([no.ravel(), ar.ravel()])


def medidas(Xm: np.ndarray, tarefa: str) -> np.ndarray:
    """Xm (configuração, condição, participante, medida) → matriz (participante, medida) da tarefa."""
    cond, cfg = tarefa.split("__")
    ci = CONFS.index(cfg)
    if cond == "EC":
        return Xm[ci, 0]
    if cond == "EO":
        return Xm[ci, 1]
    if cond == "REAT":
        return Xm[ci, 1] - Xm[ci, 0]
    if cond == "ECEO":
        return np.concatenate([Xm[ci, 0], Xm[ci, 1]], 1)
    raise ValueError(tarefa)


def logistica_externa(X, y, tr, te):
    from scripts.microestados_gat import logreg_prob
    return logreg_prob(X, y, tr, te)


def logistica_interna(X, Xint, y, tr, te):
    """C pela validação interna com templates de cada partição interna; modelo final com os templates do fold.

    X (S, F): medidas com os templates do fold. Xint: lista de 4 matrizes (S, F), uma por partição interna (as mesmas
    partições da LogisticRegressionCV(cv=4): estratificadas, sem embaralhar, dentro do treino)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sc = np.zeros((4, len(CS)))
    for i, (itr, iva) in enumerate(StratifiedKFold(n_splits=4).split(np.zeros(len(tr)), y[tr])):
        a, b = tr[itr], tr[iva]
        pad = StandardScaler().fit(Xint[i][a])
        Xa, Xb = pad.transform(Xint[i][a]), pad.transform(Xint[i][b])
        for j, c in enumerate(CS):
            clf = LogisticRegression(C=c, max_iter=3000).fit(Xa, y[a])
            sc[i, j] = roc_auc_score(y[b], clf.decision_function(Xb))
    c = CS[int(sc.mean(0).argmax())]
    final = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)).fit(X[tr], y[tr])
    return final.predict_proba(X[te])[:, 1]


# ------------------------------------------------------------------------------------------------ saliência
def perfil(no: np.ndarray, ar: np.ndarray) -> np.ndarray:
    """Saliência por eletrodo: nós normalizados + força das arestas normalizada (como no artigo)."""
    C = len(no)
    iu, ju = np.triu_indices(C, 1)
    forca = np.zeros(C); np.add.at(forca, iu, ar); np.add.at(forca, ju, ar)
    return no / no.sum() + forca / forca.sum()


def diagonal(R: np.ndarray) -> tuple[float, float, float]:
    diag = float(np.trace(R) / 4)
    nul = [np.mean([R[i, pp[i]] for i in range(4)]) for pp in itertools.permutations(range(4))]
    return diag, float((R.sum() - np.trace(R)) / 12), float(np.mean(np.array(nul) >= diag - 1e-12))


# --------------------------------------------------------------------------------------------------- resumo
def resumir(args):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from src.microestados import CANAIS_19
    z = np.load(VAZ / "individuais.npz")
    comuns, y = [str(s) for s in z["comuns"]], z["y"].astype(int)
    S = len(y)
    n_tr, n_te = S * 0.8, S * 0.2
    faltam = [k for k in range(25) if not (OUT / f"fold_{k:02d}.npz").exists()]
    assert not faltam, f"faltam folds: {faltam}"
    F = [dict(np.load(OUT / f"fold_{k:02d}.npz")) for k in range(25)]
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(np.zeros(S), y))
    for k, f in enumerate(F):
        assert np.array_equal(f["te"], splits[k][1]) and np.array_equal(f["tr"], splits[k][0])
    tem_interno = all((OUT / f"interno_{k:02d}_{i}.npz").exists() for k in range(25) for i in range(4))
    modo = getattr(args, "logistica", None) or ("interna" if tem_interno else "externa")
    assert modo == "externa" or tem_interno, "faltam arquivos interno_KK_I.npz"
    janela = None
    arq_j = ROOT / "data_processed" / "aseeg_grafos_janela_97.npz"
    if arq_j.exists():
        zj = np.load(arq_j)
        janela = {}
        for j, c in enumerate(("EC", "EO")):
            m = zj["condicao"] == c
            assert [str(s) for s in zj["sujeito"][m]] == comuns
            janela[c] = np.concatenate([zj["nos_janela"][m].mean(1).reshape(S, -1), zj["arestas_janela"][m].mean(1).reshape(S, -1)], 1)

    R, J = [], {"modo_logistica": modo, "n": S, "n_pacientes": int(y.sum())}
    pr = lambda s="": (R.append(s), print(s))
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"
    t_ = lambda d: nb_ttest(np.asarray(d, float), n_tr, n_te)
    dp = lambda d: "%+.3f (%.3f)" % t_(d)

    # probabilidades da logística por fold e tarefa, no modo pedido (cache em memória)
    cache: dict = {}

    def Xint(k):
        if ("int", k) not in cache:
            cache[("int", k)] = [np.load(OUT / f"interno_{k:02d}_{i}.npz")["Xm"] for i in range(4)]
        return cache[("int", k)]

    def p_log(tarefa: str, cols: np.ndarray | None = None) -> list[np.ndarray]:
        """Probabilidades da logística nos participantes de teste, por fold."""
        chave = (tarefa, None if cols is None else cols.tobytes())
        if chave in cache:
            return cache[chave]
        cond, cfg = tarefa.split("__")
        out = []
        for k, f in enumerate(F):
            tr, te = f["tr"], f["te"]
            if cfg == "janela":                               # sem templates: as mesmas medidas em todas as partições
                X = janela[cond]; Xi = [X] * 4
            else:
                X = medidas(f["Xm"], tarefa)
                Xi = [medidas(v, tarefa) for v in Xint(k)] if modo == "interna" else None
            if cols is not None:
                rep = len(X[0]) // len(cols)                  # ECEO: duas cópias das medidas
                cc = np.tile(cols, rep)
                X = X[:, cc]; Xi = [v[:, cc] for v in Xi] if Xi is not None else None
            if modo == "interna":
                out.append(logistica_interna(X, Xi, y, tr, te))
            elif cols is None and f"pl__{tarefa}" in f:
                out.append(f[f"pl__{tarefa}"])
            else:
                out.append(logistica_externa(X, y, tr, te))
        cache[chave] = out
        return out

    p_gat = lambda tarefa: [f[f"pg__{tarefa}"] for f in F]
    auc_f = lambda P: np.array([roc_auc_score(y[f["te"]], p) for f, p in zip(F, P)])

    def por_suj(P):
        M = np.full((25, S), np.nan)
        for k, (f, p) in enumerate(zip(F, P)):
            M[k, f["te"]] = p
        return M
    auc_r = lambda P: np.array([roc_auc_score(y, np.nanmean(por_suj(P)[r * 5:(r + 1) * 5], 0)) for r in range(5)])

    pr("# Análise principal com templates aninhados (ASEEG)\n")
    pr(f"{S} participantes com as duas condições ({int(y.sum())} pacientes), 5 × 5-fold, as partições da Tabela 3. Em cada fold, os "
       "templates saem só dos mapas individuais dos participantes de treino e retroajustam treino e teste. Plano fixado em "
       "29/11/2026, 21h30, antes de rodar.\n")
    pr(f"Logística: modo '{modo}' (" + ("C escolhido com templates estimados dentro de cada partição interna do treino"
       if modo == "interna" else "C escolhido por validação interna com os templates do fold") + ").\n")

    # (0) templates e rótulos
    Cc = np.array([f["corr"] for f in F])
    conc_te = np.array([f["conc"][f["te"]].mean() for f in F]); conc_min = np.array([f["conc"][f["te"]].min() for f in F])
    pr("## Templates do fold contra os de todos os participantes\n")
    pr("|r| médio por classe (A, B, C, D): " + ", ".join(f"{v:.4f}" for v in Cc.mean(0)) + f"; mínimo {Cc.min():.4f}. "
       f"Amostras com o mesmo rótulo nos participantes de teste: {100 * conc_te.mean():.1f}% (pior fold {100 * conc_te.min():.1f}%; "
       f"pior gravação {100 * conc_min.min():.1f}%).\n")
    J["templates"] = {"r_medio": Cc.mean(0).tolist(), "r_min": float(Cc.min()), "rotulos_teste": float(conc_te.mean()),
                      "rotulos_pior_gravacao": float(conc_min.min())}

    # (1) Tabela 3: quatro entradas, 'qualquer'
    pr("## Tabela 3: quatro entradas, grafos 'qualquer'\n")
    pr("AUC por fold, média ± DP; p contra o acaso (t corrigido); 'antes' = templates de todos os participantes.\n")
    pr("| entrada | GATv2 | p | folds > 0,5 | antes | aninhado − antes (p) | logística | p | antes | aninhado − antes (p) |")
    pr("|---|---|---|---|---|---|---|---|---|---|")
    antes = {"REAT": ("_microestados_gat_reatividade", "REAT"), "EC": ("_microestados_gat_reatividade_ref", "EC"),
             "EO": ("_microestados_gat_reatividade_ref", "EO"), "ECEO": ("_microestados_gat_reatividade_eceo", "ECEO")}
    A3, J["tabela3"] = {}, {}
    for cond in ("EC", "EO", "REAT", "ECEO"):
        t = f"{cond}__qualquer"
        g, l = auc_f(p_gat(t)), auc_f(p_log(t))
        A3[(cond, "gat")], A3[(cond, "logreg")] = g, l
        og, ol = (aucs(ROOT / "runs" / antes[cond][0], antes[cond][1], "qualquer", m) for m in ("gat", "logreg"))
        cel = lambda o, n: (ms(o), dp(n - o)) if len(o) == 25 else ("n/d", "n/d")
        pr(f"| {cond} | {ms(g)} | {t_(g - 0.5)[1]:.2g} | {int((g > 0.5).sum())}/25 | {cel(og, g)[0]} | {cel(og, g)[1]} | "
           f"{ms(l)} | {t_(l - 0.5)[1]:.2g} | {cel(ol, l)[0]} | {cel(ol, l)[1]} |")
        J["tabela3"][cond] = {"gat": [float(g.mean()), float(g.std(ddof=1))], "gat_p": float(t_(g - 0.5)[1]), "gat_folds": int((g > 0.5).sum()),
                              "log": [float(l.mean()), float(l.std(ddof=1))], "log_p": float(t_(l - 0.5)[1]),
                              "gat_antes": [float(og.mean()), float(og.std(ddof=1))] if len(og) == 25 else None,
                              "log_antes": [float(ol.mean()), float(ol.std(ddof=1))] if len(ol) == 25 else None,
                              "gat_dif": list(map(float, t_(g - og))) if len(og) == 25 else None,
                              "log_dif": list(map(float, t_(l - ol))) if len(ol) == 25 else None}
    pr("")
    pr("Comparações pareadas por fold (ΔAUC, p):\n")
    J["pares3"] = {}
    for mod, rot in (("gat", "GATv2"), ("logreg", "logística")):
        cel = []
        for a_, b_ in (("REAT", "EC"), ("REAT", "EO"), ("ECEO", "EC"), ("ECEO", "EO"), ("ECEO", "REAT"), ("EO", "EC")):
            d = t_(A3[(a_, mod)] - A3[(b_, mod)])
            J["pares3"][f"{mod}:{a_}-{b_}"] = list(map(float, d))
            cel.append(f"{a_} − {b_}: {d[0]:+.3f} ({d[1]:.3f})")
        pr(f"- {rot}: " + "; ".join(cel))
    d = t_(A3[("REAT", "gat")] - A3[("REAT", "logreg")])
    J["pares3"]["REAT:gat-log"] = list(map(float, d))
    cel = [f"{c}: {dp(A3[(c, 'gat')] - A3[(c, 'logreg')])}" for c in ("EC", "EO", "REAT", "ECEO")]
    for c in ("EC", "EO", "REAT", "ECEO"):
        J["pares3"][f"{c}:gat-log"] = list(map(float, t_(A3[(c, "gat")] - A3[(c, "logreg")])))
    pr("- GATv2 − logística: " + "; ".join(cel))
    pr("")

    # (2) reatividade por classe: rede do Controle 2 (mesmos grafos), logística daqui
    pr("## Reatividade por classe\n")
    V = [json.loads((VAZ / f"fold_{k:02d}.json").read_text(encoding="utf-8")) for k in range(25)] if (VAZ / "fold_24.json").exists() else None
    J["reat_classe"] = {}
    if V is not None:
        ext = {cl: np.array([roc_auc_score(y[f["te"]], f[f"pl__REAT__{cl}"]) for f in F]) for cl in "ABCD"}
        dif = max(float(np.abs(ext[cl] - np.array([v["auc"][cl]["logreg"] for v in V])).max()) for cl in "ABCD")
        pr(f"Conferência: a logística (modo 'externa') desta rodada e a do Controle 2 nos mesmos grafos diferem em no máximo {dif:.2g} de AUC por fold.\n")
        J["reat_classe"]["conferencia_max_dif"] = dif
        pr("| classe | GATv2 (Controle 2) | p | folds > 0,5 | logística | p | GATv2 − 'qualquer' (p) |")
        pr("|---|---|---|---|---|---|---|")
        G = {}
        for cl in "ABCD":
            g = np.array([v["auc"][cl]["gat"] for v in V]); l = auc_f(p_log(f"REAT__{cl}")); G[cl] = (g, l)
            pr(f"| {cl} | {ms(g)} | {t_(g - 0.5)[1]:.2g} | {int((g > 0.5).sum())}/25 | {ms(l)} | {t_(l - 0.5)[1]:.2g} | {dp(g - A3[('REAT', 'gat')])} |")
            J["reat_classe"][cl] = {"gat": [float(g.mean()), float(g.std(ddof=1))], "gat_folds": int((g > 0.5).sum()), "gat_p": float(t_(g - 0.5)[1]),
                                    "log": [float(l.mean()), float(l.std(ddof=1))], "log_p": float(t_(l - 0.5)[1]),
                                    "gat_menos_qualquer": list(map(float, t_(g - A3[("REAT", "gat")]))),
                                    "log_menos_qualquer": list(map(float, t_(l - A3[("REAT", "logreg")])))}
        for i_, rot in ((0, "GATv2"), (1, "logística")):
            d = t_((G["A"][i_] + G["B"][i_]) / 2 - (G["C"][i_] + G["D"][i_]) / 2)
            J["reat_classe"][f"sensoriais_{'gat' if i_ == 0 else 'log'}"] = list(map(float, d))
            pr(f"\nSensoriais (A, B) − (C, D), {rot}: ΔAUC = {d[0]:+.3f}, p = {d[1]:.3f}.")
    pr("")

    # (3) Tabela 4: por classe, EC e EO
    pr("## Tabela 4: grafos por classe em cada condição\n")
    pr("AUC por repetição (probabilidade média do participante), média ± DP sobre as 5 repetições, como na Tabela 4 de antes; "
       "diferenças pareadas por fold (t corrigido).\n")
    J["tabela4"] = {}
    for cond in ("EC", "EO"):
        pr(f"### {cond}\n")
        pr("| grafos | GATv2 | logística | GATv2 − 'qualquer' (p) | GATv2 − logística (p) | GATv2 por fold |")
        pr("|---|---|---|---|---|---|")
        q = auc_f(p_gat(f"{cond}__qualquer"))
        J["tabela4"][cond] = {}
        for cfg in CONFS + (("janela",) if janela is not None and f"pg__{cond}__janela" in F[0] else ()):
            t = f"{cond}__{cfg}"
            g, l = auc_f(p_gat(t)), auc_f(p_log(t))
            gr, lr = auc_r(p_gat(t)), auc_r(p_log(t))
            c1 = "—" if cfg == "qualquer" else dp(g - q)
            pr(f"| {cfg} | {gr.mean():.3f} ± {gr.std():.3f} | {lr.mean():.3f} ± {lr.std():.3f} | {c1} | {dp(g - l)} | {ms(g)} |")
            J["tabela4"][cond][cfg] = {"gat_rep": [float(gr.mean()), float(gr.std())], "log_rep": [float(lr.mean()), float(lr.std())],
                                       "gat_fold": [float(g.mean()), float(g.std(ddof=1))], "log_fold": [float(l.mean()), float(l.std(ddof=1))],
                                       "menos_qualquer": None if cfg == "qualquer" else list(map(float, t_(g - q))),
                                       "menos_logistica": list(map(float, t_(g - l)))}
        pr("")
        cd = (G_ := {c: auc_f(p_gat(f"{cond}__{c}")) for c in "ABCD"})
        d = t_((cd["C"] + cd["D"]) / 2 - (cd["A"] + cd["B"]) / 2)
        J["tabela4"][cond]["CD_menos_AB"] = list(map(float, d))
        pr(f"(C, D) − (A, B), GATv2: ΔAUC = {d[0]:+.3f}, p = {d[1]:.3f}.\n")

    # (4) saliência × templates
    pr("## Saliência × templates\n")
    pr("Principal (como fixado no plano): perfil de saliência agregado dos participantes de teste (modelo da classe i), calculado como "
       "antes, correlacionado com a média, sobre os 25 folds, da topografia absoluta dos templates de treino; p por permutação dos rótulos "
       "dos templates (24 ordens). Conferências: (a) matriz calculada fold a fold (perfil dos participantes de teste do fold contra os "
       "templates daquele fold) e depois média dos 25 folds; (b) perfil agregado contra os templates de todos os participantes.\n")
    mapas = np.load(ROOT / "runs" / "_microestados_aseeg" / "mapas.npz")["modelos"]
    Tm = np.mean([np.abs(f["T"]) for f in F], 0)
    fig = {"Tm": Tm, "y": y, "sujeito": np.array(comuns)}
    J["saliencia"] = {}
    pr("| condição | rede | diagonal (principal) | fora | p | (a) fold a fold | (b) templates de todos |")
    pr("|---|---|---|---|---|---|---|")
    for cond in ("EC", "EO"):
        for tipo, rot_, nome in (("al", "aleatorio", "pesos aleatórios"), ("tr", "treinado", "treinada")):
            Rk = np.zeros((25, 4, 4)); P = np.zeros((4, 19))
            for i, cl in enumerate("ABCD"):
                sn = [f[f"sn_{tipo}__{cond}__{cl}"] for f in F]; sa = [f[f"sa_{tipo}__{cond}__{cl}"] for f in F]
                for k, f in enumerate(F):
                    pk = perfil(sn[k].mean(0), sa[k].mean(0))
                    Rk[k, i] = [stats.pearsonr(pk, np.abs(f["T"][j]))[0] for j in range(4)]
                P[i] = perfil(np.concatenate(sn).mean(0), np.concatenate(sa).mean(0))
            Rp = np.array([[stats.pearsonr(P[i], Tm[j])[0] for j in range(4)] for i in range(4)])
            d1 = diagonal(Rp)
            d2 = diagonal(Rk.mean(0))
            d3 = diagonal(np.array([[stats.pearsonr(P[i], np.abs(mapas[j]))[0] for j in range(4)] for i in range(4)]))
            pr(f"| {cond} | {nome} | {d1[0]:+.2f} | {d1[1]:+.2f} | {d1[2]:.3f} | {d2[0]:+.2f} (p = {d2[2]:.3f}) | {d3[0]:+.2f} (p = {d3[2]:.3f}) |")
            J["saliencia"][f"{cond}:{rot_}"] = {"diag": d1[0], "fora": d1[1], "p": d1[2], "fold_a_fold": list(d2), "templates_de_todos": list(d3)}
            fig[f"R__{cond}__{rot_}"], fig[f"perfil__{cond}__{rot_}"] = Rp, P
    pr("")

    # (5) saliência do modelo de reatividade: eletrodos posteriores
    post = np.array([c in POSTERIORES for c in CANAIS_19])
    pr("## Saliência do modelo de reatividade ('qualquer'): eletrodos posteriores\n")
    J["posterior"] = {}
    for tipo, nome in (("tr", "treinada"), ("al", "pesos aleatórios")):
        v = np.concatenate([f[f"sn_{tipo}__REAT__qualquer"] for f in F]).mean(0)
        v = v / v.sum()
        razao = float(v[post].mean() / v[~post].mean())
        rng = np.random.default_rng(0)
        nul = [(lambda q_: q_[post].mean() / q_[~post].mean())(rng.permutation(v)) for _ in range(10000)]
        pv = float(np.mean(np.array(nul) >= razao))
        ordem = np.argsort(-v)
        pr(f"- {nome}: razão posterior/resto = {razao:.2f} (p de permutação = {pv:.3f}); mais salientes: "
           + ", ".join(f"{CANAIS_19[i]} ({100 * v[i]:.1f}%)" for i in ordem[:5]))
        J["posterior"][tipo] = {"razao": razao, "p": pv}
    pr("")

    # (6) escore de reatividade (logística, fora da amostra) e a reorganização dos microestados
    with open(ROOT / "runs" / "_microestados_aseeg" / "parametros.csv", encoding="utf-8") as fh:
        tab = {(l["sujeito"], l["condicao"]): l for l in csv.DictReader(fh)}
    sexo = np.array([tab[(s, "EC")]["sexo"] for s in comuns]); idade = np.array([float(tab[(s, "EC")]["idade"]) for s in comuns])
    logit = lambda P: np.log(P / (1 - P))

    def escore(tarefa, cols=None):
        M = por_suj(p_log(tarefa, cols))
        return np.array([np.nanmean(logit(np.clip(M[r * 5:(r + 1) * 5], 1e-9, 1 - 1e-9)), 0) for r in range(5)]).mean(0)
    e, e_ec, e_eo = escore("REAT__qualquer"), escore("EC__qualquer"), escore("EO__qualquer")
    fig["escore"] = e
    pr("## Escore de reatividade (logit médio da logística, fora da amostra, templates aninhados)\n")
    J["escore"] = {"auc": float(roc_auc_score(y, e)), "auc_homens": float(roc_auc_score(y[sexo == "M"], e[sexo == "M"])), "n_homens": int((sexo == "M").sum()),
                   "auc_mulheres": float(roc_auc_score(y[sexo == "F"], e[sexo == "F"])), "n_mulheres": int((sexo == "F").sum()),
                   "auc_sexo_controles": float(roc_auc_score((sexo[y == 0] == "M").astype(int), e[y == 0]))}
    J["escore"]["p_sexo_controles"] = float(stats.mannwhitneyu(e[(y == 0) & (sexo == "M")], e[(y == 0) & (sexo == "F")]).pvalue)
    pr(f"AUC do escore: {J['escore']['auc']:.3f}; só homens {J['escore']['auc_homens']:.3f} (n = {J['escore']['n_homens']}), só mulheres "
       f"{J['escore']['auc_mulheres']:.3f} (n = {J['escore']['n_mulheres']}); dentro dos controles o escore não prevê o sexo "
       f"(AUC {J['escore']['auc_sexo_controles']:.2f}, Mann-Whitney p = {J['escore']['p_sexo_controles']:.2f}).\n")
    X = np.column_stack([np.ones(S), y, (idade - idade.mean()) / 10, (sexo == "M").astype(float)])
    beta, res_, *_ = np.linalg.lstsq(X, e, rcond=None)
    sig2 = float(((e - X @ beta) ** 2).sum() / (S - X.shape[1]))
    tg = float(beta[1] / np.sqrt(sig2 * np.linalg.inv(X.T @ X)[1, 1]))
    J["escore"]["t_grupo_idade_sexo"] = tg; J["escore"]["p_grupo_idade_sexo"] = float(2 * stats.t.sf(abs(tg), S - X.shape[1]))
    pr(f"Diferença entre grupos ajustada para idade e sexo (regressão linear do escore): t = {tg:.2f}, p = {J['escore']['p_grupo_idade_sexo']:.2g}.\n")
    pr("| mudança EO − EC | todos (ρ, p) | controles (ρ, p) | pacientes (ρ, p) |")
    pr("|---|---|---|---|")
    J["escore"]["spearman"] = {}
    for k_ in ("ocorrencia_B", "cobertura_B", "duracao_A"):
        d = np.array([float(tab[(s, "EO")][k_]) - float(tab[(s, "EC")][k_]) for s in comuns])
        fig[f"delta_{k_}"] = d
        cel, J["escore"]["spearman"][k_] = [], []
        for sel in (np.ones(S, bool), y == 0, y == 1):
            r, p = stats.spearmanr(e[sel], d[sel])
            cel.append(f"{r:+.2f}, {p:.4f}"); J["escore"]["spearman"][k_].append([float(r), float(p)])
        pr(f"| {k_.replace('_', ' ')} | " + " | ".join(cel) + " |")
    pr("")
    zs = lambda v: (v - v.mean()) / v.std()

    def logver(Xd):
        Xd = np.column_stack([np.ones(S), Xd])
        return -optimize.minimize(lambda b: np.sum(np.logaddexp(0, Xd @ b) - y * (Xd @ b)), np.zeros(Xd.shape[1]), method="BFGS").fun
    J["escore"]["rho_ec"] = float(stats.spearmanr(e, e_ec)[0]); J["escore"]["rho_eo"] = float(stats.spearmanr(e, e_eo)[0])
    pr(f"Correlação do escore de reatividade com o de EC: ρ = {J['escore']['rho_ec']:+.2f}; com o de EO: ρ = {J['escore']['rho_eo']:+.2f}. "
       "Razão de verossimilhança de acrescentar o escore de reatividade:")
    J["escore"]["rv"] = {}
    for base, eb in (("EC", e_ec), ("EO", e_eo)):
        lr = 2 * (logver(np.column_stack([zs(eb), zs(e)])) - logver(zs(eb)[:, None]))
        J["escore"]["rv"][base] = [float(lr), float(stats.chi2.sf(lr, 1))]
        pr(f"- a {base}: χ²(1) = {lr:.2f}, p = {stats.chi2.sf(lr, 1):.4f}")
    pr("")
    pr("Controles da logística na reatividade ('qualquer'), AUC por fold:\n")
    J["controles"] = {}
    for nome, cols in (("sem a potência total", colunas(sem_total=True)), ("sem Fp1 e Fp2", colunas(sem_fp=True))):
        a = auc_f(p_log("REAT__qualquer", cols))
        J["controles"][nome] = [float(a.mean()), float(a.std(ddof=1)), float(t_(a - 0.5)[1])]
        pr(f"- {nome}: {ms(a)} (p contra o acaso = {t_(a - 0.5)[1]:.2g})")
    pr("")

    # (7) 12 parâmetros
    a12 = np.array([roc_auc_score(y[f["te"]], f["p12"]) for f in F])
    J["doze"] = [float(a12.mean()), float(a12.std(ddof=1)), float(t_(a12 - 0.5)[1])]
    pr(f"## Logística na mudança dos 12 parâmetros (templates do fold)\n\n{ms(a12)}; p contra o acaso = {t_(a12 - 0.5)[1]:.4f}.\n")

    for cond in ("EC", "EO", "REAT", "ECEO"):
        fig[f"auc__{cond}__gat"], fig[f"auc__{cond}__logreg"] = A3[(cond, "gat")], A3[(cond, "logreg")]
    np.savez_compressed(OUT / "figuras.npz", **fig)
    (OUT / "resumo.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    (OUT / "resumo.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print(f"\n→ {OUT}")
