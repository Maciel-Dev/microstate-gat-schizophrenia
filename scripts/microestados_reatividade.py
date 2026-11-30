"""Caminho A: grafos de reatividade (olhos abertos − olhos fechados) no ASEEG.

    python -m scripts.microestados_reatividade --etapa preparar
    python -m scripts.microestados_gat --grafos data_processed/aseeg_grafos_reatividade.npz \
        --condicoes REAT --configs qualquer,A,B,C,D,janela --saida runs/_microestados_gat_reatividade
    python -m scripts.microestados_gat --grafos data_processed/aseeg_grafos_reatividade.npz \
        --condicoes EC,EO --configs qualquer --saida runs/_microestados_gat_reatividade_ref
    python -m scripts.microestados_gat --grafos data_processed/aseeg_grafos_reatividade_eceo.npz \
        --condicoes ECEO --configs qualquer --saida runs/_microestados_gat_reatividade_eceo
    python -m scripts.microestados_reatividade --etapa resumir

Plano fixado antes de rodar (doc, 24/11 17h45). Nos 97 sujeitos com as duas condições, cada grafo
é a diferença EO − EC das mesmas medidas, saco a saco (a diferença dentro do sujeito cancela o
nível de base de cada pessoa). Condições gravadas no .npz, com os mesmos sujeitos na mesma ordem
(logo, as mesmas partições no `microestados_gat`):
  REAT = EO − EC;  EC e EO = cada condição sozinha;  ECEO = as duas concatenadas (10 + 14 medidas).
Primário: AUC da GAT em REAT/'qualquer' contra o acaso (t corrigido de Nadeau e Bengio).
Secundários: ECEO contra EC e EO; REAT por microestado (A, B sensoriais × C, D); saliência com o
controle de pesos aleatórios (eletrodos posteriores); logística na mudança dos 12 parâmetros.

Saídas: data_processed/aseeg_grafos_reatividade.npz e runs/_microestados_reatividade/resumo.md.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.microestados_aseeg import fdr  # noqa: E402
from scripts.microestados_gat import nb_ttest  # noqa: E402

CONFIGS = ("A", "B", "C", "D", "qualquer", "janela")
POSTERIORES = ("O1", "O2", "P3", "P4", "Pz", "T5", "T6")
PARAMS = tuple(f"{m}_{c}" for c in "ABCD" for m in ("cobertura", "ocorrencia", "duracao"))


def pares(z):
    s, c = z["sujeito"], z["condicao"]
    ec = {x: i for i, x in enumerate(s) if c[i] == "EC"}
    eo = {x: i for i, x in enumerate(s) if c[i] == "EO"}
    comuns = sorted(set(ec) & set(eo))
    return comuns, np.array([ec[x] for x in comuns]), np.array([eo[x] for x in comuns])


def preparar(args):
    z = np.load(args.grafos)
    comuns, iec, ieo = pares(z)
    y = z["grupo"][iec]
    assert (y == z["grupo"][ieo]).all()
    S = len(comuns)
    out = {"sujeito": np.tile(np.array(comuns), 4), "grupo": np.tile(y, 4),
           "condicao": np.repeat(np.array(["REAT", "EC", "EO", "ECEO"]), S),
           "nomes_no": z["nomes_no"], "nomes_aresta": z["nomes_aresta"]}
    for cfg in CONFIGS:
        for tipo in ("nos", "arestas"):
            a, b = z[f"{tipo}_{cfg}"][iec], z[f"{tipo}_{cfg}"][ieo]
            # REAT, EC e EO têm F medidas; ECEO tem 2F. O .npz guarda dois blocos por tipo.
            out[f"{tipo}_{cfg}"] = np.concatenate([b - a, a, b]).astype(np.float32)
            out[f"{tipo}2_{cfg}"] = np.concatenate([a, b], -1).astype(np.float32)
    destino = Path(args.saida_grafos)
    # o microestados_gat lê nos_<cfg>[condicao == X]; ECEO tem outra largura, então vai num arquivo irmão
    base = {k: v for k, v in out.items() if "2_" not in k}
    m3 = base["condicao"] != "ECEO"
    for k in ("sujeito", "grupo", "condicao"):
        base[k] = base[k][m3]
    np.savez_compressed(destino, **base)
    dupla = {"sujeito": np.array(comuns), "grupo": y, "condicao": np.array(["ECEO"] * S),
             "nomes_no": z["nomes_no"], "nomes_aresta": z["nomes_aresta"]}
    for cfg in CONFIGS:
        dupla[f"nos_{cfg}"] = out[f"nos2_{cfg}"]; dupla[f"arestas_{cfg}"] = out[f"arestas2_{cfg}"]
    np.savez_compressed(destino.with_name(destino.stem + "_eceo.npz"), **dupla)
    print(f"{S} sujeitos com EC e EO ({int(y.sum())} pacientes) → {destino} (+ _eceo)")


def aucs(pasta: Path, cond: str, cfg: str, modelo: str = "gat") -> np.ndarray:
    """AUC por fold. Lê o console.log (uma linha por fold, gravada na hora), de `pasta` e das pastas
    irmãs `pasta_*`: assim as configurações podem rodar em processos separados."""
    import re
    rot = {"gat": "GAT", "logreg": "logística"}[modelo]
    for d in [pasta] + sorted(pasta.parent.glob(pasta.name + "_*")):
        log = d / "console.log"
        if not log.exists():
            continue
        v = {}
        for l in log.read_text(encoding="utf-8", errors="replace").splitlines():
            mt = re.match(rf"\s*{cond}\s+{cfg}\s+fold\s+(\d+)/(\d+):.*{rot} ([0-9.]+)", l)
            if mt:
                v[int(mt.group(1))] = float(mt.group(3))          # a última execução vence
                total = int(mt.group(2))
        if v and len(v) == total:
            return np.array([v[k] for k in sorted(v)])
    return np.array([])


def saliencia(pasta: Path) -> dict:
    out = {}
    for d in [pasta] + sorted(pasta.parent.glob(pasta.name + "_*")):
        if (d / "saliencia.npz").exists():
            z = np.load(d / "saliencia.npz")
            out.update({k: z[k] for k in z.files if k not in out})
    return out


def cruzamento(sal: dict, mapas: np.ndarray, cond: str, tipo: str):
    """Diagonal do cruzamento saliência × |mapa| (como no microestados_gat) e p de permutação."""
    import itertools
    C = mapas.shape[1]
    iu, ju = np.triu_indices(C, 1)
    R = np.zeros((4, 4))
    for i, ck in enumerate("ABCD"):
        no = np.nanmean(sal[f"{cond}__{ck}__{tipo}"], 0)
        ar = np.nanmean(sal[f"{cond}__{ck}__ar_{tipo}"], 0)
        forca = np.zeros(C); np.add.at(forca, iu, ar); np.add.at(forca, ju, ar)
        perfil = no / no.sum() + forca / forca.sum()
        R[i] = [stats.pearsonr(perfil, np.abs(mapas[j]))[0] for j in range(4)]
    diag = np.trace(R) / 4
    nul = [np.mean([R[i, pp[i]] for i in range(4)]) for pp in itertools.permutations(range(4))]
    return diag, float(np.mean(np.array(nul) >= diag - 1e-12))


def resumir(args):
    from src.microestados import CANAIS_19
    out = ROOT / "runs" / "_microestados_reatividade"
    out.mkdir(parents=True, exist_ok=True)
    R = []
    pr = lambda s="": (print(s), R.append(s))
    z = np.load(args.saida_grafos)
    m = z["condicao"] == "REAT"
    y = z["grupo"][m].astype(int)
    S = len(y)
    n_tr, n_te = S * 0.8, S * 0.2
    pr("# Grafos de reatividade (olhos abertos − olhos fechados) no ASEEG\n")
    pr(f"{S} sujeitos com as duas condições ({int(y.sum())} pacientes). GAT e logística com 5 × 5-fold, mesmas "
       "partições em tudo; AUC por fold (média ± DP), p pelo t corrigido de Nadeau e Bengio.\n")

    reat, ref, eceo = ROOT / args.gat_reat, ROOT / args.gat_ref, ROOT / args.gat_eceo
    pr("## Primário: a reatividade separa os grupos?\n")
    pr("| grafo | modelo | AUC | contra o acaso (p) |")
    pr("|---|---|---|---|")
    linhas = [("reatividade (EO − EC)", reat, "REAT"), ("EC e EO concatenados", eceo, "ECEO"),
              ("só olhos fechados", ref, "EC"), ("só olhos abertos", ref, "EO")]
    guard = {}
    for nome, pasta, cond in linhas:
        for modelo, rot in (("gat", "GAT"), ("logreg", "logística")):
            a = aucs(pasta, cond, "qualquer", modelo)
            if len(a) == 0:
                continue
            guard[(cond, modelo)] = a
            _, p = nb_ttest(a - 0.5, n_tr, n_te)
            pr(f"| {nome} | {rot} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {p:.4f} |")
    pr("")
    pr("## Secundário (a): comparações pareadas, GAT, 'qualquer'\n")
    for a_, b_, nome in (("REAT", "EC", "reatividade − só EC"), ("REAT", "EO", "reatividade − só EO"),
                         ("ECEO", "EC", "concatenado − só EC"), ("ECEO", "EO", "concatenado − só EO"),
                         ("ECEO", "REAT", "concatenado − reatividade")):
        if (a_, "gat") in guard and (b_, "gat") in guard:
            d, p = nb_ttest(guard[(a_, "gat")] - guard[(b_, "gat")], n_tr, n_te)
            pr(f"- {nome}: ΔAUC = {d:+.3f}, p = {p:.3f}")
    pr("")
    pr("## Secundário (b): reatividade por microestado\n")
    pr("| configuração | GAT | contra o acaso (p) | logística | contra o acaso (p) |")
    pr("|---|---|---|---|---|")
    por = {}
    for cfg in ("A", "B", "C", "D", "qualquer", "janela"):
        g, l = aucs(reat, "REAT", cfg, "gat"), aucs(reat, "REAT", cfg, "logreg")
        if len(g) == 0:
            continue
        por[cfg] = g
        pr(f"| {cfg} | {g.mean():.3f} ± {g.std(ddof=1):.3f} | {nb_ttest(g - 0.5, n_tr, n_te)[1]:.4f} | "
           f"{l.mean():.3f} ± {l.std(ddof=1):.3f} | {nb_ttest(l - 0.5, n_tr, n_te)[1]:.4f} |")
    if all(c in por for c in "ABCD"):
        d, p = nb_ttest((por["A"] + por["B"]) / 2 - (por["C"] + por["D"]) / 2, n_tr, n_te)
        pr(f"\nSensoriais (A, B) − (C, D): ΔAUC = {d:+.3f}, p = {p:.3f}.")
    pr("")

    # (c) saliência: eletrodos posteriores, treinado × aleatório
    sal = saliencia(reat)
    if "REAT__qualquer__treinado" in sal:
        post = np.array([c in POSTERIORES for c in CANAIS_19])
        pr("## Secundário (c): saliência do modelo de reatividade ('qualquer')\n")
        for tipo, rot in (("treinado", "treinado"), ("aleatorio", "pesos aleatórios")):
            k = f"REAT__qualquer__{tipo}"
            if k not in sal:
                continue
            v = np.nanmean(sal[k], 0)
            v = v / v.sum()
            ordem = np.argsort(-v)
            razao = v[post].mean() / v[~post].mean()
            # permutação dos rótulos de eletrodo: a razão posterior/resto é maior que ao acaso?
            rng = np.random.default_rng(0)
            nul = [(lambda q: q[post].mean() / q[~post].mean())(rng.permutation(v)) for _ in range(10000)]
            pr(f"- {rot}: mais salientes " + ", ".join(f"{CANAIS_19[i]} ({100 * v[i]:.1f}%)" for i in ordem[:5]) +
               f"; razão posterior/resto = {razao:.2f} (p de permutação = {np.mean(np.array(nul) >= razao):.3f})")
        a, b = np.nanmean(sal["REAT__qualquer__treinado"], 0), np.nanmean(sal["REAT__qualquer__aleatorio"], 0)
        pr(f"- correlação treinado × aleatório por eletrodo: r = {stats.pearsonr(a, b)[0]:+.2f}")
        if all(f"REAT__{c}__treinado" in sal for c in "ABCD"):
            mapas = np.load(ROOT / "runs" / "_microestados_aseeg" / "mapas.npz")["modelos"]
            for tipo, rot in (("treinado", "treinado"), ("aleatorio", "pesos aleatórios")):
                dg, pv = cruzamento(sal, mapas, "REAT", tipo)
                pr(f"- cruzamento saliência × mapas nos modelos de reatividade por microestado, {rot}: "
                   f"diagonal {dg:+.2f}, p = {pv:.3f}")
        pr("")

    # descritivo: quais medidas mudam de forma diferente entre os grupos
    N = z["nos_qualquer"][m].mean(1)                                # (S, 19, 5)
    nomes = [str(n) for n in z["nomes_no"]]
    pr("## Descritivo: mudança EO − EC por medida de nó ('qualquer'), pacientes − controles\n")
    pr("| medida | mudança nos controles | mudança nos pacientes | d (média dos eletrodos) | p | eletrodos com q < 0,05 |")
    pr("|---|---|---|---|---|---|")
    P = np.array([[stats.ttest_ind(N[y == 1, c, j], N[y == 0, c, j]).pvalue for j in range(5)] for c in range(19)])
    Q = np.array(fdr(P.ravel())).reshape(P.shape)
    for j, nome in enumerate(nomes):
        g = N[:, :, j].mean(1)
        a, b = g[y == 0], g[y == 1]
        d = (b.mean() - a.mean()) / np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (S - 2))
        sig = [CANAIS_19[c] for c in range(19) if Q[c, j] < 0.05]
        pr(f"| {nome} | {a.mean():+.3f} | {b.mean():+.3f} | {d:+.2f} | {stats.ttest_ind(b, a).pvalue:.4f} | "
           f"{', '.join(sig) if sig else '—'} |")
    pr("")

    post = np.array([c in POSTERIORES for c in CANAIS_19])
    pr("Mudança do log da potência absoluta por banda (log relativo + log total), pacientes − controles:\n")
    pr("| banda | região | controles | pacientes | d | p |")
    pr("|---|---|---|---|---|---|")
    for j, nome in enumerate(("delta", "teta", "alfa", "beta")):
        ab = N[:, :, j] + N[:, :, 4]
        for reg, sel in (("todos os eletrodos", np.ones(19, bool)), ("posteriores", post)):
            g = ab[:, sel].mean(1)
            a, b = g[y == 0], g[y == 1]
            d = (b.mean() - a.mean()) / np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (S - 2))
            pr(f"| {nome} | {reg} | {a.mean():+.2f} | {b.mean():+.2f} | {d:+.2f} | {stats.ttest_ind(b, a).pvalue:.4f} |")
    pr("")

    # (d) logística na mudança dos 12 parâmetros de microestado
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    with open(ROOT / "runs" / "_microestados_aseeg" / "parametros.csv", encoding="utf-8") as fh:
        L = list(csv.DictReader(fh))
    tab = {(l["sujeito"], l["condicao"]): [float(l[k]) for k in PARAMS] for l in L}
    suj = [str(s) for s in z["sujeito"][m]]
    X = {"mudança (EO − EC)": np.array([np.subtract(tab[(s, "EO")], tab[(s, "EC")]) for s in suj]),
         "só EC": np.array([tab[(s, "EC")] for s in suj]), "só EO": np.array([tab[(s, "EO")] for s in suj])}
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(np.zeros(S), y))
    pr("## Secundário (d): logística nos 12 parâmetros de microestado\n")
    pr("| entrada | AUC | contra o acaso (p) |")
    pr("|---|---|---|")
    for nome, x in X.items():
        a = []
        for tr, te in splits:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(x[tr], y[tr])
            a.append(roc_auc_score(y[te], clf.predict_proba(x[te])[:, 1]))
        a = np.array(a)
        pr(f"| {nome} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {nb_ttest(a - 0.5, n_tr, n_te)[1]:.4f} |")
    pr("")
    lig = ligacao_h2(args, pr)
    figura(guard, lig, out / "figura_reatividade")
    (out / "resumo.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print(f"\n→ {out}")


def escore_fora_da_amostra(z, cond: str = "REAT") -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Logit médio (5 repetições) da logística nas medidas da condição, sempre no fold de teste."""
    from sklearn.model_selection import RepeatedStratifiedKFold
    from scripts.microestados_gat import logreg_prob
    m = z["condicao"] == cond
    y = z["grupo"][m].astype(int)
    S = len(y)
    X = np.concatenate([z["nos_qualquer"][m].mean(1).reshape(S, -1), z["arestas_qualquer"][m].mean(1).reshape(S, -1)], 1)
    P = np.full((5, S), np.nan)
    for k, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(np.zeros(S), y)):
        P[k // 5, te] = logreg_prob(X, y, tr, te)
    return np.log(P / (1 - P)).mean(0), y, [str(s) for s in z["sujeito"][m]]


def ligacao_h2(args, pr) -> dict:
    """Exploratório: o escore de reatividade acompanha a reorganização dos microestados (H2)?"""
    from sklearn.metrics import roc_auc_score
    z = np.load(args.saida_grafos)
    cache = Path(args.saida_grafos).with_name("aseeg_reatividade_escore.npz")
    c = dict(np.load(cache)) if cache.exists() else {}
    if "escore_EO" not in c:
        escore, y, suj = c["escore"], c["y"], c["sujeito"]
        if "escore" not in c:
            escore, y, suj = escore_fora_da_amostra(z)
        c = {"escore": escore, "y": y, "sujeito": np.array(suj),
             "escore_EC": escore_fora_da_amostra(z, "EC")[0], "escore_EO": escore_fora_da_amostra(z, "EO")[0]}
        np.savez(cache, **c)
    escore, y, suj = c["escore"], c["y"], [str(s) for s in c["sujeito"]]
    with open(ROOT / "runs" / "_microestados_aseeg" / "parametros.csv", encoding="utf-8") as fh:
        tab = {(l["sujeito"], l["condicao"]): l for l in csv.DictReader(fh)}
    sexo = np.array([tab[(s, "EC")]["sexo"] for s in suj])
    pr("## Exploratório: escore de reatividade × reorganização dos microestados\n")
    pr("Escore = logit médio, fora da amostra, da logística nas medidas de reatividade ('qualquer'). "
       f"AUC do escore: {roc_auc_score(y, escore):.3f}; só homens {roc_auc_score(y[sexo == 'M'], escore[sexo == 'M']):.3f} "
       f"(n = {(sexo == 'M').sum()}), só mulheres {roc_auc_score(y[sexo == 'F'], escore[sexo == 'F']):.3f} "
       f"(n = {(sexo == 'F').sum()}); dentro dos controles o escore não prevê o sexo "
       f"(AUC {roc_auc_score((sexo[y == 0] == 'M').astype(int), escore[y == 0]):.2f}).\n")
    pr("| mudança EO − EC | todos (ρ, p) | controles (ρ, p) | pacientes (ρ, p) |")
    pr("|---|---|---|---|")
    deltas = {}
    for k in ("ocorrencia_B", "cobertura_B", "duracao_A"):
        d = np.array([float(tab[(s, "EO")][k]) - float(tab[(s, "EC")][k]) for s in suj])
        deltas[k] = d
        cel = []
        for sel in (np.ones(len(y), bool), y == 0, y == 1):
            r, p = stats.spearmanr(escore[sel], d[sel])
            cel.append(f"{r:+.2f}, {p:.4f}")
        pr(f"| {k.replace('_', ' ')} | " + " | ".join(cel) + " |")
    pr("")
    # a reatividade acrescenta informação a cada condição sozinha? (razão de verossimilhança)
    from scipy import optimize
    zs = lambda v: (v - v.mean()) / v.std()

    def logver(X):
        X = np.column_stack([np.ones(len(y)), X])
        return -optimize.minimize(lambda b: np.sum(np.logaddexp(0, X @ b) - y * (X @ b)), np.zeros(X.shape[1]), method="BFGS").fun
    pr("## Exploratório: a reatividade acrescenta a cada condição sozinha?\n")
    pr("Regressão logística do grupo nos escores fora da amostra (reatividade, só EC, só EO); teste de razão de "
       "verossimilhança de acrescentar o escore de reatividade. Correlação do escore de reatividade com o de EC: "
       f"ρ = {stats.spearmanr(escore, c['escore_EC'])[0]:+.2f}; com o de EO: ρ = {stats.spearmanr(escore, c['escore_EO'])[0]:+.2f}.\n")
    for base in ("EC", "EO"):
        b = zs(c[f"escore_{base}"])
        lr = 2 * (logver(np.column_stack([b, zs(escore)])) - logver(b[:, None]))
        pr(f"- a {base}: χ²(1) = {lr:.2f}, p = {stats.chi2.sf(lr, 1):.4f}")
    pr("")
    return {"escore": escore, "y": y, "deltas": deltas}


def figura(guard: dict, lig: dict, saida: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CTL, PAC = "#2a78d6", "#eb6834"                               # paleta validada (validate_palette.js)
    TINTA, SUAVE, GRADE, FUNDO = "#1f1f1e", "#6b6a66", "#d9d8d4", "#fcfcfb"
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.15, 0.8, 1.05]})

    entradas = [("EC", "só olhos\nfechados"), ("EO", "só olhos\nabertos"), ("REAT", "reatividade\n(EO − EC)"), ("ECEO", "as duas\njuntas")]
    for j, (cond, _) in enumerate(entradas):
        for dx, modelo, marca, rot in ((-0.13, "gat", "o", "GAT"), (0.13, "logreg", "s", "logística")):
            if (cond, modelo) not in guard:
                continue
            v = guard[(cond, modelo)]
            a1.plot([j + dx, j + dx], [v.mean() - v.std(ddof=1), v.mean() + v.std(ddof=1)], color=SUAVE, lw=2, solid_capstyle="round", zorder=2)
            a1.scatter([j + dx], [v.mean()], s=70, marker=marca, color=TINTA if modelo == "gat" else FUNDO,
                       edgecolor=TINTA, lw=1.6, zorder=3, label=rot if j == 0 else None)
            a1.text(j + dx, v.mean() + v.std(ddof=1) + 0.015, f"{v.mean():.2f}", ha="center", fontsize=8.5, color=TINTA)
    a1.axhline(0.5, color=SUAVE, lw=1, ls=(0, (4, 3)))
    a1.text(3.45, 0.505, "acaso", fontsize=8, color=SUAVE, ha="right", va="bottom")
    a1.set_xticks(range(4)); a1.set_xticklabels([r for _, r in entradas], fontsize=9, color=TINTA)
    a1.set_ylim(0.4, 1.05); a1.set_xlim(-0.5, 3.5)
    a1.set_ylabel("AUC por sujeito (média ± DP de 25 partições)", fontsize=9, color=SUAVE)
    a1.set_title("A  O que a rede recebe", fontsize=10.5, color=TINTA, loc="left")
    a1.legend(frameon=False, fontsize=8.5, loc="lower left")

    e, y = lig["escore"], lig["y"]
    rng = np.random.default_rng(0)
    for g, cor in ((0, CTL), (1, PAC)):
        v = e[y == g]
        a2.scatter(g + rng.uniform(-0.16, 0.16, len(v)), v, s=30, color=cor, edgecolor=FUNDO, lw=1.2, zorder=3)
        a2.plot([g - 0.25, g + 0.25], [np.median(v)] * 2, color=TINTA, lw=2.2, zorder=4)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["controles", "pacientes"], fontsize=9, color=TINTA)
    a2.set_xlim(-0.6, 1.6)
    a2.set_ylabel("Escore de reatividade (logit, fora da amostra)", fontsize=9, color=SUAVE)
    a2.set_title("B  Escore por grupo", fontsize=10.5, color=TINTA, loc="left")

    d = lig["deltas"]["ocorrencia_B"]
    for g, cor, nome in ((0, CTL, "controles"), (1, PAC, "pacientes")):
        a3.scatter(d[y == g], e[y == g], s=30, color=cor, edgecolor=FUNDO, lw=1.2, zorder=3, label=nome)
    r, p = stats.spearmanr(e, d)
    a3.set_xlabel("Mudança na ocorrência do microestado B ao abrir os olhos (por s)", fontsize=9, color=SUAVE)
    a3.set_ylabel("Escore de reatividade", fontsize=9, color=SUAVE)
    a3.set_title(f"C  Escore × reorganização do microestado B\nρ = {r:+.2f} (p = {p:.1e})", fontsize=10.5, color=TINTA, loc="left")
    a3.legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=GRADE, lw=0.6); ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(GRADE)
        ax.tick_params(colors=SUAVE, labelsize=8.5)
        ax.tick_params(axis="x", length=0)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(saida.with_suffix(".png"), dpi=200, facecolor=FUNDO)
    fig.savefig(saida.with_suffix(".pdf"), facecolor=FUNDO)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--etapa", required=True, choices=("preparar", "resumir"))
    p.add_argument("--grafos", default=str(ROOT / "data_processed" / "aseeg_grafos_microestados.npz"))
    p.add_argument("--saida-grafos", default=str(ROOT / "data_processed" / "aseeg_grafos_reatividade.npz"))
    p.add_argument("--gat-reat", default="runs/_microestados_gat_reatividade")
    p.add_argument("--gat-ref", default="runs/_microestados_gat_reatividade_ref")
    p.add_argument("--gat-eceo", default="runs/_microestados_gat_reatividade_eceo")
    args = p.parse_args()
    (preparar if args.etapa == "preparar" else resumir)(args)


if __name__ == "__main__":
    main()
