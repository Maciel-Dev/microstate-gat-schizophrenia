"""Controle de vazamento: templates de microestado estimados só com os participantes de treino (ASEEG).

    python -m scripts.microestados_vazamento --etapa individuais
    python -m scripts.microestados_vazamento --etapa folds --folds 0-24
    python -m scripts.microestados_vazamento --etapa resumir

No artigo, os templates A–D saem de um segundo k-means sobre os mapas individuais de TODAS as gravações, antes
da validação cruzada. O agrupamento não usa o rótulo de grupo, mas os participantes de teste contribuem para os
templates. Aqui, nos 97 sujeitos com as duas condições e nas partições da Tabela 3 (5 × 5-fold), o segundo
k-means de cada fold usa só os mapas individuais dos participantes de treino (mesmas opções: k = 4, 100 inícios,
semente 0), e todas as gravações são retroajustadas com os templates do fold.

Desfechos (plano fixado no documento de trabalho em 29/11/2026, 18h55, antes de rodar):
  (a) correlação espacial entre os templates do fold e os de todos os participantes;
  (b) proporção de amostras com o mesmo rótulo nos dois casos, nos participantes de teste;
  (c) reatividade (EO − EC) por classe A–D com os grafos refeitos em cada fold: GATv2 fixa e logística, AUC por
      fold, comparada com a rodada do artigo (runs/_microestados_gat_reatividade*);
  (d) logística na mudança dos 12 parâmetros de microestado calculados com os templates do fold.

Saídas em runs/_microestados_vazamento/: individuais.npz, fold_XX.json (um por fold, gravado ao terminar; retoma
de onde parou) e resumo.md. Os sorteios dependem só do fold e da gravação, então faixas de folds podem rodar em
processos separados com o mesmo resultado.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from scripts.microestados_aseeg import SFREQ, carregar_mat, gravacoes  # noqa: E402
from scripts.microestados_reatividade import PARAMS  # noqa: E402

OUT = ROOT / "runs" / "_microestados_vazamento"
N_SACOS, N_AMOSTRAS = 16, 256


def _norm(M):
    M = M - M.mean(1, keepdims=True)
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def sujeitos(raiz: Path, teste: bool = False):
    """Gravações na ordem do artigo, os sujeitos com EC e EO em ordem alfabética (a do .npz da reatividade) e o grupo."""
    lista = gravacoes(raiz)
    ec = {s for s, _, c, _ in lista if c == "EC"}
    eo = {s for s, _, c, _ in lista if c == "EO"}
    comuns = sorted(ec & eo)
    grupo = {s: g for s, g, _, _ in lista}
    y = np.array([grupo[s] for s in comuns]).astype(int)
    if teste:                                   # só para conferir o código num subconjunto: grupos fictícios
        y = (np.arange(len(comuns)) % 2).astype(int)
    return lista, comuns, y


def individuais(args):
    from src.microestados import kmeans_modificado, ordenar_por_canonicos, picos_gfp, preprocessar
    OUT.mkdir(parents=True, exist_ok=True)
    lista, comuns, y = sujeitos(Path(args.raiz), args.teste)
    t0 = time.time()
    ind = []
    for k_, (s, g, c, f) in enumerate(lista):
        x = preprocessar(carregar_mat(f), SFREQ)
        i, _ = picos_gfp(x)
        M, _, _ = kmeans_modificado(x[:, i].T, 4, n_init=10, rng=k_)          # igual ao microestados_aseeg
        ind.append(M)
    ind = np.stack(ind)
    M, _, gev = kmeans_modificado(ind.reshape(-1, ind.shape[-1]), 4, n_init=100, rng=0)
    modelos, _ = ordenar_por_canonicos(M)
    msg = f"{len(lista)} gravações, {len(comuns)} sujeitos com EC e EO ({int(y.sum())} pacientes); {time.time() - t0:.0f} s"
    ref = ROOT / "runs" / "_microestados_aseeg" / "mapas.npz"
    corr = np.full(4, np.nan)
    if ref.exists() and not args.teste:
        R = np.load(ref)["modelos"]
        corr = np.abs(np.sum(_norm(modelos) * _norm(R), 1))
        msg += (f"\ntemplates de todos refeitos aqui × os do artigo (mapas.npz): |r| = {', '.join(f'{c:.6f}' for c in corr)}; "
                f"maior diferença absoluta {np.abs(modelos - R).max():.2e}")
        modelos = R                                                             # a referência é o que o artigo usou
    np.savez(OUT / "individuais.npz", individuais=ind, sujeito=np.array([s for s, *_ in lista]),
             condicao=np.array([c for _, _, c, _ in lista]), modelos_todos=modelos, corr_ref=corr,
             comuns=np.array(comuns), y=y)
    print(msg, flush=True)
    (OUT / "individuais.txt").write_text(msg + "\n", encoding="utf-8")


def folds(args):
    SAI = OUT if args.templates == "fold" else OUT.with_name(OUT.name + "_sorteio")     # Controle 3 grava em pasta própria
    SAI.mkdir(parents=True, exist_ok=True)
    if not args.sem_gat:
        import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if args.sem_gat:
        from scripts.microestados_gat import logreg_prob             # o módulo só carrega o PyTorch dentro das funções da rede
    else:
        from scripts.microestados_gat import HP, logreg_prob, treinar_prever
        from src.data.graphs_v2 import complete_edge_index
    from src.microestados import (CLASSES, features_saco, kmeans_modificado, ordenar_por_canonicos, parametros,
                                  preparar_gravacao, preprocessar, retroajustar, sacos)
    if args.epocas and not args.sem_gat:
        HP["epochs"] = args.epocas
    z = np.load(OUT / "individuais.npz")
    ind, suj_rec, mod_todos = z["individuais"], [str(s) for s in z["sujeito"]], z["modelos_todos"]
    lista, comuns, y = sujeitos(Path(args.raiz), args.teste)
    assert comuns == [str(s) for s in z["comuns"]] and (y == z["y"]).all()
    S, C = len(comuns), ind.shape[-1]
    pos = {s: i for i, s in enumerate(comuns)}
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(np.zeros(S), y))
    a, b = (int(v) for v in args.folds.split("-"))
    fazer = [k for k in range(a, b + 1) if not (SAI / f"fold_{k:02d}.json").exists()]
    if not fazer:
        print("nada a fazer"); return
    dev = "sem rede" if args.sem_gat else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[vazamento] {time.strftime('%d/%m/%Y %H:%M')} folds {fazer[0]} a {fazer[-1]} ({len(fazer)}), {S} sujeitos, {dev}", flush=True)
    t0 = time.time()

    # 1) templates de cada fold: só os mapas individuais dos participantes de treino
    T, corr = {}, {}
    for k in fazer:
        if args.templates == "todos":                     # Controle 3: mesmos templates do artigo em todos os folds
            T[k], corr[k] = mod_todos, np.ones(4)
            continue
        treino = {comuns[i] for i in splits[k][0]}
        m = np.array([s in treino for s in suj_rec])
        Mk, _, _ = kmeans_modificado(ind[m].reshape(-1, C), 4, n_init=100, rng=0)
        modk, _ = ordenar_por_canonicos(Mk)
        R = np.abs(_norm(modk) @ _norm(mod_todos).T)
        if not (R.argmax(1) == np.arange(4)).all():       # a ordem pelos canônicos divergiu: alinha com os de todos
            from scipy.optimize import linear_sum_assignment
            lin, col = linear_sum_assignment(-R)
            modk = modk[lin[np.argsort(col)]]
            R = np.abs(_norm(modk) @ _norm(mod_todos).T)
        T[k], corr[k] = modk, np.diag(R)
    print(f"[vazamento] templates prontos ({time.time() - t0:.0f} s)", flush=True)

    # 2) rótulos, parâmetros e grafos por classe, gravação a gravação (o sinal é preparado uma vez só)
    nos = {k: np.full((4, S, 2, N_SACOS, C, 5), np.nan, np.float32) for k in fazer}
    are = {k: np.full((4, S, 2, N_SACOS, C * (C - 1) // 2, 7), np.nan, np.float32) for k in fazer}
    conc = {k: np.full((S, 2), np.nan) for k in fazer}
    par = {k: np.full((S, 2, len(PARAMS)), np.nan) for k in fazer}
    n_rec = 0
    for k_, (s, g, c, f) in enumerate(lista):
        if s not in pos:
            continue
        bruto = carregar_mat(f)
        x = preprocessar(bruto, SFREQ)
        prep = preparar_gravacao(bruto, SFREQ)
        lab0, _ = retroajustar(x, mod_todos)
        i, j = pos[s], ("EC", "EO").index(c)
        for k in fazer:
            lab, _ = retroajustar(x, T[k])
            conc[k][i, j] = float(np.mean(lab == lab0))
            p = parametros(lab, SFREQ, 4)
            par[k][i, j] = [p[q] for q in PARAMS]
            rng = np.random.default_rng([k, k_])
            for ci, cl in enumerate(CLASSES):
                idxs, _ = sacos(lab, cl, N_SACOS, N_AMOSTRAS, rng)
                if not idxs:
                    raise RuntimeError(f"sem amostras da classe {cl} em {s} {c}, fold {k}")
                feats = [features_saco(prep, ix) for ix in idxs]
                nos[k][ci, i, j] = np.stack([u for u, _ in feats])
                are[k][ci, i, j] = np.stack([v for _, v in feats])
        n_rec += 1
        if n_rec % 40 == 0:
            print(f"  {n_rec} gravações ({time.time() - t0:.0f} s)", flush=True)
    print(f"[vazamento] grafos prontos ({time.time() - t0:.0f} s)", flush=True)

    # 3) classificação por fold
    if not args.sem_gat:
        iu, ju = np.triu_indices(C, 1)
        pid = np.full((C, C), -1); pid[iu, ju] = np.arange(len(iu)); pid[ju, iu] = np.arange(len(iu))
        ei = complete_edge_index(C)
        dir2pair = torch.from_numpy(pid[ei[0].numpy(), ei[1].numpy()]).long().to(dev)
        ei = ei.to(dev)
    for k in fazer:
        t1 = time.time()
        tr, te = splits[k]
        assert np.isfinite(nos[k]).all() and np.isfinite(are[k]).all()
        res = {"fold": k, "corr": [float(v) for v in corr[k]],
               "conc_teste": float(conc[k][te].mean()), "conc_teste_min": float(conc[k][te].min()),
               "conc_treino": float(conc[k][tr].mean()), "auc": {}}
        for ci, cl in enumerate(CLASSES):
            N = nos[k][ci][:, 1] - nos[k][ci][:, 0]                 # reatividade: EO − EC, saco a saco
            A = are[k][ci][:, 1] - are[k][ci][:, 0]
            X = np.concatenate([N.mean(1).reshape(S, -1), A.mean(1).reshape(S, -1)], 1)
            pl = logreg_prob(X, y, tr, te)
            res["auc"][cl] = {"logreg": float(roc_auc_score(y[te], pl))}
            if not args.sem_gat:
                pr, _, _ = treinar_prever(N, A, y, tr, te, seed=1000 * ci + k, dev=dev, ei=ei, dir2pair=dir2pair, sal=False)
                res["auc"][cl]["gat"] = float(roc_auc_score(y[te], pr))
        X12 = np.nan_to_num(par[k][:, 1] - par[k][:, 0])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X12[tr], y[tr])
        res["auc12"] = float(roc_auc_score(y[te], clf.predict_proba(X12[te])[:, 1]))
        res["par_nan"] = int(np.isnan(par[k]).sum())
        tmp = SAI / f"fold_{k:02d}.tmp"
        tmp.write_text(json.dumps(res), encoding="utf-8")
        tmp.replace(SAI / f"fold_{k:02d}.json")
        print(f"  fold {k + 1:2d}/25: rótulos iguais no teste {res['conc_teste']:.3f} | "
              + " ".join(f"{cl} {res['auc'][cl].get('gat', float('nan')):.3f}/{res['auc'][cl]['logreg']:.3f}" for cl in CLASSES)
              + f" | 12 parâmetros {res['auc12']:.3f} ({time.time() - t1:.0f} s)", flush=True)
    print(f"[vazamento] fim em {(time.time() - t0) / 60:.1f} min", flush=True)


def resumir(args):
    import csv
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scripts.microestados_gat import nb_ttest
    from scripts.microestados_reatividade import aucs
    z = np.load(OUT / "individuais.npz")
    comuns, y = [str(s) for s in z["comuns"]], z["y"].astype(int)
    S = len(y)
    Fs = [json.loads((OUT / f"fold_{k:02d}.json").read_text(encoding="utf-8")) for k in range(25) if (OUT / f"fold_{k:02d}.json").exists()]
    ks = np.array([f["fold"] for f in Fs])
    R = []
    pr = lambda s="": (R.append(s), print(s))
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"
    dp = lambda d: "%+.3f (%.3f)" % nb_ttest(np.asarray(d), S * 0.8, S * 0.2)
    pr("# Controle de vazamento: templates estimados só com os participantes de treino (ASEEG)\n")
    pr(f"{S} sujeitos com as duas condições ({int(y.sum())} pacientes), partições da Tabela 3; {len(Fs)}/25 folds. Em cada fold, o segundo "
       "k-means usa só os mapas individuais dos participantes de treino. Plano fixado antes de rodar.\n")
    if (OUT / "individuais.txt").exists():
        pr((OUT / "individuais.txt").read_text(encoding="utf-8").strip() + "\n")
    C = np.array([f["corr"] for f in Fs])
    pr("## (a) Templates do fold × templates de todos os participantes\n")
    pr("| classe | \\|r\\| médio | mínimo entre os folds |")
    pr("|---|---|---|")
    for j, cl in enumerate("ABCD"):
        pr(f"| {cl} | {C[:, j].mean():.4f} | {C[:, j].min():.4f} |")
    ct = np.array([f["conc_teste"] for f in Fs]); cm = np.array([f["conc_teste_min"] for f in Fs])
    pr("\n## (b) Amostras com o mesmo rótulo nos dois casos\n")
    pr(f"Participantes de teste: média {100 * ct.mean():.1f}% (fold com menor média {100 * ct.min():.1f}%; gravação com menor concordância "
       f"{100 * cm.min():.1f}%). Participantes de treino: {100 * np.mean([f['conc_treino'] for f in Fs]):.1f}%.\n")
    pr("## (c) Reatividade por classe: grafos refeitos com os templates de cada fold\n")
    pr("AUC por fold, média ± DP. 'Artigo': templates de todos os participantes (runs/_microestados_gat_reatividade). A diferença inclui, "
       "além dos templates, o novo sorteio dos sacos e do treino.\n")
    pr("| classe | GATv2, artigo | GATv2, aninhado | diferença (p) | logística, artigo | logística, aninhado | diferença (p) |")
    pr("|---|---|---|---|---|---|---|")
    base = ROOT / "runs" / "_microestados_gat_reatividade"
    for cl in "ABCD":
        lin = [cl]
        for mod in ("gat", "logreg"):
            o = aucs(base, "REAT", cl, mod)
            n = np.array([f["auc"][cl][mod] for f in Fs])
            lin += [ms(o[ks]) if len(o) == 25 else "n/d", ms(n), dp(n - o[ks]) if len(o) == 25 else "n/d"]
        pr("| " + " | ".join(lin) + " |")
    med = {mod: np.mean([[f["auc"][cl][mod] for f in Fs] for cl in "ABCD"], 0) for mod in ("gat", "logreg")}
    ori = {mod: np.mean([aucs(base, "REAT", cl, mod)[ks] for cl in "ABCD"], 0) for mod in ("gat", "logreg")}
    pr(f"\nMédia das quatro classes, aninhado − artigo: GATv2 {dp(med['gat'] - ori['gat'])}; logística {dp(med['logreg'] - ori['logreg'])}.\n")
    # (d) 12 parâmetros: o original refeito aqui com o mesmo código do microestados_reatividade
    n12 = np.array([f["auc12"] for f in Fs])
    arq = ROOT / "runs" / "_microestados_aseeg" / "parametros.csv"
    pr("## (d) Logística na mudança dos 12 parâmetros de microestado\n")
    if arq.exists():
        with open(arq, encoding="utf-8") as fh:
            L = list(csv.DictReader(fh))
        tab = {(l["sujeito"], l["condicao"]): [float(l[q]) for q in PARAMS] for l in L}
        X = np.array([np.subtract(tab[(s, "EO")], tab[(s, "EC")]) for s in comuns])
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(np.zeros(S), y))
        o12 = []
        for tr, te in splits:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[tr], y[tr])
            o12.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
        o12 = np.array(o12)[ks]
        pr(f"Artigo (templates de todos): {ms(o12)}. Aninhado: {ms(n12)}. Diferença: {dp(n12 - o12)}. "
           f"Aninhado contra o acaso: p = {nb_ttest(n12 - 0.5, S * 0.8, S * 0.2)[1]:.4f}.")
    else:
        pr(f"Aninhado: {ms(n12)} (parametros.csv do artigo não encontrado para comparar).")
    # (e) Controle 3: templates de todos os participantes com os mesmos sorteios por fold (separa templates de sorteio)
    SOR = OUT.with_name(OUT.name + "_sorteio")
    if all((SOR / f"fold_{k:02d}.json").exists() for k in range(25)) and len(Fs) == 25:
        P = [json.loads((SOR / f"fold_{k:02d}.json").read_text(encoding="utf-8")) for k in range(25)]
        pr("\n## (e) Controle 3: templates de todos os participantes com os mesmos sorteios por fold (só a logística)\n")
        pr("Separa o efeito dos templates do efeito do novo sorteio dos grafos. 'Novo sorteio': templates do artigo, sorteios do Controle 2.\n")
        pr("| classe | artigo (sorteio original) | templates de todos, novo sorteio | templates aninhados, novo sorteio | "
           "novo sorteio − artigo (p) | aninhado − todos, mesmo sorteio (p) |")
        pr("|---|---|---|---|---|---|")
        col = {"o": [], "s": [], "n": []}
        for cl in "ABCD":
            o = aucs(base, "REAT", cl, "logreg")
            sr = np.array([f["auc"][cl]["logreg"] for f in P]); n = np.array([f["auc"][cl]["logreg"] for f in Fs])
            col["o"].append(o); col["s"].append(sr); col["n"].append(n)
            pr(f"| {cl} | {ms(o)} | {ms(sr)} | {ms(n)} | {dp(sr - o)} | {dp(n - sr)} |")
        o, sr, n = (np.mean(col[k], 0) for k in ("o", "s", "n"))
        pr(f"| média | {ms(o)} | {ms(sr)} | {ms(n)} | {dp(sr - o)} | {dp(n - sr)} |")
        pr(f"\nRótulos iguais aos do artigo no Controle 3 (deve ser 100%): {100 * np.mean([f['conc_teste'] for f in P]):.1f}%.")
    (OUT / "resumo.md").write_text("\n".join(R) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--etapa", required=True, choices=("individuais", "folds", "resumir"))
    p.add_argument("--raiz", default=str(ROOT))
    p.add_argument("--folds", default="0-24")
    p.add_argument("--epocas", type=int, default=None, help="só para conferir o código")
    p.add_argument("--teste", action="store_true", help="grupos fictícios, para conferir o código num subconjunto")
    p.add_argument("--templates", default="fold", choices=("fold", "todos"),
                   help="'todos': Controle 3, templates de todos os participantes com os mesmos sorteios por fold (grava em _sorteio)")
    p.add_argument("--sem-gat", action="store_true", help="só a logística (não carrega o PyTorch)")
    args = p.parse_args()
    {"individuais": individuais, "folds": folds, "resumir": resumir}[args.etapa](args)


if __name__ == "__main__":
    main()
