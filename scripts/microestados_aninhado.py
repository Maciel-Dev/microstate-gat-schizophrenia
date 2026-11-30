"""Análise principal com templates aninhados (ASEEG): nenhum dado dos participantes de teste entra nos templates.

    python -m scripts.microestados_vazamento --etapa individuais      # mapas individuais (já feito no controle)
    python -m scripts.microestados_aninhado --etapa folds --folds 0-12
    python -m scripts.microestados_aninhado --etapa folds --folds 13-24
    python -m scripts.microestados_aninhado --etapa interno --folds 0-6   # só CPU; para a regularização da logística
    python -m scripts.microestados_aninhado --etapa resumir

Desenho (plano fixado no documento de trabalho em 29/11/2026, 21h30, antes de rodar):
  validação cruzada por participante (97 com EC e EO; 5 × 5-fold, as partições da Tabela 3)
    → participantes de treino → segundo k-means nos mapas individuais deles → templates do fold (fixos)
    → os MESMOS templates retroajustam as gravações de treino e de teste
    → grafos de treino treinam os modelos; grafos de teste só avaliam.

Em cada fold os grafos A, B, C, D e 'qualquer' são sorteados de novo (16 de 2 s por gravação), com as sementes
do Controle 2 (scripts/microestados_vazamento.py): os grafos por classe são idênticos aos de lá. As janelas
contíguas não dependem dos templates e são as do artigo (data_processed/aseeg_grafos_janela_97.npz, cópia das
janelas de EC e EO do aseeg_grafos_reatividade.npz).

Treinos por fold (GATv2 de hiperparâmetros fixos e logística, como no artigo):
  EC e EO × (A, B, C, D, qualquer, janela); REAT × qualquer; ECEO × qualquer.
A reatividade por classe (REAT × A..D) com a rede já está no Controle 2, com os mesmos grafos; aqui só a
logística é refeita, para conferir que os dois coincidem.

Saídas em runs/_microestados_aninhado/: fold_XX.npz (probabilidades por participante de teste, saliência,
medidas médias por participante em cada configuração, parâmetros, templates), fold_XX.json (AUCs, para acompanhar) e,
na etapa resumir, resumo.md. Retoma de onde parou; faixas de folds podem rodar em processos separados.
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

from scripts.microestados_aseeg import SFREQ, carregar_mat  # noqa: E402
from scripts.microestados_reatividade import PARAMS  # noqa: E402
from scripts.microestados_vazamento import N_AMOSTRAS, N_SACOS, _norm, sujeitos  # noqa: E402

VAZ = ROOT / "runs" / "_microestados_vazamento"
OUT = ROOT / "runs" / "_microestados_aninhado"
CONFS = ("A", "B", "C", "D", "qualquer")                # configurações que dependem dos templates
CONDS = ("EC", "EO")
# tarefa → índice fixo para a semente do treino (semente = 1000 * índice + fold)
TAREFAS = [f"{c}__{g}" for c in CONDS for g in CONFS + ("janela",)] + ["REAT__qualquer", "ECEO__qualquer"]
COM_SALIENCIA = {f"{c}__{g}" for c in CONDS for g in CONFS} | {"REAT__qualquer"}


def templates_do_fold(ind, suj_rec, treino, mod_todos):
    """Segundo k-means só com os mapas individuais dos participantes de treino; classes na ordem A–D."""
    from src.microestados import kmeans_modificado, ordenar_por_canonicos
    C = ind.shape[-1]
    m = np.array([s in treino for s in suj_rec])
    Mk, _, _ = kmeans_modificado(ind[m].reshape(-1, C), 4, n_init=100, rng=0)
    modk, _ = ordenar_por_canonicos(Mk)
    R = np.abs(_norm(modk) @ _norm(mod_todos).T)
    if not (R.argmax(1) == np.arange(4)).all():           # a ordem pelos canônicos divergiu: alinha com os de todos
        from scipy.optimize import linear_sum_assignment
        lin, col = linear_sum_assignment(-R)
        modk = modk[lin[np.argsort(col)]]
        R = np.abs(_norm(modk) @ _norm(mod_todos).T)
    return modk, np.diag(R)


def folds(args):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scripts.microestados_gat import HP, logreg_prob, treinar_prever
    from src.data.graphs_v2 import complete_edge_index
    from src.microestados import CLASSES, features_saco, parametros, preparar_gravacao, preprocessar, retroajustar, sacos
    if args.epocas:
        HP["epochs"] = args.epocas
    assert HP["conv"] == "gatv2"
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(VAZ / "individuais.npz")
    ind, suj_rec, mod_todos = z["individuais"], [str(s) for s in z["sujeito"]], z["modelos_todos"]
    lista, comuns, y = sujeitos(Path(args.raiz), args.teste)
    assert comuns == [str(s) for s in z["comuns"]] and (y == z["y"]).all()
    S, C = len(comuns), ind.shape[-1]
    pos = {s: i for i, s in enumerate(comuns)}
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(np.zeros(S), y))
    a, b = (int(v) for v in args.folds.split("-"))
    fazer = [k for k in range(a, b + 1) if not (OUT / f"fold_{k:02d}.npz").exists()]
    if not fazer:
        print("nada a fazer"); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[aninhado] {time.strftime('%d/%m/%Y %H:%M')} folds {fazer[0]} a {fazer[-1]} ({len(fazer)}), {S} sujeitos, {dev}", flush=True)
    t0 = time.time()

    # janelas contíguas: não dependem dos templates; as mesmas do artigo
    Nj, Aj = {}, {}
    if not args.teste:
        zj = np.load(args.grafos_janela)
        for c in CONDS:
            m = zj["condicao"] == c
            assert [str(s) for s in zj["sujeito"][m]] == comuns and (zj["grupo"][m].astype(int) == y).all()
            Nj[c], Aj[c] = zj["nos_janela"][m], zj["arestas_janela"][m]

    # 1) templates de cada fold: só os mapas individuais dos participantes de treino
    T, corr = {}, {}
    for k in fazer:
        T[k], corr[k] = templates_do_fold(ind, suj_rec, {comuns[i] for i in splits[k][0]}, mod_todos)
    print(f"[aninhado] templates prontos ({time.time() - t0:.0f} s)", flush=True)

    # 2) retroajuste com os templates do fold, parâmetros e grafos, gravação a gravação (o sinal é preparado uma vez)
    nG = len(CONFS)
    nos = {k: np.full((nG, S, 2, N_SACOS, C, 5), np.nan, np.float32) for k in fazer}
    are = {k: np.full((nG, S, 2, N_SACOS, C * (C - 1) // 2, 7), np.nan, np.float32) for k in fazer}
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
        i, j = pos[s], CONDS.index(c)
        for k in fazer:
            lab, _ = retroajustar(x, T[k])
            conc[k][i, j] = float(np.mean(lab == lab0))
            p = parametros(lab, SFREQ, 4)
            par[k][i, j] = [p[q] for q in PARAMS]
            rng = np.random.default_rng([k, k_])          # mesma semente e mesma ordem (A, B, C, D) do Controle 2
            for ci, cl in enumerate(CONFS):               # 'qualquer' vem depois, na mesma sequência
                idxs, _ = sacos(lab, cl, N_SACOS, N_AMOSTRAS, rng)
                if not idxs:
                    raise RuntimeError(f"sem amostras da configuração {cl} em {s} {c}, fold {k}")
                feats = [features_saco(prep, ix) for ix in idxs]
                nos[k][ci, i, j] = np.stack([u for u, _ in feats])
                are[k][ci, i, j] = np.stack([v for _, v in feats])
        n_rec += 1
        if n_rec % 40 == 0:
            print(f"  {n_rec} gravações ({time.time() - t0:.0f} s)", flush=True)
    print(f"[aninhado] grafos prontos ({time.time() - t0:.0f} s)", flush=True)
    assert CONFS[:4] == CLASSES

    # 3) treino e avaliação por fold
    iu, ju = np.triu_indices(C, 1)
    pid = np.full((C, C), -1); pid[iu, ju] = np.arange(len(iu)); pid[ju, iu] = np.arange(len(iu))
    ei = complete_edge_index(C)
    dir2pair = torch.from_numpy(pid[ei[0].numpy(), ei[1].numpy()]).long().to(dev)
    ei = ei.to(dev)
    lin = lambda N, A: np.concatenate([N.mean(1).reshape(S, -1), A.mean(1).reshape(S, -1)], 1)
    for k in fazer:
        t1 = time.time()
        tr, te = splits[k]
        assert np.isfinite(nos[k]).all() and np.isfinite(are[k]).all()
        dados = {}
        for j, c in enumerate(CONDS):
            for ci, cfg in enumerate(CONFS):
                dados[f"{c}__{cfg}"] = (nos[k][ci][:, j], are[k][ci][:, j])
            if c in Nj:
                dados[f"{c}__janela"] = (Nj[c], Aj[c])
        q = CONFS.index("qualquer")
        dados["REAT__qualquer"] = (nos[k][q][:, 1] - nos[k][q][:, 0], are[k][q][:, 1] - are[k][q][:, 0])
        dados["ECEO__qualquer"] = (np.concatenate([nos[k][q][:, 0], nos[k][q][:, 1]], -1),
                                   np.concatenate([are[k][q][:, 0], are[k][q][:, 1]], -1))
        guarda = {"tr": tr, "te": te, "T": T[k], "corr": corr[k], "conc": conc[k], "par": par[k],
                  # médias por participante de todas as configurações: (configuração, condição, participante, medida)
                  "Xm": np.stack([np.stack([lin(nos[k][ci][:, j], are[k][ci][:, j]) for j in range(2)]) for ci in range(nG)]).astype(np.float32)}
        res = {"fold": k, "corr": [float(v) for v in corr[k]], "conc_teste": float(conc[k][te].mean()),
               "conc_teste_min": float(conc[k][te].min()), "conc_treino": float(conc[k][tr].mean()), "auc": {}}
        for ti, nome in enumerate(TAREFAS):
            if nome not in dados:
                continue
            N, A = dados[nome]
            sal = nome in COM_SALIENCIA
            pr, sn, sa = treinar_prever(N, A, y, tr, te, seed=1000 * ti + k, dev=dev, ei=ei, dir2pair=dir2pair, sal=sal)
            pl = logreg_prob(lin(N, A), y, tr, te)
            guarda[f"pg__{nome}"], guarda[f"pl__{nome}"] = pr, pl
            if sal:
                for tipo, rot in (("treinado", "tr"), ("aleatorio", "al")):
                    guarda[f"sn_{rot}__{nome}"] = sn[tipo].astype(np.float32)
                    guarda[f"sa_{rot}__{nome}"] = sa[tipo].astype(np.float32)
            res["auc"][nome] = {"gat": float(roc_auc_score(y[te], pr)), "logreg": float(roc_auc_score(y[te], pl))}
        for ci, cl in enumerate(CLASSES):                 # reatividade por classe: só a logística, para conferir com o Controle 2
            pl = logreg_prob(lin(nos[k][ci][:, 1] - nos[k][ci][:, 0], are[k][ci][:, 1] - are[k][ci][:, 0]), y, tr, te)
            guarda[f"pl__REAT__{cl}"] = pl
            res["auc"][f"REAT__{cl}"] = {"logreg": float(roc_auc_score(y[te], pl))}
        X12 = np.nan_to_num(par[k][:, 1] - par[k][:, 0])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X12[tr], y[tr])
        guarda["p12"] = clf.predict_proba(X12[te])[:, 1]
        res["auc12"] = float(roc_auc_score(y[te], guarda["p12"]))
        tmp = OUT / f"fold_{k:02d}.tmp.npz"
        np.savez_compressed(tmp, **guarda)
        tmp.replace(OUT / f"fold_{k:02d}.npz")
        (OUT / f"fold_{k:02d}.json").write_text(json.dumps(res), encoding="utf-8")
        g = lambda n: (f"{res['auc'][n]['gat']:.3f}/{res['auc'][n]['logreg']:.3f}" if n in res["auc"] else "—")
        print(f"  fold {k + 1:2d}/25: REAT {g('REAT__qualquer')} | EC {g('EC__qualquer')} | EO {g('EO__qualquer')} | "
              f"ECEO {g('ECEO__qualquer')} | rótulos iguais no teste {res['conc_teste']:.3f} ({time.time() - t1:.0f} s)", flush=True)
    print(f"[aninhado] fim em {(time.time() - t0) / 60:.1f} min", flush=True)


def interno(args):
    """Templates e grafos dentro de cada partição interna do treino (para a escolha da regularização da logística).

    A logística escolhe C por validação cruzada interna (4 partições estratificadas, sem embaralhar, as mesmas da
    LogisticRegressionCV(cv=4)). Para que os participantes da validação interna também não entrem nos templates,
    aqui os templates saem só dos participantes de treino de cada partição interna, e as gravações dos participantes
    de treino do fold são retroajustadas e viram grafos com eles. Só CPU (não carrega o PyTorch).
    Saída: interno_KK_I.npz com a média por participante de cada configuração (NaN fora do treino do fold).
    """
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
    from src.microestados import features_saco, preparar_gravacao, preprocessar, retroajustar, sacos
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(VAZ / "individuais.npz")
    ind, suj_rec, mod_todos = z["individuais"], [str(s) for s in z["sujeito"]], z["modelos_todos"]
    lista, comuns, y = sujeitos(Path(args.raiz), args.teste)
    assert comuns == [str(s) for s in z["comuns"]] and (y == z["y"]).all()
    S, C = len(comuns), ind.shape[-1]
    pos = {s: i for i, s in enumerate(comuns)}
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(np.zeros(S), y))
    a, b = (int(v) for v in args.folds.split("-"))
    pares = []                                            # (fold, partição interna, treino interno, treino do fold)
    for k in range(a, b + 1):
        tr = splits[k][0]
        for i, (itr, _) in enumerate(StratifiedKFold(n_splits=4).split(np.zeros(len(tr)), y[tr])):
            if not (OUT / f"interno_{k:02d}_{i}.npz").exists():
                pares.append((k, i, tr[itr], tr))
    if not pares:
        print("nada a fazer"); return
    print(f"[interno] {time.strftime('%d/%m/%Y %H:%M')} folds {a} a {b}: {len(pares)} partições internas, {S} sujeitos", flush=True)
    t0 = time.time()
    T = {(k, i): templates_do_fold(ind, suj_rec, {comuns[j] for j in itr}, mod_todos)[0] for k, i, itr, _ in pares}
    print(f"[interno] templates prontos ({time.time() - t0:.0f} s)", flush=True)
    nG, F = len(CONFS), C * 5 + (C * (C - 1) // 2) * 7
    X = {(k, i): np.full((nG, 2, S, F), np.nan, np.float32) for k, i, _, _ in pares}
    no_treino = {(k, i): set(int(v) for v in tr) for k, i, _, tr in pares}
    n_rec = 0
    for k_, (s, g, c, f) in enumerate(lista):
        if s not in pos:
            continue
        i_s, j = pos[s], CONDS.index(c)
        quais = [ki for ki in X if i_s in no_treino[ki]]
        if quais:
            bruto = carregar_mat(f)
            x = preprocessar(bruto, SFREQ)
            prep = preparar_gravacao(bruto, SFREQ)
            for (k, i) in quais:
                lab, _ = retroajustar(x, T[(k, i)])
                rng = np.random.default_rng([k, k_, i + 1])
                for ci, cl in enumerate(CONFS):
                    idxs, _ = sacos(lab, cl, N_SACOS, N_AMOSTRAS, rng)
                    if not idxs:
                        raise RuntimeError(f"sem amostras da configuração {cl} em {s} {c}, fold {k}, interna {i}")
                    feats = [features_saco(prep, ix) for ix in idxs]
                    X[(k, i)][ci, j, i_s] = np.concatenate([np.mean([u for u, _ in feats], 0).ravel(), np.mean([v for _, v in feats], 0).ravel()])
        n_rec += 1
        if n_rec % 40 == 0:
            print(f"  {n_rec} gravações ({time.time() - t0:.0f} s)", flush=True)
    for (k, i), v in X.items():
        tr = np.array(sorted(no_treino[(k, i)]))
        assert np.isfinite(v[:, :, tr]).all()
        tmp = OUT / f"interno_{k:02d}_{i}.tmp.npz"
        np.savez_compressed(tmp, Xm=v, T=T[(k, i)], tr=tr)
        tmp.replace(OUT / f"interno_{k:02d}_{i}.npz")
    print(f"[interno] fim em {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--etapa", required=True, choices=("folds", "interno", "resumir"))
    p.add_argument("--raiz", default=str(ROOT))
    p.add_argument("--folds", default="0-24")
    p.add_argument("--grafos-janela", dest="grafos_janela", default=str(ROOT / "data_processed" / "aseeg_grafos_janela_97.npz"),
                   help="grafos de janelas contíguas (EC e EO) dos 97 participantes; os mesmos do aseeg_grafos_reatividade.npz")
    p.add_argument("--epocas", type=int, default=None, help="só para conferir o código")
    p.add_argument("--teste", action="store_true", help="grupos fictícios e sem janelas, para conferir o código num subconjunto")
    p.add_argument("--logistica", default=None, choices=("externa", "interna"),
                   help="resumir: C da logística com os templates do fold (externa) ou de cada partição interna (interna)")
    args = p.parse_args()
    if args.etapa == "folds":
        folds(args)
    elif args.etapa == "interno":
        interno(args)
    else:
        from scripts.microestados_aninhado_resumo import resumir
        resumir(args)


if __name__ == "__main__":
    main()
