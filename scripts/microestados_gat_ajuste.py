"""Caminho A, análise de sensibilidade: GAT com hiperparâmetros escolhidos por validação cruzada aninhada.

    python -m scripts.microestados_gat_ajuste --cronometrar --cond REAT
    python -m scripts.microestados_gat_ajuste --cond REAT --folds 0-12
    python -m scripts.microestados_gat_ajuste --diagnostico
    python -m scripts.microestados_gat_ajuste --cond EO --arquitetura transformer
    python -m scripts.microestados_gat_ajuste --cond REAT --arquitetura transformer --classe A
    python -m scripts.microestados_gat_ajuste --resumir

Pergunta: a rede com hiperparâmetros fixos (HP do microestados_gat) fica aquém do que uma rede ajustada
alcançaria? Dados: os 97 sujeitos do ASEEG com as duas condições, grafos 'qualquer', entradas EC, EO,
REAT (EO − EC) e ECEO (as duas concatenadas). As partições externas são as mesmas da Tabela 3 do artigo
(5 × 5-fold estratificado, random_state=0), de modo que a comparação com a rede fixa e com a logística é
pareada por fold.

Para cada fold externo: 3-fold interno estratificado nos sujeitos de treino; cada configuração da lista
CONFIGS (fixa, a primeira é a de antes) recebe a AUC interna média por sujeito; vence a maior (empate: a de
menor índice); a vencedora é treinada de novo em todo o treino e avaliada no teste externo. O teste externo
nunca entra na escolha.

A lista inclui a média de sacos: m = 1 usa os 16 grafos de 2 s de cada sujeito (como antes); m = 4 e
m = 16 fazem a média dos atributos de 4 ou 16 sacos antes de montar o grafo (4 grafos de 8 s, ou 1 grafo
de 32 s por sujeito). A logística já trabalha com a média dos 16.

Três análises vieram depois do ajuste, todas nas mesmas 25 partições e todas posteriores aos resultados:

--diagnostico: logística com subconjuntos das medidas (só nós, só arestas, nós e força do nó), para
localizar de onde vem a vantagem do modelo linear. Grava diagnostico.csv.

--arquitetura transformer: a rede fixa (configuração c0) com a camada GATv2Conv trocada por
TransformerConv (Shi et al., 2021), em que o atributo da aresta entra também na mensagem; no GATv2 ele só
entra no coeficiente de atenção. Sem busca. Grava <cond>_transformer/folds.csv.

--classe A|B|C|D (com --arquitetura): a mesma rede nos grafos de um microestado, para repetir a
comparação entre classes do secundário (b) da reatividade. Grava <cond>_transformer_<classe>/folds.csv.

As sementes dependem só do fold (e da configuração), então rodar faixas de folds em processos separados
dá o mesmo resultado.

Saída: <saida>/folds.csv (uma linha por fold, gravada na hora; retoma de onde parou) e, com --resumir,
runs/_microestados_gat_ajuste/resumo.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIXOS = dict(heads=4, node_emb=8, smooth=0.1)
#          m   hidden layers dropout  wd     lr    epochs batch
CONFIGS = [
    dict(m=1, hidden=32, layers=2, dropout=0.3, wd=1e-2, lr=1e-3, epochs=40, batch=64),   # 0: a de antes
    dict(m=1, hidden=16, layers=1, dropout=0.5, wd=1e-1, lr=1e-3, epochs=40, batch=64),
    dict(m=4, hidden=32, layers=2, dropout=0.3, wd=1e-2, lr=1e-3, epochs=40, batch=32),
    dict(m=4, hidden=16, layers=1, dropout=0.5, wd=1e-1, lr=1e-3, epochs=40, batch=32),
    dict(m=4, hidden=32, layers=2, dropout=0.5, wd=1e-1, lr=3e-3, epochs=40, batch=32),
    dict(m=4, hidden=16, layers=2, dropout=0.3, wd=1e-2, lr=3e-3, epochs=40, batch=32),
    dict(m=16, hidden=32, layers=2, dropout=0.3, wd=1e-2, lr=1e-3, epochs=80, batch=16),
    dict(m=16, hidden=16, layers=1, dropout=0.5, wd=1e-1, lr=1e-3, epochs=80, batch=16),
    dict(m=16, hidden=32, layers=2, dropout=0.5, wd=1e-1, lr=3e-3, epochs=80, batch=16),
    dict(m=16, hidden=16, layers=2, dropout=0.3, wd=1e-2, lr=3e-3, epochs=80, batch=16),
]
ARQUIVO = {"REAT": "aseeg_grafos_reatividade.npz", "EC": "aseeg_grafos_reatividade.npz", "EO": "aseeg_grafos_reatividade.npz",
           "ECEO": "aseeg_grafos_reatividade_eceo.npz"}
PASTA_FIXA = {"REAT": "_microestados_gat_reatividade", "EC": "_microestados_gat_reatividade_ref", "EO": "_microestados_gat_reatividade_ref",
              "ECEO": "_microestados_gat_reatividade_eceo"}
NOME = {"EC": "só olhos fechados", "EO": "só olhos abertos", "REAT": "reatividade (EO − EC)", "ECEO": "EC e EO concatenados"}


def media_de_sacos(X: np.ndarray, m: int) -> np.ndarray:
    """(S, K, ...) → (S, K // m, ...): média de grupos consecutivos de m sacos."""
    S, K = X.shape[:2]
    return X.reshape(S, K // m, m, *X.shape[2:]).mean(2)


def treinar(N, A, y, tr, te, hp, seed, dev, ei, dir2pair) -> np.ndarray:
    """Como treinar_prever do microestados_gat, com hiperparâmetros em hp e sem saliência."""
    import torch
    import torch.nn.functional as F
    from scripts.microestados_gat import grafo
    from src.models import GATv2Net
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N, A = media_de_sacos(N, hp["m"]), media_de_sacos(A, hp["m"])
    S, K, C, Fn = N.shape
    Fe = A.shape[-1]
    mu_n, sd_n = N[tr].mean((0, 1)), N[tr].std((0, 1)) + 1e-6
    mu_e, sd_e = A[tr].mean((0, 1, 2)), A[tr].std((0, 1, 2)) + 1e-6
    Nt = torch.from_numpy(((N - mu_n) / sd_n).astype(np.float32)).to(dev)
    At = torch.from_numpy(((A - mu_e) / sd_e).astype(np.float32)).to(dev)
    Af = None
    if hp.get("leitura_arestas"):                                       # medidas de conexão do grafo, lidas direto na saída:
        mu2, sd2 = A[tr].mean((0, 1)), A[tr].std((0, 1)) + 1e-6         # padronizadas por conexão e por medida, só com o treino
        Af = torch.from_numpy(((A - mu2) / sd2).astype(np.float32).reshape(S, K, -1)).to(dev)
    modelo = GATv2Net(in_dim=Fn, edge_dim=Fe, n_nodes=C, hidden_dim=hp["hidden"], n_heads=FIXOS["heads"], n_layers=hp["layers"],
                      dropout=hp["dropout"], node_emb_dim=FIXOS["node_emb"], readout="flatten", conv=hp.get("conv", "gatv2"),
                      edge_readout_dim=0 if Af is None else Af.shape[-1]).to(dev)
    opt = torch.optim.AdamW(modelo.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    pares = np.array([(s, k) for s in tr for k in range(K)])
    passos = int(np.ceil(len(pares) / hp["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=hp["epochs"] * passos, pct_start=0.1)
    yt = torch.from_numpy(y.astype(np.int64)).to(dev)
    for _ in range(hp["epochs"]):
        modelo.train()
        ordem = rng.permutation(len(pares))
        for a in range(0, len(ordem), hp["batch"]):
            pb = pares[ordem[a:a + hp["batch"]]]
            if len(pb) < 2:
                continue
            s_, k_ = torch.from_numpy(pb[:, 0]).to(dev), torch.from_numpy(pb[:, 1]).to(dev)
            x, e, b, ea = grafo(Nt[s_, k_], At[s_, k_], ei, dir2pair)
            loss = F.cross_entropy(modelo(x, e, b, ea, None if Af is None else Af[s_, k_]), yt[s_], label_smoothing=FIXOS["smooth"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step(); sched.step()
    modelo.eval()
    prob = np.zeros(len(te))
    with torch.no_grad():
        for j, s in enumerate(te):
            x, e, b, ea = grafo(Nt[s], At[s], ei, dir2pair)
            prob[j] = float(torch.softmax(modelo(x, e, b, ea, None if Af is None else Af[s]), -1)[:, 1].mean())
    return prob


def preparar(cond: str, cfg: str = "qualquer"):
    import torch
    from sklearn.model_selection import RepeatedStratifiedKFold
    from src.data.graphs_v2 import complete_edge_index
    z = np.load(ROOT / "data_processed" / ARQUIVO[cond])
    m = z["condicao"] == cond
    y = z["grupo"][m].astype(int)
    N, A = z[f"nos_{cfg}"][m], z[f"arestas_{cfg}"][m]
    C = N.shape[2]
    iu, ju = np.triu_indices(C, 1)
    pid = np.full((C, C), -1); pid[iu, ju] = np.arange(len(iu)); pid[ju, iu] = np.arange(len(iu))
    ei = complete_edge_index(C)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dir2pair = torch.from_numpy(pid[ei[0].numpy(), ei[1].numpy()]).long().to(dev)
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(np.zeros(len(y)), y))
    return N, A, y, splits, dev, ei.to(dev), dir2pair


def rodar(args):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    if args.classe != "qualquer" and not args.arquitetura:
        raise SystemExit("--classe só vale com --arquitetura (a rede fixa por classe está em microestados_reatividade)")
    N, A, y, splits, dev, ei, dir2pair = preparar(args.cond, args.classe)
    out = ROOT / (args.saida or f"runs/_microestados_gat_ajuste/{args.cond}")
    out.mkdir(parents=True, exist_ok=True)
    arq = out / "folds.csv"
    feitos = set()
    if arq.exists():
        with open(arq, encoding="utf-8") as fh:
            feitos = {int(l["fold"]) for l in csv.DictReader(fh)}
    a, b = (int(v) for v in args.folds.split("-"))
    print(f"[ajuste] {args.cond}: {len(y)} sujeitos ({int(y.sum())} pacientes), folds {a} a {b}, {len(CONFIGS)} configurações, {dev}", flush=True)

    if args.arquitetura:
        hp = CONFIGS[0] | {"conv": "transformer"} | ({"leitura_arestas": True} if args.arquitetura == "transformer_arestas" else {})
        out = ROOT / f"runs/_microestados_gat_ajuste/{args.cond}_{args.arquitetura}{'' if args.classe == 'qualquer' else '_' + args.classe}"
        out.mkdir(parents=True, exist_ok=True)
        arq = out / "folds.csv"
        feitos = set()
        if arq.exists():
            with open(arq, encoding="utf-8") as fh:
                feitos = {int(l["fold"]) for l in csv.DictReader(fh)}
        if args.cronometrar:
            tr, _ = splits[0]
            itr, ite = next(StratifiedKFold(3, shuffle=True, random_state=1000).split(tr, y[tr]))
            t0 = time.time()
            p = treinar(N, A, y, tr[itr], tr[ite], hp, 1, dev, ei, dir2pair)
            print(f"  {hp}: {time.time() - t0:.1f} s, AUC interna {roc_auc_score(y[tr[ite]], p):.3f}", flush=True)
            return
        for k in range(a, b + 1):
            if k in feitos:
                continue
            t0 = time.time()
            tr, te = splits[k]
            auc = roc_auc_score(y[te], treinar(N, A, y, tr, te, hp, 700000 + k, dev, ei, dir2pair))
            novo = not arq.exists()
            with open(arq, "a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if novo:
                    w.writerow(["cond", "fold", "auc"])
                w.writerow([args.cond, k, f"{auc:.6f}"])
            print(f"  {args.cond} {args.classe} {args.arquitetura} fold {k + 1:2d}/25: {auc:.3f} ({time.time() - t0:.0f} s)", flush=True)
        return

    if args.cronometrar:
        tr, _ = splits[0]
        itr, ite = next(StratifiedKFold(3, shuffle=True, random_state=1000).split(tr, y[tr]))
        for c, hp in enumerate(CONFIGS):
            t0 = time.time()
            p = treinar(N, A, y, tr[itr], tr[ite], hp, 1, dev, ei, dir2pair)
            print(f"  c{c} {hp}: {time.time() - t0:.1f} s, AUC interna {roc_auc_score(y[tr[ite]], p):.3f}", flush=True)
        return

    for k in range(a, b + 1):
        if k in feitos:
            continue
        t0 = time.time()
        tr, te = splits[k]
        internas = np.zeros((len(CONFIGS), 3))
        for i, (itr, ite) in enumerate(StratifiedKFold(3, shuffle=True, random_state=1000 + k).split(tr, y[tr])):
            for c, hp in enumerate(CONFIGS):
                p = treinar(N, A, y, tr[itr], tr[ite], hp, 100000 + 1000 * k + 10 * c + i, dev, ei, dir2pair)
                internas[c, i] = roc_auc_score(y[tr[ite]], p)
        media = internas.mean(1)
        c_ = int(np.argmax(media))
        auc = roc_auc_score(y[te], treinar(N, A, y, tr, te, CONFIGS[c_], 500000 + k, dev, ei, dir2pair))
        novo = not arq.exists()
        with open(arq, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if novo:
                w.writerow(["cond", "fold", "auc_ajustada", "config", "auc_interna", "internas"])
            w.writerow([args.cond, k, f"{auc:.6f}", c_, f"{media[c_]:.4f}", json.dumps([round(float(v), 4) for v in media])])
        print(f"  {args.cond} fold {k + 1:2d}/25: ajustada {auc:.3f} | escolhida c{c_} (interna {media[c_]:.3f}; a de antes {media[0]:.3f}) "
              f"({time.time() - t0:.0f} s)", flush=True)


VARIANTES = {"nos_arestas": "nós e arestas (a de antes)", "nos": "só nós", "arestas": "só arestas",
             "nos_forca": "nós e força do nó"}


def diagnostico(args):
    """Logística nas mesmas 25 partições, separando atributos dos nós e das arestas, para localizar de onde
    vem a vantagem do modelo linear. 'Força do nó' é a média, por eletrodo, dos atributos das suas arestas."""
    from sklearn.metrics import roc_auc_score
    from scripts.microestados_gat import logreg_prob
    out = ROOT / "runs" / "_microestados_gat_ajuste"
    out.mkdir(parents=True, exist_ok=True)
    arq = out / "diagnostico.csv"
    feitos = set()
    if arq.exists():
        with open(arq, encoding="utf-8") as fh:
            feitos = {(l["cond"], l["variante"], int(l["fold"])) for l in csv.DictReader(fh)}
    for cond in args.conds:
        N, A, y, splits, *_ = preparar(cond)
        S, C = len(y), N.shape[2]
        Xn, Xa = N.mean(1), A.mean(1)                                   # (S, C, Fn), (S, pares, Fa)
        iu, ju = np.triu_indices(C, 1)
        forca = np.stack([Xa[:, (iu == c) | (ju == c)].mean(1) for c in range(C)], 1)
        X = {"nos_arestas": np.concatenate([Xn.reshape(S, -1), Xa.reshape(S, -1)], 1), "nos": Xn.reshape(S, -1),
             "arestas": Xa.reshape(S, -1),
             "nos_forca": np.concatenate([Xn.reshape(S, -1), forca.reshape(S, -1)], 1)}
        for v in VARIANTES:
            t0, a = time.time(), []
            for k, (tr, te) in enumerate(splits):
                if (cond, v, k) in feitos:
                    continue
                auc = roc_auc_score(y[te], logreg_prob(X[v], y, tr, te)); a.append(auc)
                novo = not arq.exists()
                with open(arq, "a", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    if novo:
                        w.writerow(["cond", "variante", "fold", "auc", "atributos"])
                    w.writerow([cond, v, k, f"{auc:.6f}", X[v].shape[1]])
            if a:
                print(f"  {cond} {v} ({X[v].shape[1]} atributos): {np.mean(a):.3f} em {len(a)} folds ({time.time() - t0:.0f} s)", flush=True)


BASES = [   # rótulo, condição, sujeitos, pasta da rodada do artigo, pasta da rodada com a nova camada
    ("ASEEG, olhos fechados", "EC", 101, "_microestados_gat", "_microestados_gat_transformer_EC"),
    ("ASEEG, olhos abertos", "EO", 97, "_microestados_gat", "_microestados_gat_transformer_EO"),
    ("Varsóvia, olhos fechados", "EC", 28, "_microestados_gat_olejarczyk", "_microestados_gat_transformer_olejarczyk"),
    ("Pittsburgh, olhos abertos", "EO", 137, "_microestados_gat_pittsburgh", "_microestados_gat_transformer_pittsburgh"),
]


def _folds(arq) -> dict:
    d = {}
    with open(arq, encoding="utf-8") as fh:
        for l in csv.DictReader(fh):
            d.setdefault((l["condicao"], l["config"], l["modelo"]), {})[(int(l["repeticao"]), int(l["fold"]))] = float(l["auc"])
    return {k: np.array([v[c] for c in sorted(v)]) for k, v in d.items()}


def principal(pr):
    """Análises por microestado do artigo (scripts.microestados_gat) repetidas com a nova camada: classificação por
    classe e correspondência saliência × mapas, no ASEEG, em Varsóvia, em Pittsburgh e na tarefa do botão. Lê os
    folds.csv e os resumo.md das rodadas; só as diferenças pareadas com a rodada do artigo são calculadas aqui
    (mesmos arquivos, partições e sementes nas duas)."""
    import re
    from scripts.microestados_gat import nb_ttest
    R = ROOT / "runs"

    def tabela(txt, cond):
        """{config: [GAT, logística, GAT − qualquer (p), GAT − logística (p)]} da seção '### cond' do resumo."""
        bloco = txt.split(f"### {cond}\n")[1].strip().split("\n\n")[0]
        return {c[0]: c[1:] for c in ([x.strip() for x in l.strip().strip("|").split("|")] for l in bloco.split("\n")[2:] if l.startswith("|"))}

    def diagonais(txt, cond):
        out = {}
        for tipo in ("treinado", "aleatorio"):
            m = re.search(rf"\*\*{cond}, modelo {tipo}\*\*.*?média da diagonal ([+-][0-9.]+); fora da diagonal ([+-][0-9.]+); p = ([0-9.]+)", txt, re.S)
            if m:
                out[tipo] = m.groups()
        return out

    prontas = [b for b in BASES if (R / b[4] / "resumo.md").exists() and (R / b[3] / "folds.csv").exists()]
    erp = all((R / d / "folds.csv").exists() for d in ("_erp_gat_transformer", "_erp_gat_transformer_b", "_erp_microestados_gat", "_erp_microestados_gat_b"))
    if not prontas and not erp:
        return
    pr("\n## Análises por microestado com a nova camada\n")
    pr("Mesmo script, arquivos, partições e sementes das rodadas do artigo; só a camada muda. Repouso: AUC por sujeito, média ± DP das "
       "cinco repetições; diferenças por fold com o t corrigido. Planos fixados antes de rodar.\n")
    sal = []
    for rot, cond, S, velha, nova in prontas:
        A, tv = _folds(R / velha / "folds.csv"), (R / velha / "resumo.md").read_text(encoding="utf-8")
        N, tn = _folds(R / nova / "folds.csv"), (R / nova / "resumo.md").read_text(encoding="utf-8")
        v, n = tabela(tv, cond), tabela(tn, cond)
        dl = max(float(np.abs(N[(cond, c, "logreg")] - A[(cond, c, "logreg")]).max()) for c in n)
        pr(f"### {rot} ({S} sujeitos)\n")
        pr("| grafos de | GATv2 | nova camada | logística | nova: classe − qualquer (p) | nova − GATv2 (p) | nova − logística (p) |")
        pr("|---|---|---|---|---|---|---|")
        for c in n:
            d, p = nb_ttest(N[(cond, c, "gat")] - A[(cond, c, "gat")], S * 0.8, S * 0.2)
            pr(f"| {c} | {v[c][0]} | {n[c][0]} | {n[c][1]} | {n[c][2]} | {d:+.3f} ({p:.3f}) | {n[c][3]} |")
        q = N[(cond, "qualquer", "gat")]
        pr(f"\n'Qualquer estado' com a nova camada contra o acaso: AUC por fold {q.mean():.3f} ± {q.std(ddof=1):.3f}, "
           f"p = {nb_ttest(q - 0.5, S * 0.8, S * 0.2)[1]:.4f}. Conferência: maior diferença da logística por fold entre as duas "
           f"rodadas = {dl:.2e} (deveria ser zero).\n")
        dv, dn = diagonais(tv, cond), diagonais(tn, cond)
        for tipo, rede in (("aleatorio", "pesos aleatórios"), ("treinado", "treinada")):
            if tipo in dv and tipo in dn:
                sal.append(f"| {rot} | {rede} | {dv[tipo][0]} ({dv[tipo][1]}; {dv[tipo][2]}) | {dn[tipo][0]} ({dn[tipo][1]}; {dn[tipo][2]}) |")
    if erp:
        from scripts.erp_microestados import cruzamento
        S = 81
        A = _folds(R / "_erp_microestados_gat" / "folds.csv") | _folds(R / "_erp_microestados_gat_b" / "folds.csv")
        N = _folds(R / "_erp_gat_transformer" / "folds.csv") | _folds(R / "_erp_gat_transformer_b" / "folds.csv")
        ms = lambda a: f"{a.mean():.3f} ± {a.std(ddof=1):.3f}"
        dl = max(float(np.abs(N[k] - A[k]).max()) for k in N if k[2] == "logreg")
        pr(f"### Tarefa do botão, condição 1 ({S} sujeitos)\n")
        pr("AUC por fold, média ± DP dos 25 folds (como na tabela E2 da tarefa).\n")
        pr("| grafo | GATv2 | nova camada | logística | nova contra o acaso (p) | nova − base (p) | nova − GATv2 (p) |")
        pr("|---|---|---|---|---|---|---|")
        # AUC por fold lida do console.log (três casas), como na tabela E2 do artigo, para as duas rodadas
        from scripts.microestados_reatividade import aucs
        nv = lambda c, m="gat": aucs(R / "_erp_gat_transformer", "C1", c, m)
        vl = lambda c, m="gat": aucs(R / "_erp_microestados_gat", "C1", c, m)
        for c in ("M1", "M2", "M4", "M5", "base", "tudo"):
            a, o, l = nv(c), vl(c), nv(c, "logreg")
            assert len(a) == 25 and len(o) == 25, c
            cel = "—" if c == "base" else "%+.3f (%.3f)" % nb_ttest(a - nv("base"), S * 0.8, S * 0.2)
            pr(f"| {c} | {ms(o)} | {ms(a)} | {ms(l)} | {nb_ttest(a - 0.5, S * 0.8, S * 0.2)[1]:.4f} | {cel} | "
               + "%+.3f (%.3f) |" % nb_ttest(a - o, S * 0.8, S * 0.2))
        pr(f"\nConferência: maior diferença da logística por fold entre as duas rodadas = {dl:.2e} (deveria ser zero).\n")
        mz = np.load(R / "_erp_microestados" / "mapas.npz")
        M, nomes = mz["modelos"], [str(x) for x in mz["nomes"]]
        est = [c for c in ("M1", "M2", "M4", "M5") if c in nomes]
        Mi = M[[nomes.index(c) for c in est]]
        carrega = lambda ds: {k: z[k] for d in ds for z in [np.load(R / d / "saliencia.npz")] for k in z.files}
        sv, sn = carrega(("_erp_microestados_gat", "_erp_microestados_gat_b")), carrega(("_erp_gat_transformer", "_erp_gat_transformer_b"))
        for tipo, rede in (("aleatorio", "pesos aleatórios"), ("treinado", "treinada")):
            cel = []
            for s_ in (sv, sn):
                Rm, diag, pv, _ = cruzamento(s_, Mi, "C1", est, tipo)
                cel.append(f"{diag:+.2f} ({(Rm.sum() - np.trace(Rm)) / (Rm.size - len(est)):+.2f}; {pv:.3f})")
            sal.append(f"| Tarefa do botão, condição 1 | {rede} | {cel[0]} | {cel[1]} |")
    if sal:
        pr("### Saliência × mapas de microestado\n")
        pr("Média da diagonal da matriz de correlação entre o perfil de saliência do modelo de cada classe e o mapa da própria classe "
           "(entre parênteses: média fora da diagonal; p de permutação, 24 ordens; o menor p possível é 0,042).\n")
        pr("| base | rede | GATv2 | nova camada |")
        pr("|---|---|---|---|")
        for l in sal:
            pr(l)


def resumir(args):
    from scripts.microestados_gat import nb_ttest
    from scripts.microestados_reatividade import aucs
    out = ROOT / "runs" / "_microestados_gat_ajuste"
    R = []
    pr = lambda s="": (print(s), R.append(s))
    pr("# GAT com hiperparâmetros ajustados por validação cruzada aninhada (ASEEG)\n")
    pr("97 sujeitos com as duas condições (47 pacientes), grafos 'qualquer'. Partições externas iguais às da rede fixa (5 × 5-fold); "
       "3-fold interno nos sujeitos de treino escolhe entre as configurações abaixo. AUC por fold externo (média ± DP); p pelo t "
       "corrigido de Nadeau e Bengio. Análise acrescentada depois de ver os resultados com a rede fixa.\n")
    pr("## Configurações\n")
    pr("| # | sacos na média (m) | grafos por sujeito | hidden | camadas | dropout | weight decay | lr | épocas | lote |")
    pr("|---|---|---|---|---|---|---|---|---|---|")
    for c, h in enumerate(CONFIGS):
        pr(f"| c{c}{' (a de antes)' if c == 0 else ''} | {h['m']} | {16 // h['m']} | {h['hidden']} | {h['layers']} | {h['dropout']} | {h['wd']} | {h['lr']} | {h['epochs']} | {h['batch']} |")
    pr("\n## Resultado\n")
    pr("| entrada | GAT fixa | GAT ajustada | logística | ajustada − fixa (p) | ajustada − logística (p) | ajustada contra o acaso (p) | folds |")
    pr("|---|---|---|---|---|---|---|---|")
    escolhas, S = {}, 97
    for cond in ("EC", "EO", "REAT", "ECEO"):
        arq = out / cond / "folds.csv"
        if not arq.exists():
            continue
        with open(arq, encoding="utf-8") as fh:
            L = sorted(csv.DictReader(fh), key=lambda l: int(l["fold"]))
        k = np.array([int(l["fold"]) for l in L]); a = np.array([float(l["auc_ajustada"]) for l in L])
        escolhas[cond] = [int(l["config"]) for l in L]
        fixa = aucs(ROOT / "runs" / PASTA_FIXA[cond], cond, "qualquer", "gat")[k]
        logi = aucs(ROOT / "runs" / PASTA_FIXA[cond], cond, "qualquer", "logreg")[k]
        d1, p1 = nb_ttest(a - fixa, S * 0.8, S * 0.2); d2, p2 = nb_ttest(a - logi, S * 0.8, S * 0.2); _, p0 = nb_ttest(a - 0.5, S * 0.8, S * 0.2)
        pr(f"| {NOME[cond]} | {fixa.mean():.3f} ± {fixa.std(ddof=1):.3f} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {logi.mean():.3f} ± {logi.std(ddof=1):.3f} | "
           f"{d1:+.3f} ({p1:.3f}) | {d2:+.3f} ({p2:.3f}) | {p0:.4f} | {len(a)}/25 |")
    pr("\n## Configuração escolhida em cada fold externo (contagem)\n")
    pr("| entrada | " + " | ".join(f"c{c}" for c in range(len(CONFIGS))) + " | m = 1 | m = 4 | m = 16 |")
    pr("|---|" + "---|" * (len(CONFIGS) + 3))
    for cond, e in escolhas.items():
        cont = [e.count(c) for c in range(len(CONFIGS))]
        por_m = {m: sum(n for n, h in zip(cont, CONFIGS) if h["m"] == m) for m in (1, 4, 16)}
        pr(f"| {NOME[cond]} | " + " | ".join(str(n) for n in cont) + f" | {por_m[1]} | {por_m[4]} | {por_m[16]} |")
    tem = [c for c in ("EC", "EO", "REAT", "ECEO") if (out / f"{c}_transformer" / "folds.csv").exists()]
    if tem:
        pr("\n## Outra camada de atenção, sem busca (atributo da aresta também na mensagem)\n")
        pr("Mesma configuração da rede fixa (c0); só a camada muda, de GATv2Conv para TransformerConv (Shi et al., 2021). "
           "Plano fixado depois do ajuste de EO e REAT e do diagnóstico abaixo, antes de rodar.\n")
        pr("| entrada | GATv2 fixa | atenção com aresta na mensagem | logística | nova − GATv2 (p) | nova − logística (p) | nova contra o acaso (p) | folds |")
        pr("|---|---|---|---|---|---|---|---|")
        for cond in tem:
            with open(out / f"{cond}_transformer" / "folds.csv", encoding="utf-8") as fh:
                L = sorted(csv.DictReader(fh), key=lambda l: int(l["fold"]))
            k = np.array([int(l["fold"]) for l in L]); a = np.array([float(l["auc"]) for l in L])
            fixa = aucs(ROOT / "runs" / PASTA_FIXA[cond], cond, "qualquer", "gat")[k]
            logi = aucs(ROOT / "runs" / PASTA_FIXA[cond], cond, "qualquer", "logreg")[k]
            d1, p1 = nb_ttest(a - fixa, S * 0.8, S * 0.2); d2, p2 = nb_ttest(a - logi, S * 0.8, S * 0.2); _, p0 = nb_ttest(a - 0.5, S * 0.8, S * 0.2)
            pr(f"| {NOME[cond]} | {fixa.mean():.3f} ± {fixa.std(ddof=1):.3f} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {logi.mean():.3f} ± {logi.std(ddof=1):.3f} | "
               f"{d1:+.3f} ({p1:.3f}) | {d2:+.3f} ({p2:.3f}) | {p0:.4f} | {len(a)}/25 |")
    tem2 = [c for c in ("EC", "EO", "REAT", "ECEO") if (out / f"{c}_transformer_arestas" / "folds.csv").exists()
            and (out / f"{c}_transformer" / "folds.csv").exists()]
    if tem2:
        pr("\n## Segunda tentativa: leitura linear das conexões na saída (com a nova camada)\n")
        pr("A rede da primeira tentativa mais um caminho linear somado aos logits, que lê as medidas de conexão do grafo (padronizadas "
           "por conexão e por medida com o treino; dropout 0,3; pesos iniciados em zero). Sem busca. Plano fixado antes de implementar.\n")
        pr("| entrada | GATv2 fixa | nova camada | nova camada + leitura | logística | leitura − nova camada (p) | leitura − logística (p) | "
           "leitura − GATv2 (p) | folds |")
        pr("|---|---|---|---|---|---|---|---|---|")
        le = lambda arq: (lambda L: (np.array([int(l["fold"]) for l in L]), np.array([float(l["auc"]) for l in L])))(
            sorted(csv.DictReader(open(arq, encoding="utf-8")), key=lambda l: int(l["fold"])))
        ms = lambda v: f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
        dp = lambda d: "%+.3f (%.3f)" % nb_ttest(d, S * 0.8, S * 0.2)
        for cond in tem2:
            k, a = le(out / f"{cond}_transformer_arestas" / "folds.csv")
            k0, t = le(out / f"{cond}_transformer" / "folds.csv")
            t = t[np.searchsorted(k0, k)]
            fixa = aucs(ROOT / "runs" / PASTA_FIXA[cond], cond, "qualquer", "gat")[k]
            logi = aucs(ROOT / "runs" / PASTA_FIXA[cond], cond, "qualquer", "logreg")[k]
            pr(f"| {NOME[cond]} | {ms(fixa)} | {ms(t)} | {ms(a)} | {ms(logi)} | {dp(a - t)} | {dp(a - logi)} | {dp(a - fixa)} | {len(a)}/25 |")
    por = {}
    for cfg in ("A", "B", "C", "D", "qualquer"):
        arq = out / ("REAT_transformer" + ("" if cfg == "qualquer" else f"_{cfg}")) / "folds.csv"
        if arq.exists():
            with open(arq, encoding="utf-8") as fh:
                L = sorted(csv.DictReader(fh), key=lambda l: int(l["fold"]))
            if len(L) == 25:
                por[cfg] = np.array([float(l["auc"]) for l in L])
    if any(c in por for c in "ABCD") and "qualquer" in por:
        pr("\n## Reatividade por microestado com a nova camada\n")
        pr("Mesma análise do secundário (b) da reatividade, com a camada em que a aresta entra na mensagem. Plano fixado antes de rodar.\n")
        pr("| grafos de | GATv2 fixa | nova camada | logística | nova: classe − qualquer (p) | nova − GATv2 (p) |")
        pr("|---|---|---|---|---|---|")
        reat = ROOT / "runs" / PASTA_FIXA["REAT"]
        for cfg, a in por.items():
            g, l = aucs(reat, "REAT", cfg, "gat"), aucs(reat, "REAT", cfg, "logreg")
            d1, p1 = nb_ttest(a - por["qualquer"], S * 0.8, S * 0.2) if cfg != "qualquer" else (0.0, 1.0)
            d2, p2 = nb_ttest(a - g, S * 0.8, S * 0.2)
            pr(f"| {cfg} | {g.mean():.3f} ± {g.std(ddof=1):.3f} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {l.mean():.3f} ± {l.std(ddof=1):.3f} | "
               + (f"{d1:+.3f} ({p1:.3f})" if cfg != "qualquer" else "—") + f" | {d2:+.3f} ({p2:.3f}) |")
        if all(c in por for c in "ABCD"):
            d, p = nb_ttest((por["A"] + por["B"]) / 2 - (por["C"] + por["D"]) / 2, S * 0.8, S * 0.2)
            pr(f"\nSensoriais (A, B) − (C, D), nova camada: ΔAUC = {d:+.3f}, p = {p:.3f}.")
    principal(pr)
    if (out / "diagnostico.csv").exists():
        with open(out / "diagnostico.csv", encoding="utf-8") as fh:
            L = list(csv.DictReader(fh))
        pr("\n## Diagnóstico: de onde vem a vantagem da logística\n")
        pr("Logística nas mesmas 25 partições, com subconjuntos das medidas (média por sujeito). Força do nó: média, por eletrodo, "
           "dos atributos das suas arestas. AUC média ± DP (número de atributos).\n")
        pr("| entrada | " + " | ".join(VARIANTES.values()) + " |")
        pr("|---|" + "---|" * len(VARIANTES))
        for cond in ("EC", "EO", "REAT", "ECEO"):
            cel = []
            for v in VARIANTES:
                a = np.array([float(l["auc"]) for l in L if l["cond"] == cond and l["variante"] == v])
                n = next((l["atributos"] for l in L if l["cond"] == cond and l["variante"] == v), "")
                cel.append(f"{a.mean():.3f} ± {a.std(ddof=1):.3f} ({n}; {len(a)}/25)" if len(a) == 25 else (f"{len(a)}/25" if len(a) else "n/d"))
            if any(c != "n/d" for c in cel):
                pr(f"| {NOME[cond]} | " + " | ".join(cel) + " |")
    out.mkdir(parents=True, exist_ok=True)
    (out / "resumo.md").write_text("\n".join(R) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cond", default="REAT", choices=sorted(ARQUIVO))
    p.add_argument("--folds", default="0-24")
    p.add_argument("--saida", default=None)
    p.add_argument("--cronometrar", action="store_true")
    p.add_argument("--diagnostico", action="store_true", help="logística com subconjuntos das medidas, mesmas partições")
    p.add_argument("--conds", nargs="+", default=["EO", "REAT", "EC", "ECEO"], choices=sorted(ARQUIVO), help="entradas do diagnóstico")
    p.add_argument("--arquitetura", default=None, choices=("transformer", "transformer_arestas"),
                   help="roda a configuração de antes com outra camada de atenção, sem busca; 'transformer_arestas' soma "
                        "aos logits uma leitura linear das medidas de conexão (segunda tentativa)")
    p.add_argument("--classe", default="qualquer", choices=("A", "B", "C", "D", "qualquer"),
                   help="grafos de um microestado (só com --arquitetura)")
    p.add_argument("--resumir", action="store_true")
    args = p.parse_args()
    (resumir if args.resumir else diagnostico if args.diagnostico else rodar)(args)


if __name__ == "__main__":
    main()
