"""Caminho A, passo 3: GAT por microestado, classificação e cruzamento saliência × mapas.

    python -m scripts.microestados_gat                    # 5 × 5-fold, as 6 configurações, EC e EO
    python -m scripts.microestados_gat --repeats 1 --condicoes EC --configs A,janela
    python -m scripts.microestados_gat --conv transformer --condicoes EC --saida runs/_microestados_gat_transformer_EC

Para cada condição (EC, EO) e configuração (A, B, C, D, 'qualquer', 'janela'):
  * validação cruzada por sujeito (5-fold estratificado, repetido; mesmas partições para tudo);
  * GAT (GATv2Net, 19 nós, leitura 'flatten') treinada nos 16 grafos de cada sujeito de treino;
    probabilidade do sujeito de teste = média dos seus 16 grafos;
  * regressão logística nas médias por sujeito das mesmas features (o mesmo dado sem grafo);
  * saliência nos sujeitos de teste: gradiente × entrada, por eletrodo (atributos do nó) e por
    aresta; e a mesma saliência num modelo com pesos aleatórios (checagem de Adebayo et al., 2018).

Cruzamento (no estilo de Zhao et al., 2024, mas com teste): a saliência por eletrodo do modelo de
cada microestado é correlacionada com o valor absoluto de cada mapa A–D. Se o modelo do estado k
usa a topografia do próprio estado, a correlação na diagonal (k com k) supera a das outras.

Entrada: data_processed/aseeg_grafos_microestados.npz e runs/_microestados_aseeg/mapas.npz.
Saída: runs/_microestados_gat/{console.log, folds.csv, sujeitos.csv, saliencia.npz, resumo.md}.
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
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CONFIGS = ("A", "B", "C", "D", "qualquer", "janela")
HP = dict(epochs=40, batch=64, hidden=32, heads=4, layers=2, dropout=0.3, node_emb=8, lr=1e-3, wd=1e-2, smooth=0.1,
          conv="gatv2")                         # "transformer": o atributo da aresta entra também na mensagem (--conv)


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n"); self.f.flush()


def grafo(nos, arestas, ei, dir2pair):
    """Lote (B, C, Fn), (B, E_pares, Fe) → tensores do PyG."""
    import torch
    B, C, _ = nos.shape
    E = ei.shape[1]
    x = nos.reshape(B * C, -1)
    ea = arestas[:, dir2pair].reshape(B * E, -1)
    offs = (torch.arange(B, device=nos.device) * C).repeat_interleave(E)
    return x, ei.repeat(1, B) + offs, torch.arange(B, device=nos.device).repeat_interleave(C), ea


def treinar_prever(N, A, y, tr, te, seed, dev, ei, dir2pair, sal=True):
    """N (S, K, C, Fn), A (S, K, E, Fe) em numpy. Devolve prob (len(te),), saliência por nó e por
    aresta dos sujeitos de teste (treinado e aleatório)."""
    import torch
    import torch.nn.functional as F
    from src.models import GATv2Net
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    S, K, C, Fn = N.shape
    Fe = A.shape[-1]
    mu_n, sd_n = N[tr].mean((0, 1)), N[tr].std((0, 1)) + 1e-6
    mu_e, sd_e = A[tr].mean((0, 1, 2)), A[tr].std((0, 1, 2)) + 1e-6
    Nt = torch.from_numpy(((N - mu_n) / sd_n).astype(np.float32)).to(dev)
    At = torch.from_numpy(((A - mu_e) / sd_e).astype(np.float32)).to(dev)

    def novo():
        return GATv2Net(in_dim=Fn, edge_dim=Fe, n_nodes=C, hidden_dim=HP["hidden"], n_heads=HP["heads"],
                        n_layers=HP["layers"], dropout=HP["dropout"], node_emb_dim=HP["node_emb"],
                        readout="flatten", conv=HP["conv"]).to(dev)
    modelo = novo()
    aleatorio = novo()
    opt = torch.optim.AdamW(modelo.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    pares = np.array([(s, k) for s in tr for k in range(K)])
    passos = int(np.ceil(len(pares) / HP["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=HP["lr"], total_steps=HP["epochs"] * passos, pct_start=0.1)
    yt = torch.from_numpy(y.astype(np.int64)).to(dev)
    for _ in range(HP["epochs"]):
        modelo.train()
        ordem = rng.permutation(len(pares))
        for a in range(0, len(ordem), HP["batch"]):
            pb = pares[ordem[a:a + HP["batch"]]]
            s_, k_ = torch.from_numpy(pb[:, 0]).to(dev), torch.from_numpy(pb[:, 1]).to(dev)
            x, e, b, ea = grafo(Nt[s_, k_], At[s_, k_], ei, dir2pair)
            loss = F.cross_entropy(modelo(x, e, b, ea), yt[s_], label_smoothing=HP["smooth"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step(); sched.step()
    modelo.eval(); aleatorio.eval()
    prob = np.zeros(len(te))
    sal_no = {"treinado": np.zeros((len(te), C)), "aleatorio": np.zeros((len(te), C))}
    sal_ar = {"treinado": np.zeros((len(te), A.shape[2])), "aleatorio": np.zeros((len(te), A.shape[2]))}
    E = ei.shape[1]
    for j, s in enumerate(te):
        x, e, b, ea = grafo(Nt[s], At[s], ei, dir2pair)
        with torch.no_grad():
            prob[j] = float(torch.softmax(modelo(x, e, b, ea), -1)[:, 1].mean())
        if not sal:
            continue
        for nome, m in (("treinado", modelo), ("aleatorio", aleatorio)):
            xg = x.clone().requires_grad_(True)
            eg = ea.clone().requires_grad_(True)
            lg = m(xg, e, b, eg)
            (lg[:, 1] - lg[:, 0]).sum().backward()
            sal_no[nome][j] = (xg.grad * xg).abs().sum(-1).reshape(K, C).mean(0).detach().cpu().numpy()
            ge = (eg.grad * eg).abs().sum(-1).reshape(K, E).mean(0)
            sal_ar[nome][j] = torch.zeros(A.shape[2], device=dev).index_add_(0, dir2pair, ge).detach().cpu().numpy()
    return prob, sal_no, sal_ar


def logreg_prob(X, y, tr, te):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 11), cv=4, scoring="roc_auc",
                                                               max_iter=3000))
    return clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]


def nb_ttest(d, n_train, n_test):
    from scipy import stats
    d = np.asarray(d, float)
    v = (1.0 / len(d) + n_test / n_train) * d.var(ddof=1)
    t = d.mean() / np.sqrt(v) if v > 0 else 0.0
    return d.mean(), 2 * stats.t.sf(abs(t), len(d) - 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grafos", default=str(ROOT / "data_processed" / "aseeg_grafos_microestados.npz"))
    p.add_argument("--mapas", default=str(ROOT / "runs" / "_microestados_aseeg" / "mapas.npz"))
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--condicoes", default="EC,EO")
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--epocas", type=int, default=None)
    p.add_argument("--saida", default=str(Path("runs") / "_microestados_gat"))
    p.add_argument("--conv", default="gatv2", choices=("gatv2", "transformer"),
                   help="camada de atenção: GATv2 (a do artigo) ou TransformerConv, com a aresta também na mensagem")
    args = p.parse_args()
    import torch
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from src.data.graphs_v2 import complete_edge_index
    from src.microestados import CANAIS_19, CLASSES

    if args.epocas:
        HP["epochs"] = args.epocas
    HP["conv"] = args.conv
    out = ROOT / args.saida
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "console.log")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    log(f"[micro-gat] {time.strftime('%d/%m/%Y %H:%M')} → {out} | {dev}")
    (out / "config.json").write_text(json.dumps({"args": vars(args), "hp": HP}, indent=2), encoding="utf-8")
    z = np.load(args.grafos)
    mapas = np.load(args.mapas)["modelos"]
    C = int(z[f"nos_{[c for c in args.configs.split(',') if c][0]}"].shape[2])   # 19 no repouso; 23 no botão-tom
    iu, ju = np.triu_indices(C, 1)
    pid = np.full((C, C), -1); pid[iu, ju] = np.arange(len(iu)); pid[ju, iu] = np.arange(len(iu))
    ei = complete_edge_index(C)
    dir2pair = torch.from_numpy(pid[ei[0].numpy(), ei[1].numpy()]).long().to(dev)
    ei = ei.to(dev)
    conds = [c for c in args.condicoes.split(",") if c]
    cfgs = [c for c in args.configs.split(",") if c]

    linhas, sal = [], {}
    prob = {}
    for cond in conds:
        m = z["condicao"] == cond
        y = z["grupo"][m].astype(int)
        S = len(y)
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=0).split(np.zeros(S), y))
        for ci, cfg in enumerate(cfgs):
            N, A = z[f"nos_{cfg}"][m], z[f"arestas_{cfg}"][m]
            Xlin = np.concatenate([N.mean(1).reshape(S, -1), A.mean(1).reshape(S, -1)], 1)
            P = {"gat": np.full((len(splits), S), np.nan), "logreg": np.full((len(splits), S), np.nan)}
            SN = {k: np.zeros((len(splits), S, C)) * np.nan for k in ("treinado", "aleatorio")}
            SA = {k: np.zeros((len(splits), S, len(iu))) * np.nan for k in ("treinado", "aleatorio")}
            for k, (tr, te) in enumerate(splits):
                t1 = time.time()
                pr, sn, sa = treinar_prever(N, A, y, tr, te, seed=1000 * ci + k, dev=dev, ei=ei, dir2pair=dir2pair)
                P["gat"][k, te] = pr
                P["logreg"][k, te] = logreg_prob(Xlin, y, tr, te)
                for nome in SN:
                    SN[nome][k, te] = sn[nome]; SA[nome][k, te] = sa[nome]
                for mod in P:
                    linhas.append({"condicao": cond, "config": cfg, "modelo": mod, "repeticao": k // 5, "fold": k % 5,
                                   "auc": roc_auc_score(y[te], P[mod][k, te])})
                log(f"  {cond} {cfg:8s} fold {k + 1:2d}/{len(splits)}: GAT {linhas[-2]['auc']:.3f} | "
                    f"logística {linhas[-1]['auc']:.3f} ({time.time() - t1:.0f} s)")
            prob[(cond, cfg)] = (P, y, splits)
            sal[(cond, cfg)] = {k: np.nanmean(v, 0) for k, v in SN.items()} | {f"ar_{k}": np.nanmean(v, 0) for k, v in SA.items()}
            np.savez_compressed(out / "saliencia.npz", **{f"{c_}__{g_}__{k_}": v for (c_, g_), d in sal.items() for k_, v in d.items()})

    with open(out / "folds.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)

    # ---- resumo
    resumo = []
    rlog = lambda s_="": (log(s_), resumo.append(s_))
    rlog("## Classificação por sujeito\n")
    rlog(f"{args.repeats} × 5-fold estratificado por condição; AUC do sujeito por repetição, média ± DP. "
         "Δ: diferença de AUC por fold contra a configuração 'qualquer' (mesmos trechos juntados, sem separar "
         "por microestado), com t corrigido de Nadeau e Bengio.\n")
    for cond in conds:
        rlog(f"### {cond}\n")
        rlog("| configuração | GAT | logística | GAT − 'qualquer' (p) | GAT − logística (p) |")
        rlog("|---|---|---|---|---|")
        for cfg in cfgs:
            P, y, splits = prob[(cond, cfg)]
            S = len(y)
            rep = lambda M: np.array([roc_auc_score(y, np.nanmean(M[r * 5:(r + 1) * 5], 0)) for r in range(args.repeats)])
            fa = lambda M: np.array([roc_auc_score(y[te], M[k, te]) for k, (_, te) in enumerate(splits)])
            g, l_ = rep(P["gat"]), rep(P["logreg"])
            cel1 = "—"
            if cfg != "qualquer" and (cond, "qualquer") in prob:
                d, pv = nb_ttest(fa(P["gat"]) - fa(prob[(cond, "qualquer")][0]["gat"]), S * 0.8, S * 0.2)
                cel1 = f"{d:+.3f} ({pv:.3f})"
            d2, pv2 = nb_ttest(fa(P["gat"]) - fa(P["logreg"]), S * 0.8, S * 0.2)
            rlog(f"| {cfg} | {g.mean():.3f} ± {g.std():.3f} | {l_.mean():.3f} ± {l_.std():.3f} | {cel1} | {d2:+.3f} ({pv2:.3f}) |")
        rlog("")

    rlog("## Cruzamento: saliência por eletrodo × mapas de microestado\n")
    rlog("r de Pearson entre a saliência média por eletrodo (nós + força das arestas, sujeitos de teste) do modelo "
         "de cada microestado e o valor absoluto de cada mapa. Diagonal = o modelo do estado k comparado com o "
         "mapa k. p da diagonal: permutação dos rótulos dos mapas (24 ordens).\n")
    absmap = np.abs(mapas)
    import itertools
    for cond in conds:
        if not all((cond, c_) in sal for c_ in CLASSES) or mapas.shape[1] != C:
            continue
        for tipo in ("treinado", "aleatorio"):
            R = np.zeros((4, 4))
            for i, ck in enumerate(CLASSES):
                s_ = sal[(cond, ck)]
                no = np.nanmean(s_[tipo], 0)
                ar = np.nanmean(s_[f"ar_{tipo}"], 0)
                forca = np.zeros(C); np.add.at(forca, iu, ar); np.add.at(forca, ju, ar)
                perfil = no / no.sum() + forca / forca.sum()
                for j in range(4):
                    R[i, j] = stats.pearsonr(perfil, absmap[j])[0]
            diag = np.trace(R) / 4
            nul = [np.mean([R[i, pp[i]] for i in range(4)]) for pp in itertools.permutations(range(4))]
            pv = np.mean(np.array(nul) >= diag - 1e-12)
            rlog(f"**{cond}, modelo {tipo}** (linhas = modelo do estado, colunas = mapa):\n")
            rlog("| | " + " | ".join(f"mapa {c_}" for c_ in CLASSES) + " |")
            rlog("|---" * 5 + "|")
            for i, ck in enumerate(CLASSES):
                rlog(f"| modelo {ck} | " + " | ".join(f"{R[i, j]:+.2f}" for j in range(4)) + " |")
            rlog(f"\nmédia da diagonal {diag:+.2f}; fora da diagonal {(R.sum() - np.trace(R)) / 12:+.2f}; p = {pv:.3f}\n")
        # checagem de Adebayo: a saliência do modelo treinado é parecida com a do aleatório?
        rs = []
        for ck in CLASSES + ("qualquer", "janela"):
            if (cond, ck) in sal:
                a = np.nanmean(sal[(cond, ck)]["treinado"], 0); b = np.nanmean(sal[(cond, ck)]["aleatorio"], 0)
                rs.append(f"{ck} {stats.pearsonr(a, b)[0]:+.2f}")
        rlog(f"Checagem (Adebayo et al., 2018), {cond}: correlação entre a saliência por eletrodo do modelo treinado e "
             f"a do aleatório: " + ", ".join(rs) + ". Valores altos indicam que o mapa reflete a entrada, não o que "
             "o modelo aprendeu.\n")
    base = {"aseeg": "ASEEG", "pittsburgh": "Pittsburgh", "olejarczyk": "Olejarczyk"}.get(
        Path(args.grafos).name.split("_")[0], Path(args.grafos).stem)
    (out / "resumo.md").write_text(f"# GAT por microestado no {base}\n\n" + "\n".join(resumo) + "\n", encoding="utf-8")
    log(f"\n[micro-gat] fim em {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
