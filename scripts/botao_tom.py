"""Caminho C: conectividade por condição no paradigma botão-tom e GAT por variante de grafo.

    python -m scripts.botao_tom                       # 5 repetições do 5-fold, as 6 variantes
    python -m scripts.botao_tom --repeats 1 --saida runs\\_botao_tom_teste

Passos:
  1. constrói, se faltar, data_processed/erp_archive_conn/<sujeito>.npz a partir de
     data_processed/erp_archive_epochs (python -m scripts.erp_archive --epochs);
  2. descreve os efeitos de grupo que motivam o estudo: supressão do N1 e sincronia de fase
     entre eletrodos em teta antes do aperto do botão (wPLI e wPLI² sem viés);
  3. validação cruzada por sujeito (5-fold estratificado, repetido), com as mesmas partições
     para todos os modelos: regressão logística no N1/P2 (linha de base), GAT em cada variante
     de grafo e regressão logística nas mesmas features da variante (o mesmo dado sem grafo);
  4. resumo: AUC por modelo, comparações pareadas (H1: contraste × condição sozinha), relação
     com a supressão do N1 (H3) e quais arestas pesam na decisão da GAT (H2).

Saída em runs/_botao_tom/: console.log, folds.csv, sujeitos.csv, explicacao.npz, resumo.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

EPOCHS = ROOT / "data_processed" / "erp_archive_epochs"
CONN = ROOT / "data_processed" / "erp_archive_conn"
DEMO = ROOT / "healthy" / "archive" / "demographic.csv"
ROI = {"motor/FC": ("FC3", "FC4", "C3", "C4", "Cz", "FCz"), "temporal": ("T3", "T4", "T5", "T6"),
       "frontal": ("F7", "F3", "Fz", "F4", "F8"), "posterior": ("P3", "Pz", "P4", "O1", "O2")}
EDGE_NAMES = [f"{m}_{b}_{w}" for m in ("plv", "wpli") for b in ("teta", "alfa", "beta") for w in ("pre", "pos")]


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str = ""):
        print(msg, flush=True)
        self.f.write(msg + "\n"); self.f.flush()


def cohen_d(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


def demografia():
    rows = list(csv.DictReader(open(DEMO, encoding="utf-8"), skipinitialspace=True))
    rows = {int(r["subject"]): r for r in rows}
    suj = sorted(rows)
    return (suj, np.array([int(rows[s]["group"]) for s in suj]), np.array([float(rows[s]["age"]) for s in suj]),
            np.array([rows[s]["gender"].strip() for s in suj]))


def erp_por_sujeito(suj):
    """ERP médio por condição (3, C, T), linha de base −100..0 ms, dos trials contínuos a 128 Hz."""
    from src.data.erp import epoch_times_ms
    t = epoch_times_ms()
    out = []
    for s in suj:
        z = np.load(EPOCHS / f"{s}.npz")
        X, cond = z["X"].astype(np.float32), z["cond"]
        e = np.stack([X[cond == c].mean(0) for c in (1, 2, 3)])
        out.append(e - e[..., (t >= -100) & (t < 0)].mean(-1, keepdims=True))
    return np.stack(out), t


def n1p2(ERP, t):
    feats = []
    for a, b in ((80, 120), (160, 240)):
        amp = ERP[..., (t >= a) & (t <= b)].mean(-1)
        pas, auto = amp[:, 1], amp[:, 0] - amp[:, 2]
        feats += [pas, auto, pas - auto]
    return np.concatenate(feats, 1)


def logreg_auc_folds(X, y, splits):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.full((len(splits), len(y)), np.nan)
    for k, (tr, te) in enumerate(splits):
        clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=np.logspace(-4, 2, 13), cv=4, scoring="roc_auc", max_iter=5000))
        p[k, te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def nb_ttest(d, n_train, n_test):
    """t de Nadeau & Bengio (2003) para diferenças por fold em validação cruzada repetida."""
    from scipy import stats
    d = np.asarray(d, float)
    J = len(d)
    v = (1.0 / J + n_test / n_train) * d.var(ddof=1)
    t = d.mean() / np.sqrt(v) if v > 0 else 0.0
    return t, 2 * stats.t.sf(abs(t), J - 1)


def descrever(bank, suj, y, idade, sexo, ERP, t, log):
    """Efeitos de grupo (sem modelo): supressão do N1 e wPLI teta antes do aperto."""
    from scipy import stats
    from src.botao_tom import subject_means
    chans = bank.channels
    log("## Efeitos de grupo (sem modelo)\n")
    log("Supressão do N1 (80–120 ms): autogerado (c1 − c3) menos passivo (c2); positivo = N1 menor ao tom do botão.\n")
    log("| eletrodo | controles | pacientes | d (ctl − pac) | p |")
    log("|---|---|---|---|---|")
    m = (t >= 80) & (t <= 120)
    for ch in ("Fz", "FCz", "Cz"):
        k = chans.index(ch)
        sup = ((ERP[:, 0, k] - ERP[:, 2, k]) - ERP[:, 1, k])[:, m].mean(-1)
        a, b = sup[y == 0], sup[y == 1]
        log(f"| {ch} | {a.mean():+.2f} ± {a.std(ddof=1):.2f} µV | {b.mean():+.2f} ± {b.std(ddof=1):.2f} µV | "
            f"{cohen_d(a, b):+.2f} | {stats.ttest_ind(a, b).pvalue:.3f} |")
    rng = np.random.default_rng(0)
    G = {}
    for c in ("c1", "c2", "c3"):
        _, e = subject_means(bank, suj, c, rng, 40, 30)
        G[c] = e[:, :, EDGE_NAMES.index("wpli_teta_pre")].mean(1)       # pré − base, média das arestas
    x12, x13 = G["c1"] - G["c2"], G["c1"] - G["c3"]
    log("\nSincronia de fase entre eletrodos em teta antes do aperto/tom: wPLI na janela −250..−50 ms menos a "
        "base (−600..−300 ms), média das 253 arestas, sacos de 40 trials.\n")
    log("| medida | controles | pacientes | d (pac − ctl) | p |")
    log("|---|---|---|---|---|")
    for nome, x in (("c1 apertar + tom", G["c1"]), ("c2 só tom", G["c2"]), ("c3 só apertar", G["c3"]),
                    ("contraste 1−2", x12), ("contraste 1−3", x13)):
        a, b = x[y == 0], x[y == 1]
        log(f"| {nome} | {a.mean():+.4f} | {b.mean():+.4f} | {cohen_d(b, a):+.2f} | {stats.ttest_ind(b, a).pvalue:.5f} |")
    X = np.column_stack([np.ones(len(y)), y, idade - idade.mean(), (sexo == "M").astype(float)])
    beta, *_ = np.linalg.lstsq(X, x12, rcond=None)
    r = x12 - X @ beta; gl = len(y) - X.shape[1]
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (r @ r) / gl)
    log(f"\nContraste 1−2 ajustado por idade e sexo: efeito de grupo {beta[1]:+.4f} "
        f"(t = {beta[1] / se[1]:+.2f}, p = {2 * stats.t.sf(abs(beta[1] / se[1]), gl):.5f}).")
    # wPLI² sem viés (Vinck et al., 2011), todos os trials
    DW = np.zeros((len(suj), 3))
    for i, s in enumerate(suj):
        z = np.load(CONN / f"{s}.npz")
        im = z["S"][:, 0].imag.astype(np.float64)          # teta: (n, janelas, E)
        for c in (1, 2, 3):
            v = im[z["cond"] == c]
            sm, sa, sq = v.sum(0), np.abs(v).sum(0), (v ** 2).sum(0)
            dw = (sm ** 2 - sq) / np.maximum(sa ** 2 - sq, 1e-20)
            DW[i, c - 1] = (dw[1] - dw[0]).mean()
    d12 = DW[:, 0] - DW[:, 1]
    log(f"Com o wPLI² sem viés (todos os trials): contraste 1−2 controles {d12[y == 0].mean():+.4f}, pacientes "
        f"{d12[y == 1].mean():+.4f}, d = {cohen_d(d12[y == 1], d12[y == 0]):+.2f}, "
        f"p = {stats.ttest_ind(d12[y == 1], d12[y == 0]).pvalue:.5f}.")
    p1 = (np.array(suj) <= 24) | (np.array(suj) >= 66)
    for nome, msk in (("parte 1 (sujeitos 1–24 e 66–81)", p1), ("parte 2 (sujeitos 25–65)", ~p1)):
        a, b = x12[msk & (y == 0)], x12[msk & (y == 1)]
        log(f"- {nome}: {len(a)} controles e {len(b)} pacientes, d = {cohen_d(b, a):+.2f}, "
            f"p = {stats.ttest_ind(b, a).pvalue:.4f}")
    return x12


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--variantes", default=",".join(__import__("src.botao_tom", fromlist=["x"]).VARIANTES))
    p.add_argument("--epocas", type=int, default=None, help="sobrescreve as épocas da GAT (só para teste)")
    p.add_argument("--sem-gat", action="store_true", help="só a descrição e os modelos lineares")
    p.add_argument("--saida", default=str(Path("runs") / "_botao_tom"))
    args = p.parse_args()

    import torch
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from src.botao_tom import BotaoTomConfig, ConnBank, subject_means, train_predict
    from src.data.erp_conn import build_cache

    out = ROOT / args.saida
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "console.log")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = BotaoTomConfig() if args.epocas is None else replace(BotaoTomConfig(), epochs=args.epocas)
    variantes = [v for v in args.variantes.split(",") if v]
    log(f"[botão-tom] {time.strftime('%d/%m/%Y %H:%M')} → {out} | dispositivo {dev}")
    (out / "config.json").write_text(json.dumps({"args": vars(args), "cfg": asdict(cfg)}, indent=2), encoding="utf-8")

    t0 = time.time()
    build_cache(EPOCHS, CONN, log=log)
    log(f"[botão-tom] conectividade por trial pronta ({time.time() - t0:.0f} s)")
    suj, y, idade, sexo = demografia()
    bank = ConnBank(CONN, suj, dev)
    ERP, t = erp_por_sujeito(suj)
    log(f"[data] {len(suj)} sujeitos ({(y == 1).sum()} pacientes, {(y == 0).sum()} controles), "
        f"{bank.U.shape[0]} trials, {bank.C} eletrodos\n")
    resumo = []
    log_r = lambda s="": (log(s), resumo.append(s))
    marcador = descrever(bank, suj, y, idade, sexo, ERP, t, log_r)

    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=0)
                  .split(np.zeros(len(y)), y))
    folds_rows, prob = [], {}                         # prob[(modelo, variante)] = (n_folds, S)
    prob[("logreg", "N1/P2")] = logreg_auc_folds(n1p2(ERP, t), y, splits)
    rng = np.random.default_rng(1)
    for v in variantes:
        n, e = subject_means(bank, suj, v, rng, cfg.k, 16)
        prob[("logreg", v)] = logreg_auc_folds(np.concatenate([n.reshape(len(suj), -1), e.reshape(len(suj), -1)], 1), y, splits)
    log(f"[cv] modelos lineares prontos ({time.time() - t0:.0f} s)")

    expl = {}
    if not args.sem_gat:
        for vi, v in enumerate(variantes):
            P = np.full((len(splits), len(suj)), np.nan)
            A = np.zeros((len(splits), len(suj), bank.edge_index.shape[1]), np.float32)
            G = np.zeros((len(splits), len(suj), bank.n_pairs), np.float32)
            for k, (tr, te) in enumerate(splits):
                t1 = time.time()
                pr, at, sa = train_predict(bank, v, [suj[i] for i in tr], y[tr].tolist(), [suj[i] for i in te],
                                           seed=10_000 * vi + k, cfg=cfg, explain=True)
                for i in te:
                    P[k, i] = pr[suj[i]]; A[k, i] = at[suj[i]]; G[k, i] = sa[suj[i]]
                auc = roc_auc_score(y[te], P[k, te])
                log(f"  GAT {v:5s} fold {k + 1:2d}/{len(splits)}: AUC {auc:.3f} ({time.time() - t1:.0f} s)")
            prob[("gat", v)] = P
            expl[v] = (A, G)
            np.savez_compressed(out / "explicacao.npz", **{f"atencao_{k}": a for k, (a, _) in expl.items()},
                                **{f"saliencia_{k}": g for k, (_, g) in expl.items()},
                                edge_index=bank.edge_index.cpu().numpy(), canais=np.array(bank.channels),
                                sujeitos=np.array(suj), y=y)

    # ---- tabelas
    R = args.repeats
    for (m, v), P in prob.items():
        for k, (tr, te) in enumerate(splits):
            folds_rows.append({"modelo": m, "variante": v, "repeticao": k // 5, "fold": k % 5,
                               "auc": roc_auc_score(y[te], P[k, te])})
    with open(out / "folds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(folds_rows[0])); w.writeheader(); w.writerows(folds_rows)
    with open(out / "sujeitos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sujeito", "grupo", "idade", "sexo", "teta_pre_1-2"] + [f"{m}_{v}" for m, v in prob])
        for i, s in enumerate(suj):
            w.writerow([s, y[i], idade[i], sexo[i], f"{marcador[i]:.5f}"] +
                       [f"{np.nanmean(P[:, i]):.4f}" for P in prob.values()])

    def auc_rep(P):
        return np.array([roc_auc_score(y, np.nanmean(P[r * 5:(r + 1) * 5], 0)) for r in range(R)])

    def fold_aucs(P):
        return np.array([roc_auc_score(y[te], P[k, te]) for k, (_, te) in enumerate(splits)])

    log_r("\n## Classificação por sujeito\n")
    log_r(f"{R} × 5-fold estratificado, mesmas partições para todos. AUC do sujeito: a probabilidade fora do fold "
          f"de cada repetição; média ± desvio entre repetições.\n")
    log_r("| variante | GAT | regressão logística nas mesmas features | GAT − logística (p) | GAT − N1/P2 (p) |")
    log_r("|---|---|---|---|---|")
    base = prob[("logreg", "N1/P2")]
    log_r(f"| N1/P2, 23 canais (linha de base) | — | {auc_rep(base).mean():.3f} ± {auc_rep(base).std():.3f} | — | — |")
    n_te = len(y) / 5; n_tr = len(y) - n_te
    for v in variantes:
        lg = prob[("logreg", v)]
        cel_g = cel_c1 = cel_c2 = "—"
        if ("gat", v) in prob:
            g = prob[("gat", v)]
            cel_g = f"{auc_rep(g).mean():.3f} ± {auc_rep(g).std():.3f}"
            d1 = fold_aucs(g) - fold_aucs(lg); d2 = fold_aucs(g) - fold_aucs(base)
            cel_c1 = f"{d1.mean():+.3f} (p = {nb_ttest(d1, n_tr, n_te)[1]:.3f})"
            cel_c2 = f"{d2.mean():+.3f} (p = {nb_ttest(d2, n_tr, n_te)[1]:.3f})"
        log_r(f"| {v} | {cel_g} | {auc_rep(lg).mean():.3f} ± {auc_rep(lg).std():.3f} | {cel_c1} | {cel_c2} |")
    log_r("\np: t corrigido de Nadeau e Bengio sobre as diferenças de AUC por fold.")

    if not args.sem_gat and all(("gat", v) in prob for v in ("c1", "c2", "c3", "1-2", "1-3")):
        log_r("\n## H1: o contraste separa melhor que a condição sozinha? (GAT, diferença de AUC por fold)\n")
        log_r("| comparação | Δ AUC | p |")
        log_r("|---|---|---|")
        for a, b in (("1-2", "c1"), ("1-2", "c2"), ("1-3", "c1"), ("1-3", "c3")):
            d = fold_aucs(prob[("gat", a)]) - fold_aucs(prob[("gat", b)])
            log_r(f"| {a} − {b} | {d.mean():+.3f} | {nb_ttest(d, n_tr, n_te)[1]:.3f} |")

    if not args.sem_gat:
        from scipy import stats
        chans = bank.channels
        m = (t >= 80) & (t <= 120)
        k = chans.index("Fz")
        sup = ((ERP[:, 0, k] - ERP[:, 2, k]) - ERP[:, 1, k])[:, m].mean(-1)
        log_r("\n## H3: o escore da GAT acompanha a supressão do N1 (Fz)? E o marcador de teta?\n")
        log_r("| variante | r com a supressão do N1 (todos) | r nos pacientes | r com o wPLI teta pré 1−2 |")
        log_r("|---|---|---|---|")
        for v in variantes:
            s = np.nanmean(prob[("gat", v)], 0)
            ra = stats.pearsonr(s, sup); rp = stats.pearsonr(s[y == 1], sup[y == 1]); rm = stats.pearsonr(s, marcador)
            log_r(f"| {v} | {ra[0]:+.2f} (p = {ra[1]:.3f}) | {rp[0]:+.2f} (p = {rp[1]:.3f}) | {rm[0]:+.2f} (p = {rm[1]:.3f}) |")

        log_r("\n## H2: que conexões pesam na decisão da GAT? (gradiente × entrada nas arestas, sujeitos de teste)\n")
        iu, ju = np.triu_indices(len(chans), 1)
        idx = {r: [chans.index(c) for c in cs] for r, cs in ROI.items()}
        def mask(a, b):
            A_, B_ = set(idx[a]), set(idx[b])
            return np.array([(i in A_ and j in B_) or (i in B_ and j in A_) for i, j in zip(iu, ju)])
        pares = {"motor/FC↔temporal": mask("motor/FC", "temporal"), "motor/FC↔frontal": mask("motor/FC", "frontal"),
                 "frontal↔temporal": mask("frontal", "temporal"), "motor/FC↔posterior": mask("motor/FC", "posterior"),
                 "temporal↔posterior": mask("temporal", "posterior")}
        for v in variantes:
            G = np.nanmean(np.where(np.isnan(prob[("gat", v)])[..., None], np.nan, expl[v][1]), 0)   # (S, E)
            g = np.abs(G).mean(0); g = g / g.mean()
            top = np.argsort(-g)[:8]
            log_r(f"- **{v}**: arestas com maior |saliência| (relativa à média): "
                  + ", ".join(f"{chans[iu[e]]}–{chans[ju[e]]} {g[e]:.1f}" for e in top))
            log_r("  - por par de regiões (média relativa): "
                  + ", ".join(f"{n} {g[msk].mean():.2f}" for n, msk in pares.items()))
    (out / "resumo.md").write_text("# Botão-tom: conectividade por condição e GAT\n\n" + "\n".join(resumo) + "\n",
                                   encoding="utf-8")
    log(f"\n[botão-tom] fim em {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
