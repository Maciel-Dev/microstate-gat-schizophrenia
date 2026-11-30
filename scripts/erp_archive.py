"""Potenciais evocados do archive: constrói o cache por sujeito e avalia a classificação.

    python -m scripts.erp_archive                  # constrói o que faltar e avalia
    python -m scripts.erp_archive --workers 2
    python -m scripts.erp_archive --trials         # medidas por trial (GAT de potenciais)
    python -m scripts.erp_archive --epochs         # trials contínuos (tempo-frequência)

Cache: data_processed/erp_archive/<sujeito>.npz (3 condições × canais × tempo, 256 Hz).
A checagem contra o ERPdata.csv (médias publicadas com a base, 9 canais) confere a
extração: a correlação das formas de onda deve ficar perto de 1.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
OUT = ROOT / "data_processed" / "erp_archive"
NOVE = ("Fz", "FCz", "Cz", "FC3", "FC4", "C3", "C4", "CP3", "CP4")


def _um(path: str) -> str:
    from src.data.erp import subject_erp
    r = subject_erp(Path(path))
    np.savez(OUT / f"{r['subject']}.npz", erp=r["erp"], n_trials=r["n_trials"],
             channels=np.array(r["channels"]))
    return f"  sujeito {r['subject']}: trials por condição {r['n_trials'].tolist()}"


OUT_T = ROOT / "data_processed" / "erp_archive_trials"


def _um_trials(path: str) -> str:
    from src.data.erp import subject_trial_measures
    r = subject_trial_measures(Path(path))
    np.savez(OUT_T / f"{r['subject']}.npz", cond=r["cond"], M=r["M"], channels=np.array(r["channels"]))
    return f"  sujeito {r['subject']}: {len(r['cond'])} trials"


def construir_trials(workers: int):
    """Medidas por trial (janelas de 50–100 ms), para os grafos de potencial evocado."""
    OUT_T.mkdir(parents=True, exist_ok=True)
    csvs = [p for d in ("healthy", "schizophrenia") for p in (ROOT / d / "archive").glob("*.csv")
            if p.stem.isdigit() and not (OUT_T / f"{p.stem}.npz").exists()]
    print(f"[erp] {len(csvs)} sujeitos a extrair por trial", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for msg in pool.map(_um_trials, map(str, sorted(csvs, key=lambda p: int(p.stem)))):
            print(msg, flush=True)


OUT_E = ROOT / "data_processed" / "erp_archive_epochs"


def _um_epochs(path: str) -> str:
    from src.data.erp import subject_epochs
    r = subject_epochs(Path(path))
    np.savez(OUT_E / f"{r['subject']}.npz", cond=r["cond"], X=r["X"], channels=np.array(r["channels"]))
    return f"  sujeito {r['subject']}: {len(r['cond'])} trials"


def construir_epochs(workers: int):
    """Trials contínuos a 128 Hz (−1 a +1 s), para medidas de tempo-frequência."""
    OUT_E.mkdir(parents=True, exist_ok=True)
    csvs = [p for d in ("healthy", "schizophrenia") for p in (ROOT / d / "archive").glob("*.csv")
            if p.stem.isdigit() and not (OUT_E / f"{p.stem}.npz").exists()]
    print(f"[erp] {len(csvs)} sujeitos a extrair (trials contínuos)", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for msg in pool.map(_um_epochs, map(str, sorted(csvs, key=lambda p: int(p.stem)))):
            print(msg, flush=True)


def construir(workers: int):
    OUT.mkdir(parents=True, exist_ok=True)
    csvs = [p for d in ("healthy", "schizophrenia") for p in (ROOT / d / "archive").glob("*.csv")
            if p.stem.isdigit() and not (OUT / f"{p.stem}.npz").exists()]
    print(f"[erp] {len(csvs)} sujeitos a extrair", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for msg in pool.map(_um, map(str, sorted(csvs, key=lambda p: int(p.stem)))):
            print(msg, flush=True)


def carregar():
    import pandas as pd
    demo = pd.read_csv(ROOT / "healthy" / "archive" / "demographic.csv", skipinitialspace=True)
    demo.columns = [c.strip() for c in demo.columns]
    grupo = dict(zip(demo.subject, demo.group))
    dados = {}
    for f in sorted(OUT.glob("*.npz"), key=lambda p: int(p.stem)):
        z = np.load(f)
        dados[int(f.stem)] = (z["erp"], [str(c) for c in z["channels"]], z["n_trials"])
    return dados, grupo


def conferir(dados):
    """Correlação com o ERPdata.csv (Cz, tom passivo) — valida a extração."""
    import pandas as pd
    from scipy.signal import resample_poly
    e = pd.read_csv(ROOT / "healthy" / "archive" / "ERPdata.csv", usecols=["subject", "condition", "Cz"])
    rs = []
    for s, (erp, chans, _) in dados.items():
        ref = e[(e.subject == s) & (e.condition == 2)].Cz.to_numpy()
        if ref.size == 0 or "Cz" not in chans:
            continue
        ref = resample_poly(ref, 1, 4)
        n = min(ref.size, erp.shape[-1])
        rs.append(np.corrcoef(ref[:n], erp[1, chans.index("Cz"), :n])[0, 1])
    print(f"[erp] correlação com o ERPdata.csv (Cz, tom passivo): mediana {np.median(rs):.3f}, "
          f"mínima {np.min(rs):.3f} ({len(rs)} sujeitos)")


def _cv(X, y, reps: int):
    """AUC de regressão logística (C por validação cruzada interna) em 5-fold repetido."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    aucs = []
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=0).split(X, y))
    for r in range(reps):
        p = np.zeros(len(y))
        for tr, te in splits[r * 5:(r + 1) * 5]:
            clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
                Cs=np.logspace(-3, 2, 11), cv=4, scoring="roc_auc", max_iter=5000))
            p[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, p))
    return np.mean(aucs), np.std(aucs)


def avaliar(dados, grupo, reps: int = 20):
    from src.data.erp import erp_measures

    sujeitos = sorted(dados)
    y = np.array([grupo[s] for s in sujeitos])
    antigos = np.array([s <= 24 or s >= 66 for s in sujeitos])   # 1ª parte do Kaggle

    def matriz(canais):
        linhas = []
        for s in sujeitos:
            erp, chans, _ = dados[s]
            idx = [chans.index(c) for c in canais]
            m = erp_measures(erp[:, idx], canais)
            linhas.append(np.concatenate([m[k] for k in sorted(m)]))
        return np.array(linhas)

    todos = dados[sujeitos[0]][1]
    print(f"\n[erp] {len(sujeitos)} sujeitos ({(y == 1).sum()} esquizofrenia / {(y == 0).sum()} controles); "
          f"repetições do 5-fold: {reps}")
    for nome, canais in (("9 canais do ERPdata", NOVE), (f"todos os {len(todos)} canais", todos)):
        X = matriz(canais)
        a, sd = _cv(X, y, reps)
        a40, sd40 = _cv(X[antigos], y[antigos], reps)
        print(f"  {nome:22s} ({X.shape[1]:3d} medidas): AUC {a:.3f} ± {sd:.3f} | "
              f"só os 40 antigos {a40:.3f} ± {sd40:.3f}")


TF_CACHE = ROOT / "data_processed" / "erp_archive_tf.npz"


def tf_features() -> tuple[dict[int, np.ndarray], list[str]]:
    """Medidas de tempo-frequência por sujeito (`src.data.erp.tf_measures`), em cache."""
    from src.data.erp import tf_measures
    if TF_CACHE.exists():
        z = np.load(TF_CACHE)
        return {int(s): v for s, v in zip(z["subjects"], z["X"])}, [str(n) for n in z["names"]]
    feats, names = {}, None
    for f in sorted(OUT_E.glob("*.npz"), key=lambda p: int(p.stem)):
        z = np.load(f)
        m = tf_measures(z["X"], z["cond"])
        names = names or [f"{k}@{c}" for k in sorted(m) for c in z["channels"]]
        feats[int(f.stem)] = np.concatenate([m[k] for k in sorted(m)]).astype(np.float32)
        print(f"  tf sujeito {f.stem}", flush=True)
    np.savez(TF_CACHE, subjects=np.array(sorted(feats)), X=np.stack([feats[s] for s in sorted(feats)]),
             names=np.array(names))
    return feats, names


def avaliar_tf(dados, grupo, reps: int = 20):
    """Potenciais evocados × tempo-frequência × os dois juntos (todos os canais)."""
    from src.data.erp import erp_measures
    tf, _ = tf_features()
    sujeitos = sorted(set(dados) & set(tf))
    y = np.array([grupo[s] for s in sujeitos])
    erp = np.array([np.concatenate([v for _, v in sorted(erp_measures(dados[s][0], dados[s][1]).items())])
                    for s in sujeitos])
    X_tf = np.array([tf[s] for s in sujeitos])
    print(f"\n[erp] {len(sujeitos)} sujeitos; repetições do 5-fold: {reps}")
    for nome, X in (("potenciais evocados", erp), ("tempo-frequência", X_tf),
                    ("os dois juntos", np.hstack([erp, X_tf]))):
        a, sd = _cv(X, y, reps)
        print(f"  {nome:20s} ({X.shape[1]:3d} medidas): AUC {a:.3f} ± {sd:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--trials", action="store_true", help="só constrói o cache por trial")
    p.add_argument("--epochs", action="store_true", help="só constrói o cache de trials contínuos")
    p.add_argument("--tf", action="store_true", help="avalia tempo-frequência (precisa de --epochs antes)")
    args = p.parse_args()
    if args.trials:
        construir_trials(args.workers)
        return
    if args.epochs:
        construir_epochs(args.workers)
        return
    if args.tf:
        avaliar_tf(*carregar(), args.reps)
        return
    construir(args.workers)
    dados, grupo = carregar()
    conferir(dados)
    avaliar(dados, grupo, args.reps)


if __name__ == "__main__":
    main()
