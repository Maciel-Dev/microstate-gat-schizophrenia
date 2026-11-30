"""Caminho A, robustez da H2: o déficit de reatividade dos microestados sensoriais sobrevive a
escolhas de análise diferentes?

    python -m scripts.microestados_robustez
    python -m scripts.microestados_robustez --raiz D:\\Codes\\GAT-Mestrado --saida runs\\_microestados_robustez

Variantes (cada uma refaz mapas individuais, mapas-modelo comuns e retroajuste):
  base        k = 4, 2–20 Hz, rótulo do pico de GFP estendido até o ponto médio (como no passo 1)
  k5, k6      5 ou 6 mapas; A e B são os mapas que casam com as topografias canônicas
  1-40Hz      filtro de 1 a 40 Hz
  suavizado   segmentos com menos de 4 amostras (≈ 31 ms) absorvidos pelo vizinho
  amostra     rótulo em cada amostra (maior |correlação|), com a mesma suavização

Para cada variante: Δ = olhos abertos − fechados por sujeito; diferença paciente − controle em
Δ (d), p por permutação dos rótulos de grupo (10 mil) e p corrigido pelo máximo |t| entre os
parâmetros da variante (controle da taxa de erro por família). Na variante base, também:
Mann-Whitney, regressão com idade, sexo e GEV, e o GEV por grupo e condição.

Saída: runs/_microestados_robustez/{console.log, resumo.md, variantes.csv}.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.microestados_aseeg import SFREQ, Log, carregar_mat, cohen_d, demografia, gravacoes  # noqa: E402

VARIANTES = {
    "base": dict(k=4, banda=(2.0, 20.0), modo="pico", suav=0),
    "k5": dict(k=5, banda=(2.0, 20.0), modo="pico", suav=0),
    "k6": dict(k=6, banda=(2.0, 20.0), modo="pico", suav=0),
    "1-40Hz": dict(k=4, banda=(1.0, 40.0), modo="pico", suav=0),
    "suavizado": dict(k=4, banda=(2.0, 20.0), modo="pico", suav=4),
    "amostra": dict(k=4, banda=(2.0, 20.0), modo="amostra", suav=4),
}
PARAMS_H2 = ("cobertura_B", "ocorrencia_B", "duracao_B", "cobertura_A", "ocorrencia_A", "duracao_A")


def ordenar_k(M):
    """k ≥ 4 mapas → os 4 que casam com A–D (nessa ordem), seguidos dos demais."""
    from scipy.optimize import linear_sum_assignment
    from src.microestados import _normalizar, mapas_canonicos
    can = mapas_canonicos()
    S = np.abs(_normalizar(M) @ can.T)
    lin, col = linear_sum_assignment(-S)
    escolhidos = lin[np.argsort(col)]
    resto = [i for i in range(len(M)) if i not in set(escolhidos)]
    out = _normalizar(M)[list(escolhidos) + resto]
    sinal = np.sign(np.r_[np.sum(out[:4] * can, 1), np.ones(len(resto))])
    return out * sinal[:, None], S[escolhidos, np.arange(4)]


def suavizar(lab, n_min):
    """Segmentos com menos de n_min amostras recebem o rótulo do segmento anterior (o primeiro,
    o do seguinte). Repete até não sobrar segmento curto."""
    if n_min <= 1:
        return lab
    lab = lab.copy()
    for _ in range(50):
        troca = np.flatnonzero(np.diff(lab)) + 1
        ini, fim = np.r_[0, troca], np.r_[troca, len(lab)]
        curtos = np.flatnonzero((fim - ini) < n_min)
        if len(curtos) == 0:
            break
        for s in curtos:
            lab[ini[s]:fim[s]] = lab[ini[s] - 1] if s > 0 else lab[fim[s]]
    return lab


def retroajustar_amostra(x, mapas):
    X = x.T - x.T.mean(1, keepdims=True)
    proj = (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)) @ mapas.T
    lab = np.argmax(np.abs(proj), 1).astype(np.int8)
    g = x.std(0)
    corr = np.abs(proj[np.arange(len(lab)), lab])
    return lab, float(np.sum((g * corr) ** 2) / np.sum(g ** 2))


def parametros_k(lab, sfreq, k):
    from src.microestados import parametros
    out = parametros(lab, sfreq, min(k, 4))
    return out


def tstat(a, b):
    return (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raiz", default=str(ROOT))
    p.add_argument("--xlsx", default=None)
    p.add_argument("--variantes", default=",".join(VARIANTES))
    p.add_argument("--permutacoes", type=int, default=10000)
    p.add_argument("--saida", default=str(Path("runs") / "_microestados_robustez"))
    args = p.parse_args()
    from scipy import stats
    from src.microestados import kmeans_modificado, picos_gfp, preprocessar, retroajustar

    raiz = Path(args.raiz)
    out = ROOT / args.saida
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "console.log")
    t0 = time.time()
    log(f"[robustez] {time.strftime('%d/%m/%Y %H:%M')} → {out}")
    demo = demografia(Path(args.xlsx) if args.xlsx else raiz / "database_novas" / "aseeg" / "participants_info.xlsx")
    lista = gravacoes(raiz)
    brutos = {(s, c): carregar_mat(f) for s, g, c, f in lista}
    grupo = {s: g for s, g, c, f in lista}
    ids = sorted({s for s, g, c, f in lista if (s, "EC") in brutos and (s, "EO") in brutos},
                 key=lambda s: (s[0], int(re.sub(r"\D", "", s))))
    y = np.array([grupo[s] for s in ids])
    idade = np.array([demo.get(s, (np.nan, "?"))[0] for s in ids])
    sexo = np.array([demo.get(s, (np.nan, "?"))[1] for s in ids])
    log(f"[robustez] {len(ids)} sujeitos com as duas condições ({int(y.sum())} pacientes)")
    rng = np.random.default_rng(0)
    perms = [rng.permutation(y) for _ in range(args.permutacoes)]

    linhas, resumo = [], []
    rlog = lambda s_="": (log(s_), resumo.append(s_))
    rlog("## Interação grupo × condição (Δ = olhos abertos − fechados) por variante\n")
    rlog("d = paciente − controle em Δ; p_perm = permutação dos grupos; p_FWE = máximo |t| entre os 12 "
         "parâmetros da variante.\n")
    rlog("| variante | GEV EC/EO | cobertura B | ocorrência B | duração B | cobertura A | ocorrência A | duração A |")
    rlog("|---|---|---|---|---|---|---|---|")
    guardado = {}
    for nome in [v for v in args.variantes.split(",") if v]:
        cfg = VARIANTES[nome]
        sinais = {key: preprocessar(x, SFREQ, cfg["banda"]) for key, x in brutos.items()}
        individuais = []
        for j, key in enumerate(sorted(sinais)):
            i, _ = picos_gfp(sinais[key])
            M, _, _ = kmeans_modificado(sinais[key][:, i].T, cfg["k"], n_init=10, rng=j)
            individuais.append(M)
        M, _, _ = kmeans_modificado(np.concatenate(individuais), cfg["k"], n_init=100, rng=0)
        modelos, casamento = ordenar_k(M)
        P = {}
        gev = {}
        for key, x in sinais.items():
            if cfg["modo"] == "pico":
                lab, gv = retroajustar(x, modelos)
            else:
                lab, gv = retroajustar_amostra(x, modelos)
            lab = suavizar(lab, cfg["suav"])
            # mapas extras (k > 4) viram a classe 4 ("outros") para não entrar em A–D
            lab = np.where(lab >= 4, 4, lab).astype(np.int8)
            from src.microestados import parametros
            P[key] = parametros(lab, SFREQ, 4)
            gev[key] = gv
        params = list(P[next(iter(P))])
        D = np.array([[P[(s, "EO")][k_] - P[(s, "EC")][k_] for k_ in params] for s in ids])   # (S, 12)
        a, b = D[y == 0], D[y == 1]
        t_obs = np.array([tstat(a[:, j], b[:, j]) for j in range(len(params))])
        nul = np.array([[tstat(D[pp == 0, j], D[pp == 1, j]) for j in range(len(params))] for pp in perms])
        p_perm = (np.abs(nul) >= np.abs(t_obs)).mean(0)
        p_fwe = np.array([(np.abs(nul).max(1) >= abs(t)).mean() for t in t_obs])
        cel = []
        for k_ in PARAMS_H2:
            j = params.index(k_)
            d = cohen_d(b[:, j], a[:, j])
            cel.append(f"{d:+.2f} ({p_perm[j]:.4f}; {p_fwe[j]:.3f})")
            linhas.append({"variante": nome, "parametro": k_, "d": d, "p_perm": p_perm[j], "p_fwe": p_fwe[j],
                           "delta_controles": a[:, j].mean(), "delta_pacientes": b[:, j].mean()})
        ge = np.mean([gev[(s, "EC")] for s in ids]), np.mean([gev[(s, "EO")] for s in ids])
        rlog(f"| {nome} (casamento {', '.join(f'{v:.2f}' for v in casamento)}) | {ge[0]:.0%}/{ge[1]:.0%} | " + " | ".join(cel) + " |")
        guardado[nome] = (D, params, gev, P)
        log(f"  {nome} pronto ({time.time() - t0:.0f} s)")

    if "base" in guardado:
        D, params, gev, P = guardado["base"]
        rlog("\n## Variante base: outras checagens\n")
        gv = {c: np.array([gev[(s, c)] for s in ids]) for c in ("EC", "EO")}
        for c in ("EC", "EO"):
            rlog(f"- GEV {c}: controles {gv[c][y == 0].mean():.1%}, pacientes {gv[c][y == 1].mean():.1%} "
                 f"(p = {stats.ttest_ind(gv[c][y == 1], gv[c][y == 0]).pvalue:.3f})")
        dgev = gv["EO"] - gv["EC"]
        for k_ in ("cobertura_B", "ocorrencia_B", "duracao_A"):
            j = params.index(k_)
            mw = stats.mannwhitneyu(D[y == 1, j], D[y == 0, j]).pvalue
            X = np.column_stack([np.ones(len(y)), y, (idade - np.nanmean(idade)) / 10, (sexo == "M").astype(float), dgev])
            ok = np.isfinite(idade)
            bcoef, *_ = np.linalg.lstsq(X[ok], D[ok, j], rcond=None)
            r = D[ok, j] - X[ok] @ bcoef
            gl = ok.sum() - X.shape[1]
            se = np.sqrt(np.diag(np.linalg.inv(X[ok].T @ X[ok])) * (r @ r) / gl)
            pg = 2 * stats.t.sf(abs(bcoef[1] / se[1]), gl)
            rlog(f"- {k_}: Mann-Whitney p = {mw:.4f}; ajustado por idade, sexo e ΔGEV: efeito de grupo "
                 f"{bcoef[1]:+.2f} (p = {pg:.4f})")
    with open(out / "variantes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)
    (out / "resumo.md").write_text("# Robustez da H2 (ASEEG)\n\n" + "\n".join(resumo) + "\n", encoding="utf-8")
    log(f"\n[robustez] fim em {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
