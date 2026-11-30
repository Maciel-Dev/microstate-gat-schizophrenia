"""Caminho A, passo 1: microestados A–D no ASEEG (olhos fechados e abertos).

    python -m scripts.microestados_aseeg
    python -m scripts.microestados_aseeg --raiz D:\\Codes\\GAT-Mestrado --saida runs\\_microestados_aseeg

Entradas: healthy/aseeg/<nN>/{EC,EO}.mat e schizophrenia/aseeg/<szN>/{EC,EO}.mat (19 canais,
128 Hz, ordem conferida pela topografia em 24/11/2026) e database_novas/aseeg/participants_info.xlsx
(Sheet1 = pacientes, Sheet2 = controles; idade e sexo).

Saídas:
  runs/_microestados_aseeg/{console.log, parametros.csv, mapas.npz, resumo.md}
  data_processed/aseeg_microestados/<sujeito>__<EC|EO>.npz  (rótulo por amostra, para a conectividade)

Hipóteses (documento dos três caminhos, Caminho A):
  H1  nos pacientes, C mais frequente/presente e D mais curto (Rieger et al., 2016; da Cruz et al., 2020)
  H2  ao abrir os olhos, o microestado B aumenta menos nos pacientes (Seitzman et al., 2017)
Os demais parâmetros entram como exploração, com correção FDR.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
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

SFREQ = 128.0
CONDS = ("EC", "EO")


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n"); self.f.flush()


def carregar_mat(path: Path) -> np.ndarray:
    import h5py
    with h5py.File(path, "r") as f:
        x = np.asarray(f["preprocessed_data"], dtype=np.float64)
    return x.T if x.shape[0] != 19 else x


def _folha_xlsx(path: Path, n: int) -> list[list[str]]:
    """Planilha n (1, 2, …) de um .xlsx como linhas de texto, sem depender do openpyxl."""
    import zipfile
    from xml.etree import ElementTree
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        raiz = ElementTree.fromstring(z.read(f"xl/worksheets/sheet{n}.xml"))
    linhas = []
    for row in raiz.iter(f"{{{ns['m']}}}row"):
        cel = {}
        for c in row.findall("m:c", ns):
            col = 0
            for ch in re.match(r"[A-Z]+", c.get("r")).group():
                col = col * 26 + ord(ch) - 64
            v = c.find("m:v", ns)
            txt = shared[int(v.text)] if c.get("t") == "s" and v is not None else (v.text if v is not None else "")
            cel[col - 1] = (txt or "").strip()
        linhas.append([cel.get(i, "") for i in range(max(cel) + 1)] if cel else [])
    return linhas


def demografia(xlsx: Path) -> dict[str, tuple[float, str]]:
    """participants_info.xlsx do ASEEG: planilha 1 = pacientes (szN), planilha 2 = controles (nN)."""
    out = {}
    for n, pre in ((1, "sz"), (2, "n")):
        for r in _folha_xlsx(xlsx, n)[1:]:
            if len(r) < 3 or not r[0].strip().isdigit():
                continue
            idade = float(r[2]) if r[2] else np.nan
            out[f"{pre}{int(r[0])}"] = (idade, r[1][:1].upper() if r[1] else "?")
    return out


def gravacoes(raiz: Path):
    out = []
    for pasta, grupo in (("healthy", 0), ("schizophrenia", 1)):
        for d in sorted((raiz / pasta / "aseeg").glob("*"), key=lambda p: (len(p.name), p.name)):
            for c in CONDS:
                if (d / f"{c}.mat").exists():
                    out.append((d.name, grupo, c, d / f"{c}.mat"))
    return out


def fdr(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q); out[o] = np.minimum(q, 1)
    return out


def ols_grupo(yv, grupo, idade, sexo):
    from scipy import stats
    ok = np.isfinite(yv) & np.isfinite(idade)
    X = np.column_stack([np.ones(ok.sum()), grupo[ok], (idade[ok] - np.nanmean(idade)) / 10, (sexo[ok] == "M").astype(float)])
    b, *_ = np.linalg.lstsq(X, yv[ok], rcond=None)
    r = yv[ok] - X @ b
    gl = ok.sum() - X.shape[1]
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (r @ r) / gl)
    return b[1], 2 * stats.t.sf(abs(b[1] / se[1]), gl)


def cohen_d(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raiz", default=str(ROOT))
    p.add_argument("--xlsx", default=None)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--saida", default=str(Path("runs") / "_microestados_aseeg"))
    p.add_argument("--rotulos", default=None, help="pasta dos rótulos por amostra")
    args = p.parse_args()
    from scipy import stats
    from src.microestados import (CANAIS_19, CLASSES, kmeans_modificado, ordenar_por_canonicos,
                                  parametros, picos_gfp, preprocessar, retroajustar)

    raiz = Path(args.raiz)
    out = ROOT / args.saida
    out.mkdir(parents=True, exist_ok=True)
    pasta_rot = Path(args.rotulos) if args.rotulos else ROOT / "data_processed" / "aseeg_microestados"
    pasta_rot.mkdir(parents=True, exist_ok=True)
    log = Log(out / "console.log")
    t0 = time.time()
    log(f"[microestados] {time.strftime('%d/%m/%Y %H:%M')} → {out}")
    demo = demografia(Path(args.xlsx) if args.xlsx else raiz / "database_novas" / "aseeg" / "participants_info.xlsx")
    lista = gravacoes(raiz)
    log(f"[microestados] {len(lista)} gravações, {len({s for s, *_ in lista})} sujeitos")

    # 1) mapas individuais
    sinais, individuais = {}, []
    for k_, (s, g, c, f) in enumerate(lista):
        x = preprocessar(carregar_mat(f), SFREQ)
        sinais[(s, c)] = x
        i, _ = picos_gfp(x)
        M, _, gev = kmeans_modificado(x[:, i].T, args.k, n_init=10, rng=k_)
        individuais.append(M)
    log(f"[microestados] mapas individuais prontos ({time.time() - t0:.0f} s)")

    # 2) mapas-modelo comuns e por grupo
    todos = np.concatenate(individuais)
    M, _, gev_grupo = kmeans_modificado(todos, args.k, n_init=100, rng=0)
    modelos, casamento = ordenar_por_canonicos(M)
    grupo_de = np.repeat([g for _, g, _, _ in lista], args.k)
    cond_de = np.repeat([c for *_, c, _ in lista], args.k)
    sub = {}
    for nome, m in (("controles", grupo_de == 0), ("pacientes", grupo_de == 1), ("EC", cond_de == "EC"), ("EO", cond_de == "EO")):
        Mg, _, _ = kmeans_modificado(todos[m], args.k, n_init=50, rng=1)
        Mg, _ = ordenar_por_canonicos(Mg)
        sub[nome] = Mg
    np.savez(out / "mapas.npz", modelos=modelos, canais=np.array(CANAIS_19), **{f"mapas_{k}": v for k, v in sub.items()})

    # 3) retroajuste e parâmetros
    linhas = []
    for s, g, c, f in lista:
        lab, gev = retroajustar(sinais[(s, c)], modelos)
        np.savez_compressed(pasta_rot / f"{s}__{c}.npz", rotulos=lab, sfreq=SFREQ)
        idade, sexo = demo.get(s, (np.nan, "?"))
        linhas.append({"sujeito": s, "grupo": g, "condicao": c, "idade": idade, "sexo": sexo, "gev": gev,
                       **parametros(lab, SFREQ, args.k)})
    with open(out / "parametros.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)
    log(f"[microestados] retroajuste pronto ({time.time() - t0:.0f} s)")

    # 4) resumo
    resumo = []
    rlog = lambda s_="": (log(s_), resumo.append(s_))
    rlog("## Mapas-modelo\n")
    rlog(f"k = {args.k}; variância explicada no agrupamento dos mapas individuais: {gev_grupo:.1%}. "
         f"Correlação de cada mapa com a topografia canônica: " +
         ", ".join(f"{n} {v:.2f}" for n, v in zip(CLASSES, casamento)) + ".")
    for nome, Mg in sub.items():
        rlog(f"- mapas só com {nome}: correlação com os mapas comuns " +
             ", ".join(f"{n} {abs(float(Mg[j] @ modelos[j])):.2f}" for j, n in enumerate(CLASSES[:args.k])))
    params = [k for k in linhas[0] if k.split("_")[0] in ("cobertura", "ocorrencia", "duracao")]
    D = {c: {k: np.array([l[k] for l in linhas if l["condicao"] == c]) for k in list(linhas[0])} for c in CONDS}
    gev = {c: D[c]["gev"].astype(float) for c in CONDS}
    rlog(f"\nGEV do retroajuste por gravação: EC {np.mean(gev['EC']):.1%}, EO {np.mean(gev['EO']):.1%}.")
    rlog(f"Sujeitos: EC {len(D['EC']['sujeito'])} ({int((D['EC']['grupo'] == 1).sum())} pacientes), "
         f"EO {len(D['EO']['sujeito'])} ({int((D['EO']['grupo'] == 1).sum())} pacientes).")
    idades = {c: D[c]["idade"].astype(float) for c in CONDS}
    a = idades["EC"]; gg = D["EC"]["grupo"]
    rlog(f"Idade: controles {np.nanmean(a[gg == 0]):.1f} ± {np.nanstd(a[gg == 0], ddof=1):.1f}, pacientes "
         f"{np.nanmean(a[gg == 1]):.1f} ± {np.nanstd(a[gg == 1], ddof=1):.1f} (p = "
         f"{stats.ttest_ind(a[gg == 1], a[gg == 0], nan_policy='omit').pvalue:.3f}).")

    rlog("\n## Paciente × controle, por condição\n")
    rlog("Média ± DP; d = paciente − controle; p ajustado por idade e sexo (regressão); q = FDR sobre os "
         f"{2 * len(params)} testes.\n")
    rlog("| parâmetro | condição | controles | pacientes | d | p | q |")
    rlog("|---|---|---|---|---|---|---|")
    res = []
    for c in CONDS:
        gg = D[c]["grupo"].astype(int)
        for k in params:
            v = D[c][k].astype(float)
            b, pv = ols_grupo(v, gg, D[c]["idade"].astype(float), D[c]["sexo"])
            res.append((k, c, v[gg == 0], v[gg == 1], cohen_d(v[gg == 1], v[gg == 0]), pv))
    q = fdr([r[-1] for r in res])
    for (k, c, a, b, d, pv), qq in zip(res, q):
        rlog(f"| {k.replace('_', ' ')} | {c} | {np.nanmean(a):.2f} ± {np.nanstd(a, ddof=1):.2f} | "
             f"{np.nanmean(b):.2f} ± {np.nanstd(b, ddof=1):.2f} | {d:+.2f} | {pv:.4f} | {qq:.3f} |")

    rlog("\n## Olhos abertos − fechados, por grupo (só quem tem as duas condições)\n")
    ids = sorted(set(D["EC"]["sujeito"]) & set(D["EO"]["sujeito"]), key=lambda s: (s[0], int(re.sub(r"\D", "", s))))
    idx = {c: {s: i for i, s in enumerate(D[c]["sujeito"])} for c in CONDS}
    gg = np.array([D["EC"]["grupo"][idx["EC"][s]] for s in ids]).astype(int)
    rlog(f"{len(ids)} sujeitos ({int((gg == 1).sum())} pacientes).\n")
    rlog("| parâmetro | Δ controles (p) | Δ pacientes (p) | grupo × condição: d (p) | q (FDR) |")
    rlog("|---|---|---|---|---|")
    res2 = []
    for k in params:
        dv = np.array([float(D["EO"][k][idx["EO"][s]]) - float(D["EC"][k][idx["EC"][s]]) for s in ids])
        a, b = dv[gg == 0], dv[gg == 1]
        res2.append((k, a, b, stats.ttest_ind(b, a, nan_policy="omit").pvalue))
    q2 = fdr([r[3] for r in res2])
    for (k, a, b, pi), qq in zip(res2, q2):
        rlog(f"| {k.replace('_', ' ')} | {np.nanmean(a):+.2f} ({stats.ttest_1samp(a, 0, nan_policy='omit').pvalue:.4f}) | "
             f"{np.nanmean(b):+.2f} ({stats.ttest_1samp(b, 0, nan_policy='omit').pvalue:.4f}) | "
             f"{cohen_d(b, a):+.2f} ({pi:.4f}) | {qq:.4f} |")

    rlog("\n## Hipóteses\n")
    for c in CONDS:
        gg_c = D[c]["grupo"].astype(int)
        for k, sentido in (("cobertura_C", "+"), ("ocorrencia_C", "+"), ("duracao_D", "−")):
            v = D[c][k].astype(float)
            rlog(f"- H1 {c}, {k.replace('_', ' ')} (esperado {sentido} nos pacientes): d = "
                 f"{cohen_d(v[gg_c == 1], v[gg_c == 0]):+.2f}")
    kB = [r for r in res2 if r[0] == "cobertura_B"][0]
    rlog(f"- H2, aumento da cobertura de B ao abrir os olhos: controles {np.nanmean(kB[1]):+.2f} pontos, "
         f"pacientes {np.nanmean(kB[2]):+.2f} (diferença d = {cohen_d(kB[2], kB[1]):+.2f}, "
         f"p = {stats.ttest_ind(kB[2], kB[1], nan_policy='omit').pvalue:.4f})")
    (out / "resumo.md").write_text("# Microestados A–D no ASEEG\n\n" + "\n".join(resumo) + "\n", encoding="utf-8")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    log(f"\n[microestados] fim em {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
