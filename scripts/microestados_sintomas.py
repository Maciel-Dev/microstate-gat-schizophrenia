"""Caminho A: duração do microestado D × sintomas, dentro dos pacientes (Pittsburgh e Budapeste).

    python -m scripts.microestados_sintomas

Plano fixado antes de olhar (doc, 24/11 17h35):
  * primário: duração de D × gravidade das alucinações (Kindler et al., 2011: D encurta durante
    alucinações auditivas). Pittsburgh: nota global de alucinações da SAPS (SAPS_Q7); Budapeste:
    PANSS P3. Spearman por coorte, combinação pelo z de Fisher, efeito esperado negativo;
  * especificidade: o mesmo com sintomas negativos (SANS, soma das cinco notas globais; PANSS
    negativa), onde não se espera relação; dose em equivalentes de clorpromazina como covariável.
Depois do resultado (exploratório, marcado assim no resumo): SANS × os 12 parâmetros com FDR,
ajuste por idade, % mascarado e GEV, mapas do ASEEG e domínios da SANS.

Entradas: runs/_microestados_{pittsburgh,racz}/parametros.csv,
database_novas/pittsburgh/ds00394{4,7}/phenotype/{saps,sans,medication}.tsv e a planilha do Racz.
Saídas: runs/_microestados_sintomas/{resumo.md, dispersao_D_SANS.png/.pdf}.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.microestados_aseeg import fdr  # noqa: E402
from scripts.microestados_replicacao import _planilha_racz  # noqa: E402

MAX_MASCARADO = 50.0                                   # o mesmo critério da meta-análise
GLOBAIS_SANS = ("SANS_Q7", "SANS_Q13", "SANS_Q17", "SANS_Q22", "SANS_Q25")
DOMINIOS_SANS = ("afeto embotado", "alogia", "avolição", "anedonia", "atenção")
PARAMS = tuple(f"{m}_{c}" for c in "ABCD" for m in ("cobertura", "ocorrencia", "duracao"))


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def pacientes(base: str) -> list[dict]:
    with open(ROOT / "runs" / f"_microestados_{base}" / "parametros.csv", encoding="utf-8") as fh:
        return [l for l in csv.DictReader(fh) if l["grupo"] == "1" and num(l["mascarado_pct"]) <= MAX_MASCARADO]


def fenotipo_pittsburgh(raiz: Path) -> dict[str, dict[str, float]]:
    """sub-XXXX → itens da SAPS e da SANS e CPZ; o sufixo A do ds003947 cai (mesma pessoa)."""
    out: dict[str, dict[str, float]] = {}
    for ds in ("ds003944", "ds003947"):
        for arq in ("saps", "sans", "medication"):
            f = raiz / "database_novas" / "pittsburgh" / ds / "phenotype" / f"{arq}.tsv"
            for r in csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"):
                k = re.sub(r"[A-Za-z]+$", "", r["participant_id"])
                d = out.setdefault(k, {})
                for c, v in r.items():
                    if c != "participant_id" and c not in d:
                        d[c] = num(v)
    return out


def panss_racz(raiz: Path) -> dict[str, dict[str, str]]:
    import zipfile
    import xml.etree.ElementTree as ET
    M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(raiz / "database_novas" / "racz" / "schizophrenia_EI_dynamics_table.xlsx")
    ss = ["".join(t.text or "" for t in si.iter(M + "t"))
          for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(M + "si")]
    linhas = []
    for r in ET.fromstring(z.read("xl/worksheets/sheet4.xml")).iter(M + "row"):
        d = {}
        for c in r.findall(M + "c"):
            v = c.find(M + "v")
            d["".join(ch for ch in c.get("r") if ch.isalpha())] = (
                (ss[int(v.text)] if c.get("t") == "s" else v.text) if v is not None else "")
        linhas.append(d)
    cab = linhas[0]
    return {l.get("A"): {cab[k]: v for k, v in l.items() if k in cab} for l in linhas[1:] if l.get("A")}


def spearman(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    r, p = stats.spearmanr(x[m], y[m])
    return float(r), float(p), int(m.sum())


def parcial(x, y, covs):
    """Spearman parcial: resíduos dos postos depois de regredir os postos das covariáveis."""
    m = np.isfinite(x) & np.isfinite(y) & np.all([np.isfinite(c) for c in covs], axis=0)
    X = np.column_stack([np.ones(m.sum())] + [stats.rankdata(c[m]) for c in covs])
    res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    r, p = stats.pearsonr(res(stats.rankdata(x[m])), res(stats.rankdata(y[m])))
    return float(r), float(p), int(m.sum())


def fisher(pares):
    w = np.array([n - 3 for _, n in pares], float)
    z = np.sum(w * np.arctanh([r for r, _ in pares])) / w.sum()
    se = 1 / np.sqrt(w.sum())
    return float(np.tanh(z)), float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se)), float(2 * stats.norm.sf(abs(z / se)))


def figura(D, N, saida: Path, r: float, p: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TINTA, SUAVE, GRADE, COR = "#1f1f1e", "#6b6a66", "#d9d8d4", "#2a78d6"
    m = np.isfinite(D) & np.isfinite(N)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    rng = np.random.default_rng(0)
    ax.scatter(N[m] + rng.uniform(-0.18, 0.18, m.sum()), D[m], s=36, color=COR, edgecolor="#fcfcfb", lw=1.5, zorder=3)
    niveis = np.unique(N[m])
    med = [np.median(D[m][N[m] == v]) for v in niveis]
    ax.plot(niveis, med, color=TINTA, lw=2, zorder=4, label="mediana por nota")
    ax.set_xlabel("SANS, soma das cinco notas globais", fontsize=9, color=SUAVE)
    ax.set_ylabel("Duração média do microestado D (ms)", fontsize=9, color=SUAVE)
    ax.set_title(f"Pittsburgh, primeiro episódio (n = {m.sum()})\nρ de Spearman = {r:+.2f}, p = {p:.4f}",
                 fontsize=10, color=TINTA, loc="left")
    ax.grid(color=GRADE, lw=0.6); ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(GRADE)
    ax.tick_params(colors=SUAVE, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(saida.with_suffix(".png"), dpi=200, facecolor="#fcfcfb")
    fig.savefig(saida.with_suffix(".pdf"), facecolor="#fcfcfb")
    plt.close(fig)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--raiz", default=str(ROOT))
    args = a.parse_args()
    raiz = Path(args.raiz)
    out = ROOT / "runs" / "_microestados_sintomas"
    out.mkdir(parents=True, exist_ok=True)
    R = []
    pr = lambda s="": (print(s), R.append(s))

    feno = fenotipo_pittsburgh(raiz)
    P = pacientes("pittsburgh")
    sp = [feno.get(l["sujeito"], {}) for l in P]
    D_p = np.array([num(l["duracao_D"]) for l in P])
    H_p = np.array([f.get("SAPS_Q7", np.nan) for f in sp])
    N_p = np.array([np.sum([f.get(k, np.nan) for k in GLOBAIS_SANS]) for f in sp])
    C_p = np.array([f.get("CPZ_at_scan", np.nan) for f in sp])

    panss, demo = panss_racz(raiz), _planilha_racz(raiz)
    Rz = pacientes("racz")
    D_r = np.array([num(l["duracao_D"]) for l in Rz])
    H_r = np.array([num(panss.get(l["sujeito"], {}).get("P3")) for l in Rz])
    N_r = np.array([num(panss.get(l["sujeito"], {}).get("SUM(n)")) for l in Rz])
    C_r = np.array([num(demo.get(l["sujeito"], {}).get("cpz")) for l in Rz])

    pr("# Duração do microestado D × sintomas, dentro dos pacientes\n")
    pr("Spearman; parcial por dose (postos da CPZ). Mesma exclusão de gravações da meta-análise.\n")
    for titulo, (Hp, Hr), rot in (("## Primário: alucinações (plano fixado antes)", (H_p, H_r), "SAPS global de alucinações / PANSS P3"),
                                  ("## Especificidade: sintomas negativos (plano fixado antes)", (N_p, N_r), "SANS (globais) / PANSS negativa")):
        pr(titulo + "\n")
        pr("| coorte | medida | n | ρ | p | ρ parcial (CPZ) | p |")
        pr("|---|---|---|---|---|---|---|")
        pares = []
        for coorte, D, H, C, medida in (("Pittsburgh", D_p, Hp, C_p, rot.split(" / ")[0]),
                                        ("Budapeste", D_r, Hr, C_r, rot.split(" / ")[1])):
            r, p, n = spearman(D, H)
            rp, pp, _ = parcial(D, H, [C])
            pares.append((r, n))
            pr(f"| {coorte} | {medida} | {n} | {r:+.2f} | {p:.4f} | {rp:+.2f} | {pp:.4f} |")
        g, lo, hi, p = fisher(pares)
        pr(f"\nCombinado (z de Fisher): ρ = {g:+.2f} [{lo:+.2f}, {hi:+.2f}], p = {p:.4f}.\n")

    pr("## Exploratório (definido depois de ver o resultado de especificidade)\n")
    res = []
    for k in PARAMS:
        r, p, n = spearman(np.array([num(l[k]) for l in P]), N_p)
        res.append((k, r, p, n))
    q = fdr([x[2] for x in res])
    pr("SANS × os 12 parâmetros no Pittsburgh, com FDR:\n")
    pr("| parâmetro | ρ | p | q |")
    pr("|---|---|---|---|")
    for (k, r, p, n), qq in zip(res, q):
        pr(f"| {k.replace('_', ' ')} | {r:+.2f} | {p:.4f} | {qq:.3f} |")
    covs = [np.array([num(l[c]) for l in P]) for c in ("idade", "mascarado_pct", "gev")]
    r, p, n = parcial(D_p, N_p, covs)
    pr(f"\nDuração de D × SANS, parcial por idade, % mascarado e GEV: ρ = {r:+.2f}, p = {p:.4f} (n = {n}).")
    r, p, n = spearman(np.array([num(l["duracao_D__mapas_aseeg"]) for l in P]), N_p)
    pr(f"Com os mapas do ASEEG: ρ = {r:+.2f}, p = {p:.4f}.")
    pr("Por domínio da SANS: " + "; ".join(
        f"{nome} ρ = {spearman(D_p, np.array([f.get(k, np.nan) for f in sp]))[0]:+.2f} "
        f"(p = {spearman(D_p, np.array([f.get(k, np.nan) for f in sp]))[1]:.3f})"
        for nome, k in zip(DOMINIOS_SANS, GLOBAIS_SANS)) + ".")
    r, p, _ = spearman(D_p, N_p)
    figura(D_p, N_p, out / "dispersao_D_SANS", r, p)
    (out / "resumo.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
