"""Caminho A: meta-análise dos parâmetros de microestado entre as coortes de repouso.

    python -m scripts.microestados_meta

Plano fixado antes de rodar Racz e adolescentes (doc, 24/11 17h40):
  * desfechos primários: cobertura de C (esperada maior nos pacientes) e de D (esperada menor);
    secundários: ocorrência e duração de C e D; os demais parâmetros vão só na tabela completa;
  * g de Hedges (pacientes − controles) por coorte, efeitos aleatórios de DerSimonian–Laird;
  * mapas próprios de cada coorte; sensibilidade com os mapas do ASEEG;
  * moderador: estágio (crônico: ASEEG, Olejarczyk, Racz; início: Pittsburgh, adolescentes).
Sensibilidades extras: ASEEG de olhos abertos no lugar de olhos fechados; sem os adolescentes
(touca de 16 canais, sem Fp1, Fp2 e Fz).

Entradas: runs/_microestados_<base>/parametros.csv. Saídas em runs/_microestados_meta/.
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

# rótulo, pasta, condição, estágio
COORTES = [
    ("ASEEG", "aseeg", "EC", "crônico"),
    ("Varsóvia (Olejarczyk)", "olejarczyk", "EC", "crônico"),
    ("Budapeste (Racz)", "racz", "EC", "crônico"),
    ("Moscou (adolescentes)", "teenagers", "EC", "início"),
    ("Pittsburgh (1º episódio)", "pittsburgh", "EO", "início"),
]
PRIMARIOS = ("cobertura_C", "cobertura_D")
SECUNDARIOS = ("ocorrencia_C", "duracao_C", "ocorrencia_D", "duracao_D")
TODOS = tuple(f"{m}_{c}" for c in "ABCD" for m in ("cobertura", "ocorrencia", "duracao"))


MAX_MASCARADO = 50.0          # % do tempo marcado como olho/artefato acima do qual a gravação sai
EXCLUIDOS: dict[str, list[str]] = {}


def ler(base: str, cond: str) -> list[dict]:
    with open(ROOT / "runs" / f"_microestados_{base}" / "parametros.csv", encoding="utf-8") as fh:
        linhas = [l for l in csv.DictReader(fh) if l.get("condicao", cond) == cond]
    fora = [l["sujeito"] for l in linhas if float(l.get("mascarado_pct", 0) or 0) > MAX_MASCARADO]
    EXCLUIDOS[base] = fora
    return [l for l in linhas if l["sujeito"] not in fora]


def hedges(linhas: list[dict], k: str) -> tuple[float, float, int, int]:
    """g (pacientes − controles) e variância amostral."""
    v = np.array([float(l[k]) if l.get(k, "") not in ("", "nan") else np.nan for l in linhas])
    y = np.array([int(l["grupo"]) for l in linhas])
    a, b = v[(y == 0) & np.isfinite(v)], v[(y == 1) & np.isfinite(v)]
    n0, n1 = len(a), len(b)
    sp = np.sqrt(((n0 - 1) * a.var(ddof=1) + (n1 - 1) * b.var(ddof=1)) / (n0 + n1 - 2))
    d = (b.mean() - a.mean()) / sp
    g = d * (1 - 3 / (4 * (n0 + n1) - 9))
    return g, (n0 + n1) / (n0 * n1) + g ** 2 / (2 * (n0 + n1)), n0, n1


def dersimonian_laird(g: np.ndarray, v: np.ndarray) -> dict:
    w = 1 / v
    fixo = np.sum(w * g) / np.sum(w)
    Q = float(np.sum(w * (g - fixo) ** 2))
    k = len(g)
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / C) if k > 1 else 0.0
    ws = 1 / (v + tau2)
    est = float(np.sum(ws * g) / np.sum(ws))
    se = float(np.sqrt(1 / np.sum(ws)))
    z = est / se
    return {"g": est, "se": se, "lo": est - 1.96 * se, "hi": est + 1.96 * se, "p": float(2 * stats.norm.sf(abs(z))),
            "tau2": tau2, "Q": Q, "p_Q": float(stats.chi2.sf(Q, k - 1)) if k > 1 else np.nan,
            "I2": max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0, "k": k}


def meta(efeitos: list[dict]) -> dict:
    """Geral, por estágio e diferença entre estágios (Q entre subgrupos, efeitos aleatórios)."""
    g = np.array([e["g"] for e in efeitos]); v = np.array([e["v"] for e in efeitos])
    out = {"todas": dersimonian_laird(g, v)}
    for est in ("crônico", "início"):
        m = np.array([e["estagio"] == est for e in efeitos])
        out[est] = dersimonian_laird(g[m], v[m])
    s = [out["crônico"], out["início"]]
    w = np.array([1 / x["se"] ** 2 for x in s]); gs = np.array([x["g"] for x in s])
    media = np.sum(w * gs) / np.sum(w)
    Qb = float(np.sum(w * (gs - media) ** 2))
    out["entre"] = {"Q": Qb, "p": float(stats.chi2.sf(Qb, 1))}
    return out


def efeitos_de(k: str, coortes, sufixo: str = "") -> list[dict]:
    lista = []
    for rot, base, cond, estagio in coortes:
        linhas = ler(base, cond)
        chave = k if base == "aseeg" else k + sufixo           # o ASEEG já usa os próprios mapas
        g, v, n0, n1 = hedges(linhas, chave)
        lista.append({"coorte": rot, "base": base, "cond": cond, "estagio": estagio, "g": g, "v": v, "n0": n0, "n1": n1})
    return lista


def fmt(r: dict) -> str:
    return f"{r['g']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}], p = {r['p']:.3f}"


def figura(res: dict, saida: Path, chaves=PRIMARIOS) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COR = {"crônico": "#2a78d6", "início": "#eb6834"}            # paleta validada (validate_palette.js)
    TINTA, SUAVE, GRADE = "#1f1f1e", "#6b6a66", "#d9d8d4"
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, k in zip(eixos, chaves):
        ef, m = res[k]["efeitos"], res[k]["meta"]
        linhas = []                                               # (rótulo, g, lo, hi, tipo, estágio, peso)
        for est, nome in (("crônico", "Crônicos"), ("início", "Início da doença")):
            sub = [e for e in ef if e["estagio"] == est]
            wt = 1 / (np.array([e["v"] for e in sub]) + m[est]["tau2"])
            for e, w in zip(sub, wt):
                se = np.sqrt(e["v"])
                linhas.append((f"{e['coorte']}  ({e['n1']} + {e['n0']})", e["g"], e["g"] - 1.96 * se, e["g"] + 1.96 * se, "c", est, w))
            linhas.append((f"{nome}: combinado", m[est]["g"], m[est]["lo"], m[est]["hi"], "d", est, None))
        linhas.append(("Todas as coortes", m["todas"]["g"], m["todas"]["lo"], m["todas"]["hi"], "d", None, None))
        ypos = []
        y = 0.0
        for i, l in enumerate(linhas):
            ypos.append(y)
            y -= 1.0 if l[4] == "c" else 1.4
        wmax = max(l[6] for l in linhas if l[6] is not None)
        for (rot, g, lo, hi, tipo, est, w), yy in zip(linhas, ypos):
            cor = COR.get(est, TINTA)
            if tipo == "c":
                ax.plot([lo, hi], [yy, yy], color=cor, lw=2, solid_capstyle="round", zorder=2)
                ax.scatter([g], [yy], s=40 + 160 * w / wmax, marker="s", color=cor, edgecolor="#fcfcfb", lw=2, zorder=3)
            else:
                ax.fill([lo, g, hi, g], [yy, yy + 0.28, yy, yy - 0.28], color=cor, zorder=3, lw=0)
            ax.text(1.02, yy, f"{g:+.2f} [{lo:+.2f}, {hi:+.2f}]", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=8.5, color=TINTA if tipo == "d" else SUAVE)
        ax.axvline(0, color=SUAVE, lw=1, zorder=1)
        if ax is eixos[0]:                                        # eixo y compartilhado: rótulos uma vez só
            ax.set_yticks(ypos)
            ax.set_yticklabels([l[0] for l in linhas], fontsize=9, color=TINTA)
            for t, l in zip(ax.get_yticklabels(), linhas):
                if l[4] == "d":
                    t.set_fontweight("bold")
        nome = {"cobertura": "Cobertura", "ocorrencia": "Ocorrência", "duracao": "Duração"}[k.split("_")[0]] + \
            f" do microestado {k[-1]}"
        ax.set_title(f"{nome}\nentre estágios: p = {m['entre']['p']:.3f}", fontsize=10.5, color=TINTA, loc="left")
        ax.set_xlabel("g de Hedges (pacientes − controles)", fontsize=9, color=SUAVE)
        ax.grid(axis="x", color=GRADE, lw=0.6); ax.set_axisbelow(True)
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color(GRADE)
        ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=SUAVE, labelsize=8.5)
        ax.set_xlim(-1.3, 1.3)
    fig.tight_layout(w_pad=11)
    fig.savefig(saida.with_suffix(".png"), dpi=200, facecolor="#fcfcfb")
    fig.savefig(saida.with_suffix(".pdf"), facecolor="#fcfcfb")
    plt.close(fig)


def main():
    argparse.ArgumentParser().parse_args()
    out = ROOT / "runs" / "_microestados_meta"
    out.mkdir(parents=True, exist_ok=True)
    R = []
    pr = lambda s="": (print(s), R.append(s))

    res = {}
    for k in TODOS:
        ef = efeitos_de(k, COORTES)
        res[k] = {"efeitos": ef, "meta": meta(ef)}

    pr("# Meta-análise dos microestados entre coortes\n")
    pr("g de Hedges (pacientes − controles), efeitos aleatórios de DerSimonian–Laird; mapas próprios de cada "
       "coorte. Estágio: crônico = ASEEG, Varsóvia, Budapeste; início = Moscou (adolescentes) e Pittsburgh "
       "(primeiro episódio). Pittsburgh é de olhos abertos; as outras, de olhos fechados.\n")
    pr("## Coortes\n")
    fora = {b: v for b, v in EXCLUIDOS.items() if v}
    pr(f"Gravações com mais de {MAX_MASCARADO:.0f}% do tempo mascarado (olho/artefato) saem: " +
       ("; ".join(f"{b}: {', '.join(v)}" for b, v in fora.items()) if fora else "nenhuma") + ".\n")
    pr("| coorte | condição | estágio | pacientes | controles |")
    pr("|---|---|---|---|---|")
    for e in res["cobertura_C"]["efeitos"]:
        pr(f"| {e['coorte']} | {e['cond']} | {e['estagio']} | {e['n1']} | {e['n0']} |")

    def tabela(chaves, titulo):
        pr(f"\n## {titulo}\n")
        pr("| parâmetro | " + " | ".join(e["coorte"] for e in res[chaves[0]]["efeitos"]) +
           " | crônicos | início | todas | I² (todas) | entre estágios |")
        pr("|---|" + "---|" * (len(COORTES) + 5))
        for k in chaves:
            m = res[k]["meta"]
            pr(f"| {k.replace('_', ' ')} | " + " | ".join(f"{e['g']:+.2f}" for e in res[k]["efeitos"]) +
               f" | {fmt(m['crônico'])} | {fmt(m['início'])} | {fmt(m['todas'])} | {m['todas']['I2']:.0%} | "
               f"p = {m['entre']['p']:.3f} |")

    tabela(PRIMARIOS, "Desfechos primários")
    p_prim = [res[k]["meta"]["crônico"]["p"] for k in PRIMARIOS]
    holm = np.minimum(1, np.maximum.accumulate(np.sort(p_prim) * np.array([2, 1])))[np.argsort(np.argsort(p_prim))]
    pr("\nHolm sobre os dois primários, no subgrupo crônico: " +
       ", ".join(f"{k.replace('_', ' ')} p = {p:.3f}" for k, p in zip(PRIMARIOS, holm)) + ".")
    tabela(SECUNDARIOS, "Desfechos secundários")
    tabela([k for k in TODOS if k not in PRIMARIOS + SECUNDARIOS], "Demais parâmetros (só descritivo)")

    # sensibilidades
    pr("\n## Sensibilidades (desfechos primários)\n")
    pr("| análise | parâmetro | crônicos | início | todas | entre estágios |")
    pr("|---|---|---|---|---|---|")
    variantes = {
        "mapas do ASEEG em todas as coortes": (COORTES, "__mapas_aseeg"),
        "ASEEG de olhos abertos": ([(r, b, "EO" if b == "aseeg" else c, e) for r, b, c, e in COORTES], ""),
        "sem os adolescentes (16 canais)": ([c for c in COORTES if c[1] != "teenagers"], ""),
    }
    for nome, (coortes, suf) in variantes.items():
        for k in PRIMARIOS:
            m = meta(efeitos_de(k, coortes, suf))
            pr(f"| {nome} | {k.replace('_', ' ')} | {fmt(m['crônico'])} | {fmt(m['início'])} | {fmt(m['todas'])} | "
               f"p = {m['entre']['p']:.3f} |")

    figura(res, out / "forest_cobertura_CD")
    figura(res, out / "forest_ocorrenciaC_duracaoD", ("ocorrencia_C", "duracao_D"))   # as medidas de Rieger et al. (2016)
    with open(out / "efeitos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["parametro", "coorte", "condicao", "estagio", "g", "var", "n_controles", "n_pacientes"])
        for k in TODOS:
            for e in res[k]["efeitos"]:
                w.writerow([k, e["coorte"], e["cond"], e["estagio"], f"{e['g']:.4f}", f"{e['v']:.5f}", e["n0"], e["n1"]])
    (out / "resumo.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
