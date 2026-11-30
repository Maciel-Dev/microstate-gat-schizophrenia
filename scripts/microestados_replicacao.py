"""Caminho A, replicação: microestados e grafos por microestado em outra base de repouso.

    python -m scripts.microestados_replicacao --base olejarczyk     # olhos fechados, 14 + 14
    python -m scripts.microestados_replicacao --base pittsburgh     # olhos abertos, 1º episódio
    python -m scripts.microestados_replicacao --base racz           # olhos fechados, 38 + 39 crônicos
    python -m scripts.microestados_replicacao --base teenagers       # olhos fechados, 45 + 39 adolescentes

Racz: antes, `python -m scripts.extrair_racz` (tira do Curry de 69 canais só os 19 canais 10-20
e o VEO, em data_processed/_racz_19ch). Adolescentes: 16 canais (sem Fp1, Fp2 e Fz); os mapas,
a rotulagem e o retroajuste com os mapas do ASEEG usam esses 16, e não há grafos (a GAT é de 19 nós).

Mesmo pipeline do ASEEG (`microestados_aseeg` + `microestados_grafos`), com três diferenças:
  * as gravações vêm brutas: os 19 canais 10-20 são recortados (T7=T3 etc.), filtrados de 1 a
    45 Hz, reamostrados para 128 Hz e postos em referência média;
  * trechos com GFP extremo (> mediana + 8 MAD, mais 0,25 s de margem) ficam fora dos grafos;
  * além dos mapas próprios da base, os rótulos também são calculados com os mapas do ASEEG
    (runs/_microestados_aseeg/mapas.npz), para ver se o resultado depende dos mapas.

Saídas: runs/_microestados_<base>/{console.log, parametros.csv, mapas.npz, resumo.md} e
data_processed/<base>_grafos_microestados.npz (mesmo formato do ASEEG, para `microestados_gat`).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.microestados_aseeg import Log, cohen_d, fdr, ols_grupo  # noqa: E402

SFREQ = 128.0
CONDICAO = {"olejarczyk": "EC", "pittsburgh": "EO", "racz": "EC", "teenagers": "EC"}
SEM_FP_FZ = ("Fp1", "Fp2", "Fz")                       # ausentes na touca de 16 canais dos adolescentes


def canais_da_base(base: str) -> tuple[str, ...]:
    from src.microestados import CANAIS_19
    return tuple(c for c in CANAIS_19 if c not in SEM_FP_FZ) if base == "teenagers" else CANAIS_19
CONFIGS = ("A", "B", "C", "D", "qualquer", "janela")


def listar(raiz: Path, base: str):
    out = []
    for pasta, grupo in (("healthy", 0), ("schizophrenia", 1)):
        d = raiz / pasta / base
        if base == "olejarczyk":
            for f in sorted(d.glob("*.edf")):
                out.append((f.stem, grupo, f))
        elif base == "racz":
            for f in sorted((raiz / "data_processed" / "_racz_19ch").glob(f"{pasta}__sch_*.npz")):
                out.append((f.stem.split("__", 1)[1].replace("_ec", ""), grupo, f))
        elif base == "teenagers":
            for f in sorted(d.glob("*.eea"), key=lambda q: q.name.lower()):
                out.append((("hc_" if grupo == 0 else "sz_") + f.stem.lower(), grupo, f))
        elif base == "pittsburgh":
            for s in sorted(d.glob("sub-*")):
                vh = [f for f in s.glob("*_eeg.vhdr") if not f.name.endswith(".mne.vhdr")]
                if vh:
                    out.append((s.name, grupo, vh[0]))
    return out


def _planilha_racz(raiz: Path) -> dict[str, dict[str, str]]:
    """Planilha do Zenodo 14808296: aba 1 (demografia) e aba 2 (dose em equivalentes de CPZ)."""
    import zipfile
    import xml.etree.ElementTree as ET
    arq = raiz / "database_novas" / "racz" / "schizophrenia_EI_dynamics_table.xlsx"
    if not arq.exists():
        return {}
    M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(arq)
    ss = ["".join(t.text or "" for t in si.iter(M + "t"))
          for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(M + "si")]
    def aba(i):
        linhas = []
        for r in ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")).iter(M + "row"):
            d = {}
            for c in r.findall(M + "c"):
                v = c.find(M + "v")
                d["".join(ch for ch in c.get("r") if ch.isalpha())] = (
                    (ss[int(v.text)] if c.get("t") == "s" else v.text) if v is not None else "")
            linhas.append(d)
        cab = linhas[0]
        return {l.get("A"): {cab[k]: v for k, v in l.items() if k in cab} for l in linhas[1:] if l.get("A")}
    demo, med = aba(1), aba(2)
    for k, v in med.items():
        demo.setdefault(k, {})["cpz"] = v.get("CPZ equivalent dose", "")
    return demo


def idades(raiz: Path, base: str) -> dict[str, tuple[float, str]]:
    if base == "racz":
        out = {}
        for k, v in _planilha_racz(raiz).items():
            try:
                out[k] = (float(v.get("age", "nan")), str(v.get("sex", "?"))[:1].upper())
            except ValueError:
                out[k] = (np.nan, "?")
        return out
    if base != "pittsburgh":
        return {}
    try:
        from src.idade import tabela_idades
        tab, _ = tabela_idades(raiz)
    except Exception:
        return {}
    import re
    out = {}
    for k, v in tab.items():
        if k.startswith("pittsburgh__"):
            out[re.sub(r"[A-Za-z]+$", "", k.split("__", 1)[1])] = (v.get("idade", np.nan), str(v.get("sexo", "?"))[:1].upper())
    return out


def chave_idade(s: str) -> str:
    """sub-2235A (pasta do ds003947) → sub-2235, como em src.idade.tabela_idades."""
    import re
    return re.sub(r"[A-Za-z]+$", "", s)


_PARA_UV = {"µv": 1.0, "μv": 1.0, "uv": 1.0, "nv": 1e-3, "mv": 1e3, "v": 1e6}


def _canais_vhdr(path: Path) -> tuple[dict, list[tuple[str, float]]]:
    """Cabeçalho BrainVision → (infos, [(nome, fator para µV)]) na ordem do arquivo. Nomes
    genéricos (EEG001…) são trocados pelos do channels.tsv do BIDS quando o número bate."""
    infos, canais, secao = {}, [], None
    for linha in path.read_text(encoding="utf-8", errors="replace").splitlines():
        l = linha.strip()
        if not l or l.startswith(";"):
            continue
        if l.startswith("["):
            secao = l.strip("[]").strip()
            continue
        if "=" not in l:
            continue
        k, v = (t.strip() for t in l.split("=", 1))
        if secao == "Channel Infos" and k.startswith("Ch") and k[2:].isdigit():
            partes = v.split(",")
            res = float(partes[2]) if len(partes) > 2 and partes[2].strip() else 1.0
            und = partes[3].strip().lower() if len(partes) > 3 and partes[3].strip() else "µv"
            canais.append((int(k[2:]), partes[0].strip(), res * _PARA_UV.get(und, 1.0)))
        else:
            infos[k] = v
    canais = [(n, f) for _, n, f in sorted(canais)]
    tsv = next(iter(sorted(path.parent.glob("*_channels.tsv"))), None)
    if tsv is not None:
        nomes = [l.split("\t")[0] for l in tsv.read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
        if len(nomes) == len(canais):
            canais = [(n, f) for n, (_, f) in zip(nomes, canais)]
    return infos, canais


def _ler_brainvision(path: Path, alvo: list[str]):
    """Gera os canais `alvo` (nomes do arquivo) do .eeg por memmap, um de cada vez, em µV."""
    infos, canais = _canais_vhdr(path)
    tipo = {"IEEE_FLOAT_32": "<f4", "INT_16": "<i2", "INT_32": "<i4"}[infos.get("BinaryFormat", "INT_16").upper()]
    n_ch = int(infos["NumberOfChannels"])
    eeg = path.parent / infos["DataFile"]
    mm = np.memmap(eeg, dtype=tipo, mode="r")
    n = mm.size // n_ch
    vet = infos.get("DataOrientation", "MULTIPLEXED").upper().startswith("VEC")
    mm = mm[:n * n_ch].reshape((n_ch, n) if vet else (n, n_ch))
    pos = {nome: i for i, (nome, _) in enumerate(canais)}
    for nome in alvo:
        i = pos[nome]
        v = mm[i] if vet else mm[:, i]
        yield np.asarray(v, dtype=np.float64) * canais[i][1]
    del mm


def _sfreq_vhdr(path: Path) -> float:
    return 1e6 / float(_canais_vhdr(path)[0]["SamplingInterval"])


def carregar(path: Path, canais: tuple[str, ...] | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Só os 19 canais 10-20 (e o VEOG, se houver), 1–45 Hz, 128 Hz, referência média, µV.

    Canal a canal e sem carregar os demais: as gravações de 15 min do Pittsburgh têm 64 canais
    a 1 kHz (~440 MB em float64) e estouravam a memória da máquina."""
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from src.data.montage import canonical
    from src.microestados import CANAIS_19
    canais = tuple(canais or CANAIS_19)
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".vhdr":
        nomes = [n for n, _ in _canais_vhdr(path)[1]]
    elif suf == ".npz":                                            # extraído por scripts.extrair_racz
        z = np.load(path)
        nomes = [str(n) for n in z["nomes"]]
    elif suf == ".eea":                                            # adolescentes: ASCII, canal por canal
        from src.data.formats import TEENAGERS
        nomes = list(TEENAGERS.channels)
    else:
        import mne
        raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
        nomes = list(raw.ch_names)
    por_nome = {}
    for n in nomes:
        por_nome.setdefault(canonical(n), n)
    faltam = [c for c in canais if c not in por_nome]
    if faltam:
        raise ValueError(f"faltam canais {faltam}")
    veog = next((n for n in nomes if n.upper() in ("VEOG", "VEO", "EOG")), None)
    escolha = [por_nome[c] for c in canais] + ([veog] if veog else [])
    if suf == ".vhdr":
        sinais, sf = _ler_brainvision(path, escolha), _sfreq_vhdr(path)
    elif suf == ".npz":
        sinais = [z["x"][nomes.index(n)].astype(np.float64) for n in escolha]    # já em µV
        sf = float(z["sfreq"])
    elif suf == ".eea":
        from src.data.formats import TEENAGERS
        v = np.loadtxt(path, dtype=np.float64)
        v = v.reshape(len(nomes), -1)                               # 16 × 7680, µV
        sinais, sf = [v[nomes.index(n)] for n in escolha], TEENAGERS.sfreq
    else:
        raw.pick(escolha)
        raw.load_data(verbose="ERROR")
        sf = float(raw.info["sfreq"])
        sinais = list(raw.get_data() * 1e6)                         # volts → µV
        del raw
    sos = butter(4, [1.0 / (sf / 2), 45.0 / (sf / 2)], btype="band", output="sos")
    fr = Fraction(SFREQ / sf).limit_denominator(1000)
    linhas = []
    for v in sinais:
        v = sosfiltfilt(sos, v - np.median(v))
        linhas.append(resample_poly(v, fr.numerator, fr.denominator))
    del sinais
    dados = np.stack(linhas)
    nc = len(canais)
    x = dados[:nc] - dados[:nc].mean(0, keepdims=True)
    return x, (dados[nc] if veog else None)


def mascara(x: np.ndarray, veog: np.ndarray | None, canais: tuple[str, ...] | None = None) -> np.ndarray:
    """Amostras a descartar: piscadas e movimentos oculares (VEOG, ou a média de Fp1/Fp2 abaixo
    de 4 Hz quando não há VEOG; > 5 MAD) e GFP extremo (> 8 MAD), com margem de 0,2–0,25 s."""
    from scipy.signal import butter, sosfiltfilt
    def robusto(v, n):
        med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826
        return np.abs(v - med) > n * max(mad, 1e-12)
    def dilatar(m, seg):
        k = int(seg * SFREQ)
        return np.convolve(m.astype(float), np.ones(2 * k + 1), mode="same") > 0 if m.any() else m
    sos = butter(2, 4.0 / (SFREQ / 2), btype="low", output="sos")
    from src.microestados import CANAIS_19
    canais = tuple(canais or CANAIS_19)
    frontais = [canais.index(c) for c in (("Fp1", "Fp2") if "Fp1" in canais else ("F7", "F8"))]
    olho = veog if veog is not None else x[frontais].mean(0)
    m_olho = dilatar(robusto(sosfiltfilt(sos, olho), 5.0), 0.2)
    g = x.std(0)
    med = np.median(g); mad = np.median(np.abs(g - med)) * 1.4826
    m_gfp = dilatar(g > med + 8 * mad, 0.25)
    return m_olho | m_gfp


def retroajustar_mascarado(xf: np.ndarray, mapas: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, float]:
    """Como `retroajustar`, sem os picos de GFP mascarados; amostras mascaradas recebem −1."""
    from src.microestados import picos_gfp
    i, g = picos_gfp(xf)
    i = i[~m[i]]
    X = xf[:, i].T
    X = X - X.mean(1, keepdims=True)
    proj = (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)) @ mapas.T
    lab_p = np.argmax(np.abs(proj), 1)
    corr = np.abs(proj[np.arange(len(i)), lab_p])
    gev = float(np.sum((g[i] * corr) ** 2) / np.sum(g[i] ** 2))
    meio = (i[1:] + i[:-1]) // 2
    lab = np.empty(xf.shape[1], np.int16)
    lab[:meio[0]] = lab_p[0]
    for j in range(1, len(i) - 1):
        lab[meio[j - 1]:meio[j]] = lab_p[j]
    lab[meio[-1]:] = lab_p[-1]
    lab[m] = -1
    return lab, gev


def parametros_validos(lab: np.ndarray, sfreq: float) -> dict[str, float]:
    """Cobertura, ocorrência e duração de A–D só no tempo válido (rótulo ≥ 0); segmentos que
    encostam num trecho mascarado ou na borda não entram na duração média."""
    from src.microestados import CLASSES
    troca = np.flatnonzero(np.diff(lab)) + 1
    ini, fim = np.r_[0, troca], np.r_[troca, len(lab)]
    cls = lab[ini]
    dur = (fim - ini) / sfreq
    vizinho_ruim = np.zeros(len(cls), bool)
    vizinho_ruim[[0, -1]] = True
    vizinho_ruim[1:] |= cls[:-1] < 0
    vizinho_ruim[:-1] |= cls[1:] < 0
    T = np.sum(lab >= 0) / sfreq
    out = {}
    for j, nome in enumerate(CLASSES):
        mk = cls == j
        out[f"cobertura_{nome}"] = 100.0 * np.sum(dur[mk]) / T
        out[f"ocorrencia_{nome}"] = np.sum(mk) / T
        ok = mk & ~vizinho_ruim
        out[f"duracao_{nome}"] = 1000.0 * dur[ok].mean() if ok.any() else np.nan
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, choices=sorted(CONDICAO))
    p.add_argument("--raiz", default=str(ROOT))
    p.add_argument("--mapas-aseeg", default=str(ROOT / "runs" / "_microestados_aseeg" / "mapas.npz"))
    p.add_argument("--sacos", type=int, default=16)
    p.add_argument("--saida", default=None)
    p.add_argument("--grafos", default=None)
    p.add_argument("--sem-grafos", action="store_true", help="só microestados (pula os grafos da GAT)")
    args = p.parse_args()
    from scipy import stats
    from src.microestados import (BANDAS_NO, CANAIS_19, CLASSES, analitico, features_saco, kmeans_modificado,
                                  ordenar_por_canonicos, picos_gfp, preprocessar, sacos)

    raiz = Path(args.raiz)
    cond = CONDICAO[args.base]
    canais = canais_da_base(args.base)
    out = ROOT / (args.saida or f"runs/_microestados_{args.base}")
    out.mkdir(parents=True, exist_ok=True)
    grafos_path = Path(args.grafos) if args.grafos else ROOT / "data_processed" / f"{args.base}_grafos_microestados.npz"
    log = Log(out / "console.log")
    t0 = time.time()
    lista = listar(raiz, args.base)
    demo = idades(raiz, args.base)
    log(f"[replicação] {time.strftime('%d/%m/%Y %H:%M')} {args.base} ({cond}): {len(lista)} gravações "
        f"({sum(g for _, g, _ in lista)} pacientes) → {out}")

    # Gravações pré-processadas (19 canais, 128 Hz, float32) ficam em disco, não na memória:
    # a máquina não comporta as 138 do Pittsburgh ao mesmo tempo.
    cache = ROOT / "data_processed" / f"{args.base}_128hz_v3"
    cache.mkdir(parents=True, exist_ok=True)

    def bruto(s: str) -> np.ndarray:
        return np.load(cache / f"{s}.npy").astype(np.float64)

    def filtrado(s: str) -> np.ndarray:
        return preprocessar(bruto(s), SFREQ)

    masc, individuais, ok = {}, [], []
    for j, (s, g, f) in enumerate(lista):
        arq, arq_m = cache / f"{s}.npy", cache / f"{s}__mascara.npy"
        try:
            if not (arq.exists() and arq_m.exists()):
                x, veog = carregar(f, canais)
                np.save(arq_m, mascara(x, veog, canais))
                np.save(arq, x.astype(np.float32))
                del x, veog
        except Exception as e:                                     # montagem incompleta etc.
            log(f"  {s}: fora ({type(e).__name__}: {e})")
            continue
        masc[s] = np.load(arq_m)
        xf = filtrado(s)
        i, _ = picos_gfp(xf)
        i = i[~masc[s][i]]
        M, _, _ = kmeans_modificado(xf[:, i].T, 4, n_init=10, rng=j)
        del xf
        individuais.append(M)
        ok.append((s, g, f))
        if (j + 1) % 20 == 0:
            log(f"  {j + 1}/{len(lista)} gravações ({time.time() - t0:.0f} s)")
    M, _, gev_g = kmeans_modificado(np.concatenate(individuais), 4, n_init=100, rng=0)
    modelos, casamento = ordenar_por_canonicos(M, canais)
    mapas_aseeg = np.load(args.mapas_aseeg)["modelos"] if Path(args.mapas_aseeg).exists() else None
    if mapas_aseeg is not None and len(canais) != len(CANAIS_19):   # recorta os mapas do ASEEG
        mapas_aseeg = mapas_aseeg[:, [CANAIS_19.index(c) for c in canais]]
        mapas_aseeg = mapas_aseeg - mapas_aseeg.mean(1, keepdims=True)
        mapas_aseeg /= np.linalg.norm(mapas_aseeg, axis=1, keepdims=True)
    np.savez(out / "mapas.npz", modelos=modelos, canais=np.array(canais))

    linhas = []
    rot = {}
    for s, g, f in ok:
        xf = filtrado(s)
        lab, gev = retroajustar_mascarado(xf, modelos, masc[s])
        rot[s] = lab
        lin = {"sujeito": s, "grupo": g, "condicao": cond, "idade": demo.get(chave_idade(s), (np.nan, "?"))[0],
               "sexo": demo.get(chave_idade(s), (np.nan, "?"))[1], "gev": gev,
               "mascarado_pct": 100.0 * masc[s].mean(), **parametros_validos(lab, SFREQ)}
        if mapas_aseeg is not None:
            lab2, gev2 = retroajustar_mascarado(xf, mapas_aseeg, masc[s])
            lin.update({"gev_mapas_aseeg": gev2, **{f"{k}__mapas_aseeg": v for k, v in parametros_validos(lab2, SFREQ).items()}})
        linhas.append(lin)
    with open(out / "parametros.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)

    resumo = []
    rlog = lambda s_="": (log(s_), resumo.append(s_))
    y = np.array([l["grupo"] for l in linhas]).astype(int)
    rlog(f"## {args.base} ({cond}): {len(y)} sujeitos ({int(y.sum())} pacientes)\n")
    rlog(f"Mapas próprios: {gev_g:.0%} da variância dos mapas individuais; correlação com as topografias "
         "canônicas " + ", ".join(f"{c} {v:.2f}" for c, v in zip(CLASSES, casamento)) + ".")
    if mapas_aseeg is not None:
        rlog("Correlação com os mapas do ASEEG: " +
             ", ".join(f"{c} {abs(float(modelos[j] @ mapas_aseeg[j])):.2f}" for j, c in enumerate(CLASSES)) + ".")
    gv = np.array([l["gev"] for l in linhas])
    rlog(f"GEV do retroajuste: controles {gv[y == 0].mean():.0%}, pacientes {gv[y == 1].mean():.0%}.")
    mp = np.array([l["mascarado_pct"] for l in linhas])
    rlog(f"Tempo mascarado (olhos/artefato): controles {mp[y == 0].mean():.1f}%, pacientes {mp[y == 1].mean():.1f}% "
         f"(p = {stats.ttest_ind(mp[y == 1], mp[y == 0]).pvalue:.3f}).")
    idade = np.array([l["idade"] for l in linhas], float)
    if np.isfinite(idade).sum() > 10:
        rlog(f"Idade: controles {np.nanmean(idade[y == 0]):.1f}, pacientes {np.nanmean(idade[y == 1]):.1f}.")
    params = [k for k in linhas[0] if k.split("_")[0] in ("cobertura", "ocorrencia", "duracao") and "__" not in k]
    for sufixo, titulo in (("", "mapas próprios"), ("__mapas_aseeg", "mapas do ASEEG")):
        if sufixo and mapas_aseeg is None:
            continue
        rlog(f"\n### Paciente × controle ({titulo})\n")
        rlog("| parâmetro | controles | pacientes | d | p | q (FDR) |")
        rlog("|---|---|---|---|---|---|")
        res = []
        for k in params:
            v = np.array([l[k + sufixo] for l in linhas], float)
            if np.isfinite(idade).sum() > 10:
                _, pv = ols_grupo(v, y, idade, np.array([l["sexo"] for l in linhas]))
            else:
                pv = stats.ttest_ind(v[y == 1], v[y == 0], nan_policy="omit").pvalue
            res.append((k, v, pv))
        q = fdr([r[2] for r in res])
        for (k, v, pv), qq in zip(res, q):
            rlog(f"| {k.replace('_', ' ')} | {np.nanmean(v[y == 0]):.2f} ± {np.nanstd(v[y == 0], ddof=1):.2f} | "
                 f"{np.nanmean(v[y == 1]):.2f} ± {np.nanstd(v[y == 1], ddof=1):.2f} | "
                 f"{cohen_d(v[y == 1], v[y == 0]):+.2f} | {pv:.4f} | {qq:.3f} |")
    rlog("\np ajustado por idade e sexo quando a base tem idade por sujeito (Pittsburgh, Racz); senão, teste t.")
    log(f"[replicação] microestados prontos ({time.time() - t0:.0f} s)")
    if len(canais) != len(CANAIS_19) or args.sem_grafos:
        (out / "resumo.md").write_text(f"# Microestados — replicação em {args.base}\n\n" + "\n".join(resumo) + "\n", encoding="utf-8")
        log(f"[replicação] sem grafos ({len(canais)} canais); fim em {(time.time() - t0) / 60:.1f} min")
        return

    # grafos por microestado
    rng = np.random.default_rng(0)
    nos = {c: [] for c in CONFIGS}; ares = {c: [] for c in CONFIGS}; disp = {c: [] for c in CONFIGS}
    no_grafo = []
    for s, g, f in ok:
        lab = rot[s]
        por_cfg = {}
        for c in CONFIGS:
            idxs, n_disp = sacos(lab, c, args.sacos, 256, rng)
            por_cfg[c] = (idxs, n_disp)
        if any(not v[0] for v in por_cfg.values()):
            log(f"  {s}: sem trechos limpos para {[c for c, v in por_cfg.items() if not v[0]]} — fora dos grafos")
            continue
        # equivalente a preparar_gravacao + features_saco, mas guardando do sinal analítico de cada
        # banda só as amostras sorteadas (a gravação inteira em 4 bandas não cabe na memória)
        uniao = np.unique(np.concatenate([np.concatenate(v[0]) for v in por_cfg.values()]))
        x = bruto(s)
        x -= x.mean(0, keepdims=True)
        prep = {b: analitico(x, SFREQ, fb)[:, uniao] for b, fb in BANDAS_NO.items()}
        prep["larga"] = x[:, uniao]
        del x
        for c, (idxs, n_disp) in por_cfg.items():
            feats = [features_saco(prep, np.searchsorted(uniao, ix)) for ix in idxs]
            nos[c].append(np.stack([a for a, _ in feats])); ares[c].append(np.stack([b for _, b in feats]))
            disp[c].append(n_disp)
        no_grafo.append((s, g, f))
    from src.microestados import NOMES_ARESTA, NOMES_NO
    dados = {"sujeito": np.array([s for s, _, _ in no_grafo]), "grupo": np.array([g for _, g, _ in no_grafo]),
             "condicao": np.array([cond] * len(no_grafo)), "nomes_no": np.array(NOMES_NO), "nomes_aresta": np.array(NOMES_ARESTA)}
    for c in CONFIGS:
        dados[f"nos_{c}"] = np.stack(nos[c]); dados[f"arestas_{c}"] = np.stack(ares[c]); dados[f"disponiveis_{c}"] = np.array(disp[c])
    grafos_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(grafos_path, **dados)
    rlog(f"\nGrafos por microestado: {len(no_grafo)} sujeitos ({sum(g for _, g, _ in no_grafo)} pacientes); sacos distintos por gravação (mediana, mínimo): " +
         ", ".join(f"{c} {int(np.median(disp[c]))}/{int(np.min(disp[c]))}" for c in CONFIGS) + f". → {grafos_path}")
    (out / "resumo.md").write_text(f"# Microestados — replicação em {args.base}\n\n" + "\n".join(resumo) + "\n", encoding="utf-8")
    log(f"\n[replicação] fim em {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
