"""Idade e sexo por sujeito, lidos de onde cada base os publica (Caminho B: idade cerebral).

    base        arquivo                                                   quem tem idade
    aszed       {healthy,schizophrenia}/aszed/subset_*/subject_*/userfile.gnr   controles e pacientes
    archive     healthy/archive/demographic.csv                            controles e pacientes
    pittsburgh  database_novas/pittsburgh/ds00394{4,7}/participants.tsv    controles e pacientes
    racz        database_novas/racz/schizophrenia_EI_dynamics_table.xlsx   controles e pacientes
    aseeg       database_novas/aseeg/participants_info.xlsx                só pacientes (sz1…sz51)

Teenagers e Olejarczyk só publicam a idade do grupo (10–14 anos; médias), não por sujeito.
As chaves são os ids de sujeito do cache de grafos (`base__sujeito`). No ASZED o mesmo número
de sujeito em subsets diferentes é a mesma pessoa (ver `graphs_v2.aszed_dedup`): a chave sai
nas duas formas, `aszed__subset_2__subject_101` e `aszed__subject_101`.
"""
from __future__ import annotations

import csv
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


def _num(v) -> float | None:
    try:
        x = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def _sexo(v) -> str | None:
    s = str(v or "").strip().upper()
    return {"M": "M", "MALE": "M", "F": "F", "FEMALE": "F"}.get(s)


def ler_xlsx(path: Path) -> list[list[str]]:
    """Primeira planilha de um .xlsx → linhas de texto. Leitor mínimo (zip + XML), para não
    depender do openpyxl, que não está no requirements."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        folhas = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
        raiz = ElementTree.fromstring(z.read(folhas[0]))
    linhas = []
    for row in raiz.iter(f"{{{ns['m']}}}row"):
        cells: dict[int, str] = {}
        for c in row.findall("m:c", ns):
            col = 0
            for ch in re.match(r"[A-Z]+", c.get("r")).group():
                col = col * 26 + ord(ch) - 64
            v = c.find("m:v", ns)
            if c.get("t") == "s" and v is not None:
                txt = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                txt = "".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t"))
            else:
                txt = v.text if v is not None else ""
            cells[col - 1] = txt or ""
        linhas.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    return linhas


def tabela_idades(root: Path) -> tuple[dict[str, dict], list[str]]:
    """→ ({sujeito: {"idade", "sexo", "base"}}, avisos)."""
    root = Path(root)
    out: dict[str, dict] = {}
    avisos: list[str] = []

    def por(chave: str, idade, sexo, base: str):
        idade = _num(idade)
        if idade is None:
            return
        novo = {"idade": idade, "sexo": _sexo(sexo), "base": base}
        antigo = out.get(chave)
        if antigo is not None and abs(antigo["idade"] - idade) > 0.5:
            avisos.append(f"{chave}: idades diferentes entre fontes ({antigo['idade']:g} e {idade:g}); fica a primeira")
            return
        out.setdefault(chave, novo)

    # ASZED: um userfile.gnr por sujeito ("age=22", "sex=F", "category=Control")
    for f in sorted(root.glob("*/aszed/subset_*/subject_*/userfile.gnr")):
        txt = f.read_text(errors="ignore")
        idade, sexo = re.search(r"age=(\S+)", txt), re.search(r"sex=(\S+)", txt)
        subset, sujeito = f.parts[-3], f.parts[-2]
        for chave in (f"aszed__{subset}__{sujeito}", f"aszed__{sujeito}"):
            por(chave, idade.group(1) if idade else None, sexo.group(1) if sexo else None, "aszed")

    # archive (Ford/Roach): demographic.csv — subject, group, gender, age, education
    f = root / "healthy" / "archive" / "demographic.csv"
    if f.exists():
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, skipinitialspace=True):
                row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
                por(f"archive__{int(float(row['subject']))}", row.get("age"), row.get("gender"), "archive")

    # Pittsburgh (OpenNeuro ds003944 e ds003947): participants.tsv
    for ds in ("ds003944", "ds003947"):
        f = root / "database_novas" / "pittsburgh" / ds / "participants.tsv"
        if f.exists():
            with open(f, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    # o manifesto usa o id sem a letra final ("sub-2235A" → "sub-2235")
                    pid = re.sub(r"[A-Za-z]+$", "", row["participant_id"])
                    por(f"pittsburgh__{pid}", row.get("age"), row.get("gender"), "pittsburgh")

    # Racz: tabela com code (sch_001…), age, sex — pacientes (0xx) e controles (1xx, 333)
    f = root / "database_novas" / "racz" / "schizophrenia_EI_dynamics_table.xlsx"
    if f.exists():
        linhas = ler_xlsx(f)
        cab = [c.strip().lower() for c in linhas[0]]
        i_c, i_a, i_s = cab.index("code"), cab.index("age"), cab.index("sex")
        for r in linhas[1:]:
            if len(r) > max(i_c, i_a) and r[i_c].strip():
                por(f"racz__{r[i_c].strip()}", r[i_a], r[i_s] if len(r) > i_s else None, "racz")

    # ASEEG: só os pacientes (a planilha traz a nota "SZ participants"; ids 1…51 ↔ sz1…sz51)
    f = root / "database_novas" / "aseeg" / "participants_info.xlsx"
    if f.exists():
        linhas = ler_xlsx(f)
        cab = [c.strip().lower() for c in linhas[0]]
        i_c, i_a, i_s = cab.index("subject id"), cab.index("age"), cab.index("gender")
        for r in linhas[1:]:
            if len(r) > max(i_c, i_a) and _num(r[i_c]) is not None:
                por(f"aseeg__sz{int(float(r[i_c]))}", r[i_a], r[i_s], "aseeg")
    return out, avisos


# ----------------------------- marcadores espectrais de idade --------------- #
# As features do pipeline usam bandas fixas (teta 4–8, alfa 8–13…). Os dois marcadores de
# idade mais replicados no EEG escapam delas: a FREQUÊNCIA do pico de alfa, que cai com a
# idade (um pico em 9 Hz e outro em 10,5 Hz dão quase a mesma potência relativa em 8–13), e
# a INCLINAÇÃO 1/f do espectro (componente aperiódico), que fica mais rasa com a idade.

FIT_HZ = (2.0, 35.0)       # faixa do ajuste 1/f (longe das bordas do passa-banda 0,5–45)
ALFA_HZ = (6.0, 14.0)      # fora do ajuste; onde se procura o pico
POSTERIORES = ("P3", "Pz", "P4", "T5", "T6", "O1", "O2")


def psd_por_sujeito(data, sig_dir: Path, sujeitos: np.ndarray, cache: Path | None = None,
                    win_s: float = 2.0, margin_s: float = 0.5, log=print):
    """Espectro de potência (Welch) por sujeito e canal, dos sinais harmonizados.

    Janelas de `win_s` com 50% de sobreposição dentro de cada trecho contínuo (mesma margem
    das janelas dos grafos), Hann, FFT com o dobro de pontos (grade de 0,25 Hz). O espectro
    do sujeito é a média de todas as janelas de todas as suas gravações que estão em `data`
    (ou seja, já sem as gravações duplicadas do ASZED). → (psd (S, C, F), freqs (F,))."""
    sujeitos = np.asarray(sujeitos)
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        pos = {s: i for i, s in enumerate(z["sujeitos"].tolist())}
        if all(s in pos for s in sujeitos.tolist()):
            return z["psd"][[pos[s] for s in sujeitos.tolist()]], z["freqs"]
    recs, primeiro = np.unique(data.recording, return_index=True)
    dono = data.subject[primeiro]
    idx = {s: i for i, s in enumerate(sujeitos.tolist())}
    soma, cont, freqs = None, np.zeros(len(sujeitos)), None
    for k, (rec, s) in enumerate(zip(recs.tolist(), dono.tolist()), 1):
        if s not in idx:
            continue
        z = np.load(Path(sig_dir) / f"{rec}.npz")
        sig, fs = z["signal"], float(z["sfreq"])
        win, margin = int(round(win_s * fs)), int(round(margin_s * fs))
        starts = [a for a0, b0 in z["segments"].tolist()
                  for a in range(a0 + margin, b0 - margin - win + 1, win // 2)]
        if not starts:
            continue
        take = np.asarray(starts)[:, None] + np.arange(win)[None, :]
        x = sig[:, take].astype(np.float64)                          # (C, n, win)
        x -= x.mean(-1, keepdims=True)
        hann = np.hanning(win)
        spec = np.abs(np.fft.rfft(x * hann, n=2 * win, axis=-1)) ** 2 / (fs * (hann ** 2).sum())
        if soma is None:
            freqs = np.fft.rfftfreq(2 * win, 1 / fs)
            soma = np.zeros((len(sujeitos), sig.shape[0], len(freqs)))
        soma[idx[s]] += spec.sum(1)
        cont[idx[s]] += spec.shape[1]
        if k % 500 == 0:
            log(f"  espectros: {k}/{len(recs)} gravações")
    if soma is None:
        raise FileNotFoundError(f"nenhuma gravação dos sujeitos pedidos em {sig_dir}")
    sem = sujeitos[cont == 0]
    if len(sem):
        log(f"  aviso: {len(sem)} sujeitos sem janela de {win_s:g} s (ex.: {sem[:3].tolist()})")
    psd = soma / np.maximum(cont, 1)[:, None, None]
    if cache is not None:
        np.savez(cache, sujeitos=sujeitos.astype(str), psd=psd.astype(np.float32), freqs=freqs)
    return psd, freqs


def _aperiodico_e_alfa(psd: np.ndarray, freqs: np.ndarray):
    """psd (..., F) → (expoente, offset, frequência do alfa, altura do alfa), cada um (...)."""
    lp = np.log10(np.maximum(psd, 1e-30))
    fit = (freqs >= FIT_HZ[0]) & (freqs <= FIT_HZ[1]) & ~((freqs >= ALFA_HZ[0]) & (freqs <= ALFA_HZ[1]))
    alfa = (freqs >= ALFA_HZ[0]) & (freqs <= ALFA_HZ[1])
    lf = np.log10(freqs[fit])
    x = lf - lf.mean()
    slope = (lp[..., fit] * x).sum(-1) / (x ** 2).sum()
    inter = lp[..., fit].mean(-1) - slope * lf.mean()
    # espectro "achatado" na faixa de alfa: o que sobra acima da reta 1/f
    resid = lp[..., alfa] - (inter[..., None] + slope[..., None] * np.log10(freqs[alfa]))
    pos = np.clip(resid, 0, None)
    peso = pos.sum(-1)
    fa = freqs[alfa]
    cog = (pos * fa).sum(-1) / np.where(peso > 0, peso, 1.0)        # centro de gravidade do pico
    cog_bruto = (psd[..., alfa] * fa).sum(-1) / np.maximum(psd[..., alfa].sum(-1), 1e-30)
    return -slope, inter, np.where(peso > 1e-6, cog, cog_bruto), resid.max(-1)


def marcadores_espectrais(psd: np.ndarray, freqs: np.ndarray, canais) -> tuple[np.ndarray, list[str]]:
    """psd (S, C, F) → (features (S, 4·C + 2), nomes): por canal, expoente e offset do 1/f e
    frequência e altura do pico de alfa; mais o pico de alfa do espectro médio posterior."""
    canais = list(canais)
    exp, off, fa, alt = _aperiodico_e_alfa(psd, freqs)
    post = [canais.index(c) for c in POSTERIORES if c in canais]
    _, _, fa_p, alt_p = _aperiodico_e_alfa(psd[:, post].mean(1), freqs)
    feats = np.concatenate([exp, off, fa, alt, fa_p[:, None], alt_p[:, None]], axis=1)
    nomes = [f"{n}@{c}" for n in ("expoente", "offset", "alfa_freq", "alfa_altura") for c in canais]
    return feats, nomes + ["alfa_freq@posterior", "alfa_altura@posterior"]
