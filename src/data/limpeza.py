"""Rejeição de janelas e de gravações (plano de limpeza, passos 5 e 6).

As medidas por janela vêm de `scripts/limpeza_diagnostico.py`, calculadas sobre os mesmos
sinais harmonizados que viraram grafos e na mesma ordem (gravações em ordem, janelas na
ordem de `window_starts`). Aqui elas viram uma máscara sobre `GraphTensors`.

Regras (a camada 2 é relativa à gravação, e não ±150 µV fixos, porque a escala varia
40× entre sítios: um limiar absoluto rejeitaria quase todo o teenagers):

    grosseira   canal plano (pico a pico < 1 µV) ou pico a pico > 5× a mediana da gravação
    completa    grosseira, ou z robusto > 5 de variância/gradiente dentro da gravação,
                ou z robusto > 3 do índice de EMG (30–45 Hz nos canais temporais e F7/F8)

Nenhum sujeito sai do corpus: se a regra deixaria um sujeito com menos de `MIN_JANELAS`
janelas, ele fica com todas (e isso é registrado). Assim os folds, que dependem só da
lista de sujeitos, continuam iguais aos da referência, e a comparação é pareada.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .graphs_v2 import GraphTensors, subset_mask

MIN_JANELAS = 5
REGRAS = ("grosseira", "completa")


def _flags_por_gravacao(med: dict, regra: str) -> dict[str, np.ndarray]:
    keys = med["recording"].tolist()
    w_rec = med["w_rec"]
    out = {}
    starts = np.flatnonzero(np.r_[True, w_rec[1:] != w_rec[:-1]])
    ends = np.r_[starts[1:], len(w_rec)]
    for a, b in zip(starts, ends):
        maxptp = med["w_maxptp"][a:b]
        f = (med["w_minptp"][a:b] < 1.0) | (maxptp > 5 * np.median(maxptp))
        if regra == "completa":
            f |= (med["w_zvar"][a:b] > 5) | (med["w_zgrad"][a:b] > 5) | (med["w_zemg"][a:b] > 3)
        out[keys[int(w_rec[a])]] = f
    return out


def rejeitar_janelas(data: GraphTensors, regra: str, root: Path) -> GraphTensors:
    if regra not in REGRAS:
        raise ValueError(f"regra desconhecida: {regra}")
    med = dict(np.load(Path(root) / "limpeza" / "medidas_janelas.npz"))
    flags = _flags_por_gravacao(med, regra)
    rej = np.zeros(len(data), bool)
    rec = data.recording
    starts = np.flatnonzero(np.r_[True, rec[1:] != rec[:-1]])
    ends = np.r_[starts[1:], len(rec)]
    for a, b in zip(starts, ends):
        f = flags.get(rec[a])
        if f is None or len(f) != b - a:
            raise ValueError(f"medidas de {rec[a]} não batem com o cache "
                             f"({None if f is None else len(f)} × {b - a} janelas): "
                             "rode scripts.limpeza_diagnostico com a mesma harmonização")
        rej[a:b] = f
    # piso por sujeito: ninguém sai do corpus
    poupados = []
    for s in np.unique(data.subject):
        m = data.subject == s
        if (m & ~rej).sum() < MIN_JANELAS:
            rej[m] = False
            poupados.append(s)
    site = data.site if data.site is not None else data.dataset
    tot = Counter(zip(site.tolist(), data.y.tolist()))
    fora = Counter(zip(site[rej].tolist(), data.y[rej].tolist()))
    resumo = {f"{s}|{'scz' if y else 'ctl'}": round(fora[(s, y)] / n, 4) for (s, y), n in sorted(tot.items())}
    print(f"[rejeitar] regra {regra}: {int(rej.sum())} de {len(data)} janelas ({rej.mean():.1%}); "
          f"por sítio|rótulo: {json.dumps(resumo, ensure_ascii=False)}; "
          f"{len(poupados)} sujeitos poupados (ficariam com < {MIN_JANELAS} janelas)", flush=True)
    return subset_mask(data, ~rej)


def excluir_gravacoes(data: GraphTensors, lista: Path) -> GraphTensors:
    """Tira as gravações listadas (ex.: ≥ 2 canais ruins), sem tirar sujeito do corpus."""
    ruins = set(json.loads(Path(lista).read_text(encoding="utf-8")))
    sai = np.isin(data.recording, list(ruins))
    poupados = []
    for s in np.unique(data.subject[sai]):
        m = data.subject == s
        if not (m & ~sai).any():
            sai[m] = False
            poupados.append(s)
    print(f"[excluir-gravacoes] {len(set(data.recording[sai].tolist()))} gravações, {int(sai.sum())} janelas; "
          f"{len(poupados)} sujeitos mantidos por não terem outra gravação", flush=True)
    return subset_mask(data, ~sai)
