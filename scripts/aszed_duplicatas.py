"""Gravações do ASZED com sinal idêntico entre sujeitos distintos.

    python -m scripts.aszed_duplicatas [--signals data_processed/signals_m16_128hz_bp0.5-45_average]

Uma auditoria de terceiros (Zenodo 20455388, 2026) relata famílias de registros idênticos no
ASZED. Este script confere no nosso cache harmonizado: calcula o SHA-1 do sinal de cada
gravação (sujeito × sessão × fase) e agrupa os iguais. Uma gravação é "contaminada" quando o
mesmo hash aparece em mais de um NÚMERO de sujeito (o mesmo número em subsets diferentes é a
mesma pessoa, com gravações em comum — por isso `aszed_dedup` une os subsets).

Escreve `data_processed/aszed_gravacoes_duplicadas.json` (lista de nomes de gravação, como em
`GraphTensors.recording`) e imprime o resumo. Resultado de 12/10/2026: 1932 gravações, 44
famílias, 466 contaminadas (24 %; 29 % das amostras scz, 7 % das ctl), todas no aszed_20ch;
5 famílias misturam rótulos; 174 "sujeitos" → 153 pessoas → 126 com gravação limpa (71 ctl / 55 scz).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PADRAO = re.compile(r"(\w+?)__aszed__(subset_\d+)__(subject_\d+)__(\d+)__(Phase_\d)")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    p = argparse.ArgumentParser()
    p.add_argument("--signals", default="data_processed/signals_m16_128hz_bp0.5-45_average")
    p.add_argument("--saida", default="data_processed/aszed_gravacoes_duplicadas.json")
    a = p.parse_args()
    d = ROOT / a.signals
    rec = {}
    for f in sorted(d.glob("*__aszed__*.npz")):
        m = PADRAO.match(f.stem)
        if not m:
            continue
        x = np.load(f)["signal"]
        lab, sub, sid, ses, ph = m.groups()
        rec[f.stem] = (lab, sub, sid, hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest(), x.shape[1])
    por_hash = collections.defaultdict(list)
    for k, v in rec.items():
        por_hash[v[3]].append(k)
    ruins, mistas, familias = set(), 0, 0
    for ks in por_hash.values():
        if len({rec[k][2] for k in ks}) > 1:
            familias += 1
            ruins |= set(ks)
            mistas += len({rec[k][0] for k in ks}) > 1
    amostras = collections.Counter()
    amostras_ruins = collections.Counter()
    for k, v in rec.items():
        amostras[v[0]] += v[4]
        if k in ruins:
            amostras_ruins[v[0]] += v[4]
    pessoas = collections.defaultdict(lambda: [set(), 0])
    for k, v in rec.items():
        pessoas[v[2]][0].add(v[0])
        pessoas[v[2]][1] += k not in ruins
    limpas = collections.Counter(next(iter(l)) for l, n in pessoas.values() if n > 0)
    print(f"{len(rec)} gravações, {len(por_hash)} sinais distintos, {familias} famílias entre sujeitos "
          f"({mistas} com rótulos mistos); {len(ruins)} gravações contaminadas ({100 * len(ruins) / len(rec):.0f} %)")
    for lab in sorted(amostras):
        print(f"  {lab:13s} {100 * amostras_ruins[lab] / amostras[lab]:5.1f} % das amostras contaminadas")
    print(f"  pessoas (por número): {len(pessoas)}; com gravação limpa: {dict(limpas)}")
    out = ROOT / a.saida
    json.dump(sorted(ruins), open(out, "w", encoding="utf-8"), indent=0)
    print(f"lista → {out}")


if __name__ == "__main__":
    main()
