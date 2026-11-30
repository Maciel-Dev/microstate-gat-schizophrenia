"""Caminho A, passo 2: grafos de conectividade por microestado no ASEEG.

    python -m scripts.microestados_grafos

Para cada gravação (sujeito × condição) e configuração, monta N sacos de 256 amostras (2 s):
A, B, C, D (só amostras daquele microestado), 'qualquer' (segmentos de qualquer microestado,
juntados do mesmo jeito) e 'janela' (janelas contíguas de 2 s). Cada saco vira um grafo de
19 nós: nós com log da potência relativa (delta, teta, alfa, beta) e log da potência total;
arestas com PLV e wPLI (teta, alfa, beta) e correlação de Pearson em banda larga. O sinal
analítico é calculado na gravação contínua antes de selecionar as amostras.

Entradas: os .mat do ASEEG e os rótulos de `python -m scripts.microestados_aseeg`.
Saída: data_processed/aseeg_grafos_microestados.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.microestados_aseeg import SFREQ, carregar_mat, gravacoes  # noqa: E402

CONFIGS = ("A", "B", "C", "D", "qualquer", "janela")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raiz", default=str(ROOT))
    p.add_argument("--rotulos", default=str(ROOT / "data_processed" / "aseeg_microestados"))
    p.add_argument("--sacos", type=int, default=16)
    p.add_argument("--amostras", type=int, default=256)
    p.add_argument("--saida", default=str(ROOT / "data_processed" / "aseeg_grafos_microestados.npz"))
    args = p.parse_args()
    from src.microestados import NOMES_ARESTA, NOMES_NO, features_saco, preparar_gravacao, sacos

    t0 = time.time()
    lista = gravacoes(Path(args.raiz))
    rng = np.random.default_rng(0)
    nos = {c: [] for c in CONFIGS}; ares = {c: [] for c in CONFIGS}; disp = {c: [] for c in CONFIGS}
    meta = []
    for k, (s, g, cond, f) in enumerate(lista):
        lab = np.load(Path(args.rotulos) / f"{s}__{cond}.npz")["rotulos"]
        prep = preparar_gravacao(carregar_mat(f), SFREQ)
        for c in CONFIGS:
            idxs, n_disp = sacos(lab, c, args.sacos, args.amostras, rng)
            feats = [features_saco(prep, ix) for ix in idxs]
            nos[c].append(np.stack([a for a, _ in feats])); ares[c].append(np.stack([b for _, b in feats]))
            disp[c].append(n_disp)
        meta.append((s, g, cond))
        if (k + 1) % 40 == 0:
            print(f"  {k + 1}/{len(lista)} gravações ({time.time() - t0:.0f} s)", flush=True)
    out = {"sujeito": np.array([m[0] for m in meta]), "grupo": np.array([m[1] for m in meta]),
           "condicao": np.array([m[2] for m in meta]), "nomes_no": np.array(NOMES_NO),
           "nomes_aresta": np.array(NOMES_ARESTA)}
    for c in CONFIGS:
        out[f"nos_{c}"] = np.stack(nos[c]); out[f"arestas_{c}"] = np.stack(ares[c])
        out[f"disponiveis_{c}"] = np.array(disp[c])
    np.savez_compressed(args.saida, **out)
    print(f"[grafos] {len(lista)} gravações × {len(CONFIGS)} configurações × {args.sacos} sacos → {args.saida} "
          f"({time.time() - t0:.0f} s)")
    for c in CONFIGS:
        d = np.array(disp[c])
        print(f"  {c:9s} sacos distintos por gravação: mediana {np.median(d):.0f}, mínimo {d.min()}")


if __name__ == "__main__":
    main()
