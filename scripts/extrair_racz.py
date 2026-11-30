"""Base de Racz (Zenodo 14808296, Curry, 69 canais a 1 kHz, olhos fechados): extrai só os 19 canais
10-20 e o VEO, na taxa original, para data_processed/_racz_19ch/<grupo>__sch_XXX_ec.npz.

    python -m scripts.extrair_racz

Só numpy: o .dat é float32 multiplexado (DataSampOrder = SAMP), em µV; os rótulos vêm do .rs3
(64 de EEG em LABELS, depois HEO, VEO, EKG, EMG e Trigger em LABELS_OTHERS). Lê por memmap, um
canal de cada vez. Depois: `python -m scripts.microestados_replicacao --base racz`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALVO = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ", "C4", "T8",
        "P7", "P3", "PZ", "P4", "P8", "O1", "O2", "VEO"]


def rotulos(rs3: Path, secao: str) -> list[str]:
    t = rs3.read_text(encoding="utf-8-sig", errors="replace")
    a = t.index(f"{secao} START_LIST")
    a = t.index("\n", a) + 1
    return t[a:t.index(f"{secao} END_LIST")].split()


def campo(dap: str, nome: str) -> str:
    return dap.split(nome)[1].split("=")[1].split()[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raiz", default=str(ROOT))
    args = p.parse_args()
    raiz = Path(args.raiz)
    saida = raiz / "data_processed" / "_racz_19ch"
    saida.mkdir(parents=True, exist_ok=True)
    arquivos = sorted(raiz.glob("*/racz/sch_*/sch_*_ec.dat"))
    for f in arquivos:
        grupo, base = f.parts[-4], f.with_suffix("")
        out = saida / f"{grupo}__{base.name}.npz"
        if out.exists():
            continue
        nomes = rotulos(base.with_suffix(".rs3"), "LABELS") + rotulos(base.with_suffix(".rs3"), "LABELS_OTHERS")
        dap = base.with_suffix(".dap").read_text(encoding="utf-8-sig", errors="replace")
        nch, sf = int(campo(dap, "NumChannels")), float(campo(dap, "SampleFreqHz"))
        if len(nomes) != nch:
            raise ValueError(f"{f.name}: {len(nomes)} rótulos para {nch} canais")
        mm = np.memmap(f, dtype="<f4", mode="r")
        n = mm.size // nch
        mm = mm[:n * nch].reshape(n, nch)
        x = np.stack([np.asarray(mm[:, nomes.index(c)]) for c in ALVO]).astype(np.float32)
        del mm
        np.savez(out, x=x, sfreq=sf, nomes=np.array(ALVO))
        print(f"{grupo}/{base.name}: {x.shape[1] / sf:.0f} s", flush=True)
    print(f"{len(arquivos)} gravações → {saida}")


if __name__ == "__main__":
    main()
