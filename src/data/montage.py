"""Montagem comum entre as quatro bases (pipeline v2).

Cada base chega com uma touca diferente: teenagers 16 canais, olejarczyk 19,
ASZED 20 (com A2) ou 24 (com Pg1/Pg2, EOG e EMG), archive 64 + EOG/nariz. Deixar
cada grafo com o seu número de nós tem dois custos:

* o nó não tem identidade — "o 3º nó" é F3 numa base e C3 em outra, então o modelo
  não pode aprender nada topográfico;
* o tamanho do grafo vira atalho. No ASZED a touca de 24 canais tem 52 pacientes
  e 24 controles, a de 20 canais tem 31 e 67: só o número de nós separa as classes
  com AUC ≈ 0,68, sem olhar para o cérebro.

Por isso o pipeline v2 recorta todas as gravações para os 16 canais que existem
nas quatro bases, sempre na mesma ordem. Os nomes da 10-10 (archive) que mudaram
em relação à 10-20 entram por apelido: T7=T3, T8=T4, P7=T5, P8=T6.
"""
from __future__ import annotations

import re

import numpy as np

COMMON_16: tuple[str, ...] = (
    "F7", "F3", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "O2",
)

ALIASES_1010 = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def canonical(name: str) -> str:
    """'EEG Fp1-LE' → 'Fp1'; 'T3[13]' → 'T3'; 'T7' → 'T3'; caixa da 10-20."""
    n = name.strip()
    n = re.sub(r"^EEG\s+", "", n, flags=re.IGNORECASE)
    n = re.sub(r"\[\d+\]$", "", n)
    n = re.sub(r"-(LE|REF|A1|A2|M1|M2|AVG)$", "", n, flags=re.IGNORECASE)
    n = n.strip()
    # 10-20 usa minúscula só no "z" e no "p" de Fp: FZ → Fz, FP1 → Fp1.
    n = n.upper().replace("Z", "z")
    if n.startswith("FP"):
        n = "Fp" + n[2:]
    return ALIASES_1010.get(n, n)


def select_channels(signal: np.ndarray, channels: list[str] | tuple[str, ...],
                    target: tuple[str, ...] = COMMON_16) -> np.ndarray:
    """Devolve `signal` só com os canais de `target`, na ordem de `target`.

    Levanta erro se faltar algum canal: uma gravação sem a montagem completa
    não entra (preencher com zero criaria um nó que só existe em uma base).
    """
    index = {}
    for i, ch in enumerate(channels):
        index.setdefault(canonical(ch), i)
    missing = [ch for ch in target if ch not in index]
    if missing:
        raise ValueError(f"montagem incompleta, faltam {missing} (tem {sorted(index)})")
    return signal[[index[ch] for ch in target]]
