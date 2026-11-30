"""Per-dataset channel layouts and sampling rates.

These are the conventions documented for each public source. If you ever
swap one of the datasets, this is the only file that should change.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    sfreq: float            # sampling rate (Hz)
    channels: tuple[str, ...]
    file_format: str        # "edf" | "eea" | "csv"
    notes: str = ""


# Adolescent dataset (Borisov / Gorbachevskaya)
# .eea is plain ASCII, one float per line, CHANNEL-MAJOR:
#   first 7680 lines  = channel 1 (F7), next 7680 = channel 2 (F3), ...
# 16 channels × 60s × 128 Hz = 122880 samples.
TEENAGERS = DatasetSpec(
    name="teenagers",
    sfreq=128.0,
    channels=("F7", "F3", "F4", "F8", "T3", "C3", "Cz", "C4",
              "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"),
    file_format="eea",
    notes="Borisov/Gorbachevskaya schizophrenia in adolescents dataset.",
)

# Kaggle ERP dataset (Roach & Mathalon, AOD button-press task).
# Channels read from columnLabels.csv at runtime; sampling rate documented = 1024 Hz.
ARCHIVE_META_COLS = ("subject", "trial", "condition", "sample")
ARCHIVE = DatasetSpec(
    name="archive",
    sfreq=1024.0,
    channels=(),  # read dynamically from columnLabels.csv (70+ channels)
    file_format="csv",
    notes="Roach & Mathalon AOD ERP — one giant CSV per subject (~500MB).",
)

# ASZED — EDF files (Phase 1..4). Channel names + sfreq read from each EDF header.
ASZED = DatasetSpec(
    name="aszed",
    sfreq=0.0,  # read from EDF header
    channels=(),  # read from EDF header
    file_format="edf",
    notes="Per subject: subset_X/subject_Y/{session}/Phase {1..4}.edf",
)

# Olejarczyk & Jernajczyk 2017 (RepOD) — 14 paranoid schizophrenia + 14 healthy.
# Flat EDFs: h01..h14 (healthy), s01..s14 (schizophrenia). 250 Hz, 19 channels
# (standard 10-20, reference between Fz and Cz). ~15 min eyes-closed resting.
OLEJARCZYK = DatasetSpec(
    name="olejarczyk",
    sfreq=250.0,
    channels=("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
              "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"),
    file_format="edf",
    notes="Filename convention: hNN = healthy, sNN = schizophrenia.",
)

SPECS = {s.name: s for s in (TEENAGERS, ARCHIVE, ASZED, OLEJARCZYK)}
