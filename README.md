# Microstate-resolved EEG connectivity in schizophrenia

Analysis code for the article

> Maciel Vianna, J. V., and Komati, K. S. *Sensory and cognitive brain states in schizophrenia: microstate-resolved EEG connectivity analyzed with interpretable graph attention networks.* Submitted to *Frontiers in Neuroscience* (2026).

The code estimates EEG microstates, builds functional-connectivity graphs restricted to each microstate class, classifies patients and controls with graph attention networks (GATv2) and a logistic baseline, and compares network saliency with microstate topographies, including untrained networks as a sanity check.

No data are included. All six datasets are public (links below). Comments and console output are in Portuguese; function and file names follow the analysis steps described in the article.

## Contents

```
src/
  microestados.py          microstate clustering (modified k-means), backfitting, parameters
  data/                    loaders, preprocessing, connectivity measures, evoked potentials
  models/                  GATv2 / graph transformer network and baselines
  botao_tom.py, idade.py   helpers for the button-tone task and participant tables
scripts/                   one script per analysis step (see the table below)
requirements.txt
```

Each script starts with a docstring describing its inputs, outputs and the analysis plan. Every analysis writes its results to `runs/<name>/`, including a `resumo.md` summary from which the tables of the article were taken.

## Data

| Dataset | Condition | Source |
|---|---|---|
| ASEEG | eyes closed and eyes open | Zenodo, https://doi.org/10.5281/zenodo.18029536 |
| Warsaw | eyes closed | RepOD, https://doi.org/10.18150/repod.0107441 |
| Budapest | eyes closed | Zenodo, https://doi.org/10.5281/zenodo.14808296 |
| Moscow (adolescents) | eyes closed | http://brain.bio.msu.ru/eeg_schizophrenia.htm |
| Pittsburgh (first episode) | eyes open | OpenNeuro ds003944 and ds003947 |
| Button-tone task | three task conditions | Kaggle, https://www.kaggle.com/datasets/broach/button-tone-sz |

The scripts expect the raw files under the project root:

```
healthy/<dataset>/...           controls
schizophrenia/<dataset>/...     patients
database_novas/<dataset>/...    participant tables and phenotype files
```

with `<dataset>` = `aseeg`, `olejarczyk` (Warsaw), `racz` (Budapest), `teenagers` (Moscow), `pittsburgh`, and `archive` (button-tone task). The exact file patterns are given in each script's docstring (for example `scripts/microestados_aseeg.py` and the function `listar` in `scripts/microestados_replicacao.py`). Intermediate files go to `data_processed/` and results to `runs/`.

## Installation

Tested with Python 3.11 on Windows with an NVIDIA GPU (CUDA 12.1). Install PyTorch for your platform first (https://pytorch.org), then:

```
pip install -r requirements.txt
```

Run every script from the project root as a module, for example `python -m scripts.microestados_aseeg`.

## Reproducing the article

Cross-validation uses `RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)` at the participant level, so every model and input of a dataset is evaluated on the same 25 folds.

| Article | Steps |
|---|---|
| ASEEG microstates and their change on eye opening (Figure 1A–B; Tables S1, S2) | `microestados_aseeg`, `microestados_robustez` |
| Graphs by microstate class (ASEEG) | `microestados_grafos`, `microestados_reatividade --etapa preparar` |
| Classification and saliency in ASEEG with templates estimated in the training folds (Figure 1C–E, Figure 2A–B; Tables S4–S6, S8) | `microestados_vazamento --etapa individuais`, then `microestados_aninhado --etapa folds`, `--etapa interno` and `--etapa resumir` |
| First analysis with templates of all participants, and its comparison (Table S6) | `microestados_gat`, `microestados_reatividade --etapa resumir`, `microestados_vazamento --etapa folds` and `--etapa resumir` |
| Other resting-state cohorts (Figure 1D, Figure 2C; Tables S5, S8; Figure S1) | `extrair_racz` (Budapest), `microestados_replicacao --base olejarczyk / pittsburgh / racz / teenagers`, then `microestados_gat` on the Warsaw and Pittsburgh graphs (commands in the docstring) |
| Cross-cohort meta-analysis and symptoms (Table S3; Figure S2) | `microestados_meta`, `microestados_sintomas` |
| Button-tone task (Figure 3; Tables S5, S8, S9) | `erp_archive`, `erp_microestados --etapa segmentar`, `--etapa grafos`, `microestados_gat` on the task graphs, `erp_microestados --etapa resumir` |
| Exploratory analyses of the classifier (Tables S7, S8) | `microestados_gat_ajuste` (tuning), `microestados_gat --conv transformer` (graph transformer layers) |
| Tables and figures | `suplementar_artigo` (collects the result summaries into tables), `figuras_karin` (Figures 1–3), `figuras_artigo` (Figure S1, and Figure S2 written as `FigureS4`) |

`botao_tom` and `botao_tom_mecanismo` contain the earlier exploratory analysis of the button-tone task with fixed windows, from which the motor-preparation prediction was derived.

The nested-template analysis (`microestados_aninhado`) is the most expensive step: 25 folds on the GPU and 100 inner partitions on the CPU. On our Windows machine, more than two GPU processes, or one GPU and two CPU processes, at a time exhausted memory.

## Pre-specification

Hypotheses, outcomes and tests were written down with a timestamp before each analysis was run. Several scripts reproduce that plan in their docstring (for example `microestados_meta` and `microestados_sintomas`). Analyses added after seeing the results are labeled as exploratory in the article.

## Contact

João Vitor Maciel Vianna (jvmacielv@gmail.com) and Karin Satie Komati, Graduate Program in Applied Computing, Instituto Federal do Espírito Santo (IFES), Serra, Brazil.
