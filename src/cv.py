"""Subject-level stratified k-fold (anteprojeto §3.2.4).

Critical: the same subject's epochs must not appear in both train and val,
otherwise the model just memorizes per-subject features and reported accuracy
is meaningless. We stratify by (dataset, class) while grouping by subject so
that each fold mirrors the dataset-mix of the full corpus — otherwise one
fold can be dominated by a single acquisition rig and metrics swing wildly.
"""
from __future__ import annotations

from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedKFold


def subject_stratified_kfold(subject_ids: list[str], labels: list[int],
                             datasets: list[str] | None = None,
                             n_splits: int = 5, seed: int = 0):
    """Yield (train_subject_set, val_subject_set) per fold.

    Per-epoch arrays are collapsed to one entry per subject. If `datasets`
    is supplied we stratify on the composite key (dataset, label); otherwise
    fall back to label-only stratification.
    """
    subj_to_label: dict[str, int] = {}
    subj_to_dataset: dict[str, str] = {}
    iter_ds = datasets if datasets is not None else [""] * len(subject_ids)
    for sid, y, ds in zip(subject_ids, labels, iter_ds):
        prev = subj_to_label.setdefault(sid, y)
        if prev != y:
            raise ValueError(f"Subject {sid} has inconsistent labels — bug in manifest.")
        prev_ds = subj_to_dataset.setdefault(sid, ds)
        if prev_ds != ds:
            raise ValueError(f"Subject {sid} appears under multiple datasets ({prev_ds!r} vs {ds!r}).")

    subjects = np.array(list(subj_to_label.keys()))
    ys = np.array([subj_to_label[s] for s in subjects])

    if datasets is not None:
        strata = np.array([f"{subj_to_dataset[s]}|{subj_to_label[s]}" for s in subjects])
        counts = Counter(strata.tolist())
        too_small = {k: v for k, v in counts.items() if v < n_splits}
        if too_small:
            print(f"[cv] warning: strata with <{n_splits} subjects: {too_small} "
                  f"— folds may be imbalanced for these cells")
        print(f"[cv] stratifying on (dataset, label); strata sizes: {dict(counts)}")
    else:
        strata = ys

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, va_idx in skf.split(subjects, strata):
        yield set(subjects[tr_idx].tolist()), set(subjects[va_idx].tolist())


def split_dataset_by_subjects(dataset, train_subjects: set[str], val_subjects: set[str]):
    """Return (train_idx, val_idx) — index lists into the PyG dataset."""
    tr, va = [], []
    for i, d in enumerate(dataset):
        s = d.subject_global_id
        if s in train_subjects:
            tr.append(i)
        elif s in val_subjects:
            va.append(i)
    return tr, va
