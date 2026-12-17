"""
Identity-disjoint train/test split.

A per-sample split lets a probe memorise identity -> attribute (an identity's
other images sit in the training set), which inflates measured leakage.
Splitting by identity avoids that. Falls back to a stratified per-sample split
when identity labels are missing.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def identity_split(ds: dict, test_size: float, seed: int, stratify_attr: str = "gender"):
    n = len(ds["embeddings"])
    idx = np.arange(n)
    ids = ds.get("identity_ids")
    if ids is not None:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(gss.split(idx, groups=ids))
        return tr, te
    return train_test_split(idx, test_size=test_size, random_state=seed,
                            stratify=ds[stratify_attr])


def take(ds: dict, idx: np.ndarray, attrs) -> tuple:
    X = ds["embeddings"][idx]
    y = {a: ds[a][idx] for a in attrs}
    ids = ds["identity_ids"][idx] if ds.get("identity_ids") is not None else None
    return X, y, ids
