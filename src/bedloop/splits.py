"""Splitting by patient, with the row-level split kept only to measure what it would cost."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


def patient_split(
    groups: pd.Series, test_size: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Train and test row positions with every patient wholly on one side."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train, test = next(gss.split(np.zeros(len(groups)), groups=groups))
    return train, test


def row_split(n: int, test_size: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Plain random split over encounters. Patients with several stays land on both sides."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    cut = int(round(n * (1 - test_size)))
    return np.sort(order[:cut]), np.sort(order[cut:])


def ordered_split(order_key: pd.Series, test_size: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Earlier ids train, later ids test. Encounter ids are the only time proxy the file has."""
    ranks = order_key.rank(method="first").to_numpy()
    cut = ranks.max() * (1 - test_size)
    return np.where(ranks <= cut)[0], np.where(ranks > cut)[0]


def grouped_folds(groups: pd.Series, n_splits: int = 5):
    gkf = GroupKFold(n_splits=n_splits)
    yield from gkf.split(np.zeros(len(groups)), groups=groups)


def patient_overlap(groups: pd.Series, train: np.ndarray, test: np.ndarray) -> float:
    """Share of test encounters whose patient also appears in training."""
    seen = set(groups.iloc[train])
    return float(groups.iloc[test].isin(seen).mean())
