"""Metrics that matter for a ranked worklist: discrimination, calibration, capacity, net benefit."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def _bin_ids(p: np.ndarray, bins: int) -> np.ndarray:
    """Equal-count bins by value. Tied scores always share a bin, so a model with few distinct
    outputs is not scored on an arbitrary split of its ties."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.searchsorted(edges, p, side="right")


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Mean gap between predicted and observed rate over equal-count bins, weighted by size."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ids = _bin_ids(p, bins)
    total = 0.0
    for b in np.unique(ids):
        m = ids == b
        total += m.sum() * abs(y[m].mean() - p[m].mean())
    return float(total / len(p))


def summary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "auc": float(roc_auc_score(y, p)),
        "avg_precision": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "mean_pred": float(np.mean(p)),
        "base_rate": float(np.mean(y)),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ids = _bin_ids(p, bins)
    rows = []
    for b in np.unique(ids):
        m = ids == b
        rows.append({"n": int(m.sum()), "mean_pred": p[m].mean(), "observed": y[m].mean()})
    return pd.DataFrame(rows)


def cluster_bootstrap(
    groups: np.ndarray,
    fn,
    n_boot: int = 300,
    seed: int = 0,
) -> np.ndarray:
    """Resample whole patients and recompute ``fn(row_index)`` each time.

    Encounters of the same patient are correlated, so resampling rows would make every interval
    too narrow.
    """
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(groups)
    members = pd.Series(np.arange(len(groups))).groupby(codes).apply(np.asarray).to_numpy()
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniques), len(uniques))
        idx = np.concatenate(members[pick])
        out.append(fn(idx))
    return np.asarray(out)


def interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.quantile(samples, [a, 1 - a])
    return float(lo), float(hi)


def capture_at(y: np.ndarray, p: np.ndarray, flag_rate: float) -> dict[str, float]:
    """Flag the top ``flag_rate`` of encounters by score and report what that catches."""
    n = len(p)
    k = max(1, int(round(n * flag_rate)))
    top = np.argpartition(-p, k - 1)[:k]
    caught = float(y[top].sum())
    return {
        "flag_rate": flag_rate,
        "flagged": int(k),
        "precision": caught / k,
        "recall": caught / float(y.sum()),
        "lift": (caught / k) / float(y.mean()),
    }


def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """Decision curve: model, treat-everyone and treat-no-one net benefit per threshold."""
    n = len(y)
    prev = float(np.mean(y))
    rows = []
    for t in thresholds:
        flag = p >= t
        tp = float(np.sum(flag & (y == 1)))
        fp = float(np.sum(flag & (y == 0)))
        odds = t / (1 - t)
        rows.append(
            {
                "threshold": t,
                "model": tp / n - fp / n * odds,
                "treat_all": prev - (1 - prev) * odds,
                "treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)
