"""Group audit of a fixed-capacity call list."""

from __future__ import annotations

import numpy as np
import pandas as pd


def audit(
    frame: pd.DataFrame, y: np.ndarray, p: np.ndarray, group_col: str, flag_rate: float
) -> pd.DataFrame:
    """Per-group flag rate, recall, precision and calibration at one global threshold."""
    cut = np.quantile(p, 1 - flag_rate)
    flagged = p >= cut
    rows = []
    for name, idx in frame.groupby(group_col, observed=True).indices.items():
        yy, pp, ff = y[idx], p[idx], flagged[idx]
        positives = yy.sum()
        rows.append(
            {
                "group": name,
                "n": len(idx),
                "positives": int(positives),
                "flag_rate": float(ff.mean()),
                "recall": float(yy[ff].sum() / positives) if positives else np.nan,
                "precision": float(yy[ff].mean()) if ff.any() else np.nan,
                "observed_rate": float(yy.mean()),
                "mean_pred": float(pp.mean()),
                "obs_over_pred": float(yy.mean() / pp.mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
