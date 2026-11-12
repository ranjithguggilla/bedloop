"""Loading and cleaning the encounter table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DATA_FILE, NON_READMITTABLE_DISPOSITIONS, TARGET

MISSING = "?"
AGE_MIDPOINT = {f"[{a}-{a + 10})": a + 5 for a in range(0, 100, 10)}

MED_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide", "citoglipton", "insulin",
    "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]  # fmt: skip


def load_raw(path: str | Path = DATA_FILE) -> pd.DataFrame:
    """Read the encounter table with ``?`` kept as a missing marker."""
    return pd.read_csv(path, na_values=MISSING, low_memory=False)


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[TARGET] = (out["readmitted"] == "<30").astype(int)
    return out


def exclude_non_readmittable(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop encounters that ended in death or hospice. Returns the frame and rows removed."""
    keep = ~df["discharge_disposition_id"].isin(NON_READMITTABLE_DISPOSITIONS)
    return df.loc[keep].reset_index(drop=True), int((~keep).sum())


def load_clean(path: str | Path = DATA_FILE, drop_expired: bool = True) -> pd.DataFrame:
    df = add_target(load_raw(path))
    if drop_expired:
        df, _ = exclude_non_readmittable(df)
    return df
