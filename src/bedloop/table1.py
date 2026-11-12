"""Cohort description in the usual clinical-paper layout, split by the outcome."""

from __future__ import annotations

import pandas as pd
from tableone import TableOne

from .config import TARGET

COLUMNS = [
    "age_band", "gender", "race", "time_in_hospital", "number_inpatient", "number_emergency",
    "num_medications", "number_diagnoses", "admission_type", "discharge_to", "diag1_group",
]  # fmt: skip
CATEGORICAL = [
    "age_band", "gender", "race", "admission_type", "discharge_to", "diag1_group",
]  # fmt: skip


def cohort_table(feats: pd.DataFrame, y) -> pd.DataFrame:
    frame = feats.copy()
    frame["age_band"] = pd.cut(
        frame["age_mid"], [0, 40, 60, 80, 100],
        labels=["under 40", "40-59", "60-79", "80+"], right=False,
    ).astype(str)  # fmt: skip
    frame[TARGET] = pd.Series(y, index=frame.index).map({0: "not readmitted", 1: "readmitted"})
    table = TableOne(
        frame, columns=COLUMNS, categorical=CATEGORICAL, groupby=TARGET,
        nonnormal=["number_inpatient", "number_emergency"], pval=False, overall=True,
    )  # fmt: skip
    return table.tableone
