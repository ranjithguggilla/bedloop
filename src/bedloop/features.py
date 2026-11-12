"""Turning the raw encounter table into model inputs, and the LACE-style reference score.

Nothing here learns from the data. Anything that does (category frequency cut-offs, scaling,
encoding) lives inside the sklearn pipelines in ``models.py`` so it is refit on training rows
only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import icd9
from .data import AGE_MIDPOINT, MED_COLUMNS

ADMISSION_TYPE = {
    1: "emergency", 2: "urgent", 3: "elective", 4: "newborn", 5: "unknown",
    6: "unknown", 7: "trauma", 8: "unknown",
}  # fmt: skip


def _admission_source(i: int) -> str:
    if i in (1, 2, 3):
        return "referral"
    if i in (4, 5, 6, 10, 18, 22, 25, 26):
        return "transfer"
    if i == 7:
        return "emergency_room"
    return "other"


def _disposition(i: int) -> str:
    if i == 1:
        return "home"
    if i in (6, 8):
        return "home_health"
    if i in (3, 4, 5, 15, 16, 17, 22, 23, 24, 27, 28, 29, 30):
        return "facility"
    if i in (2, 9, 10, 12):
        return "short_stay_hospital"
    if i in (7,):
        return "left_against_advice"
    return "other"


def lace_score(frame: pd.DataFrame) -> pd.Series:
    """LACE-style score: length of stay, acuity, comorbidity, emergency visits.

    Two approximations, both because of what the data holds. Emergency visits are counted over
    the previous year here, not the previous six months, and are capped at four as in the
    original. The comorbidity part is built from the three recorded diagnosis codes only.
    """
    stay = frame["time_in_hospital"]
    length = np.select(
        [stay < 1, stay == 1, stay == 2, stay == 3, stay <= 6, stay <= 13],
        [0, 1, 2, 3, 4, 5],
        default=7,
    )
    acuity = np.where(frame["admission_type_id"] == 1, 3, 0)
    comorb = frame["comorbidity_raw"].map(icd9.lace_comorbidity_points)
    ed = frame["number_emergency"].clip(upper=4)
    return pd.Series(length + acuity + comorb + ed, index=frame.index, name="lace")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model-ready columns. Row order and index are preserved."""
    out = pd.DataFrame(index=df.index)
    out["age_mid"] = df["age"].map(AGE_MIDPOINT).astype(float)
    out["gender"] = df["gender"].fillna("Unknown")
    out["race"] = df["race"].fillna("Unknown")

    for col in (
        "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
        "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    ):  # fmt: skip
        out[col] = df[col].astype(float)
    out["prior_visits"] = df[["number_outpatient", "number_emergency", "number_inpatient"]].sum(
        axis=1
    )

    out["admission_type"] = df["admission_type_id"].map(ADMISSION_TYPE).fillna("unknown")
    out["admission_source"] = df["admission_source_id"].map(_admission_source)
    out["discharge_to"] = df["discharge_disposition_id"].map(_disposition)
    out["payer"] = df["payer_code"].fillna("Unknown")
    out["specialty"] = df["medical_specialty"].fillna("Unknown")

    for i in (1, 2, 3):
        out[f"diag{i}_group"] = df[f"diag_{i}"].map(icd9.group_of)

    raw_points = [
        icd9.charlson_points(a, b, c)
        for a, b, c in zip(df["diag_1"], df["diag_2"], df["diag_3"], strict=True)
    ]
    out["comorbidity_raw"] = raw_points
    out["a1c"] = df["A1Cresult"].fillna("not_measured")
    out["glucose_serum"] = df["max_glu_serum"].fillna("not_measured")
    out["med_change"] = (df["change"] == "Ch").astype(float)
    out["on_diabetes_med"] = (df["diabetesMed"] == "Yes").astype(float)
    out["insulin"] = df["insulin"]
    out["n_meds_changed"] = df[MED_COLUMNS].isin(["Up", "Down"]).sum(axis=1).astype(float)
    out["n_meds_active"] = (df[MED_COLUMNS] != "No").sum(axis=1).astype(float)
    out["lace"] = lace_score(out.assign(admission_type_id=df["admission_type_id"]))
    return out


NUMERIC = [
    "age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    "prior_visits", "comorbidity_raw", "med_change", "on_diabetes_med", "n_meds_changed",
    "n_meds_active",
]  # fmt: skip
CATEGORICAL = [
    "gender", "race", "admission_type", "admission_source", "discharge_to", "payer", "specialty",
    "diag1_group", "diag2_group", "diag3_group", "a1c", "glucose_serum", "insulin",
]  # fmt: skip
# A deliberately small set a clinician could read in one line.
COMPACT_NUMERIC = [
    "age_mid", "time_in_hospital", "number_inpatient", "number_emergency", "number_outpatient",
    "number_diagnoses", "num_medications", "comorbidity_raw",
]  # fmt: skip
COMPACT_CATEGORICAL = ["admission_type", "discharge_to", "diag1_group"]
