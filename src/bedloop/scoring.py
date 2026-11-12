"""Score one discharge and say why, in words a care manager can use.

Reasons come from occlusion: put one input back to the typical training value and see how far the
risk moves. That works for any model and needs nothing beyond ``predict_proba``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

LABELS = {
    "number_inpatient": "inpatient stays in the past year",
    "number_emergency": "emergency visits in the past year",
    "number_outpatient": "outpatient visits in the past year",
    "prior_visits": "total hospital visits in the past year",
    "time_in_hospital": "days in hospital",
    "num_medications": "medications given",
    "num_lab_procedures": "lab tests run",
    "num_procedures": "procedures",
    "number_diagnoses": "diagnoses recorded",
    "age_mid": "age",
    "comorbidity_raw": "comorbidity burden",
    "discharge_to": "where the patient goes next",
    "admission_type": "type of admission",
    "admission_source": "where the admission came from",
    "diag1_group": "main diagnosis group",
    "diag2_group": "second diagnosis group",
    "diag3_group": "third diagnosis group",
    "specialty": "treating specialty",
    "payer": "payer",
    "a1c": "A1C result",
    "glucose_serum": "glucose serum result",
    "insulin": "insulin status",
    "med_change": "diabetes medication changed",
    "on_diabetes_med": "on diabetes medication",
    "n_meds_changed": "number of drugs changed",
    "n_meds_active": "number of active diabetes drugs",
    "race": "race",
    "gender": "gender",
}
# Race and gender stay in the model inputs only so the audit can look at them; they are never
# offered as a reason on a screen.
HIDDEN_REASONS = {"race", "gender"}


@dataclass
class Reason:
    feature: str
    label: str
    value: object
    effect: float  # change in risk when this input is set to its typical value, signed

    def sentence(self) -> str:
        direction = "raises" if self.effect > 0 else "lowers"
        return f"{self.label} ({self.value}) {direction} the risk by about {abs(self.effect):.1%}"


def score_row(bundle: dict, row: dict) -> float:
    frame = pd.DataFrame([row])[bundle["columns"]]
    return float(bundle["model"].predict_proba(frame)[:, 1][0])


def explain(bundle: dict, row: dict, top: int = 4) -> tuple[float, list[Reason]]:
    base = score_row(bundle, row)
    ref = bundle["reference"]
    out: list[Reason] = []
    for col in bundle["columns"]:
        if col in HIDDEN_REASONS or col not in ref:
            continue
        probe = dict(row)
        probe[col] = ref[col]
        shift = base - score_row(bundle, probe)
        if abs(shift) >= 0.002:
            out.append(Reason(col, LABELS.get(col, col), row[col], shift))
    out.sort(key=lambda r: abs(r.effect), reverse=True)
    return base, out[:top]


def band(risk: float, threshold: float) -> str:
    if risk >= threshold:
        return "on today's call list"
    if risk >= 0.5 * threshold:
        return "below the call line"
    return "low"
