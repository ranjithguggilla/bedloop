"""Small Gradio front end over ``scoring.explain``."""

from __future__ import annotations

from pathlib import Path

import joblib

from .config import OUTPUT_DIR
from .scoring import band, explain

DEFAULT_ROW = {
    "age_mid": 65.0, "gender": "Female", "race": "Caucasian", "time_in_hospital": 4.0,
    "num_lab_procedures": 43.0, "num_procedures": 1.0, "num_medications": 15.0,
    "number_outpatient": 0.0, "number_emergency": 0.0, "number_inpatient": 0.0,
    "number_diagnoses": 7.0, "prior_visits": 0.0, "admission_type": "emergency",
    "admission_source": "emergency_room", "discharge_to": "home", "payer": "Unknown",
    "specialty": "Unknown", "diag1_group": "circulatory", "diag2_group": "diabetes",
    "diag3_group": "circulatory", "comorbidity_raw": 0.0, "a1c": "not_measured",
    "glucose_serum": "not_measured", "med_change": 0.0, "on_diabetes_med": 1.0,
    "insulin": "No", "n_meds_changed": 0.0, "n_meds_active": 1.0, "lace": 5.0,
}  # fmt: skip


def assess(bundle: dict, **fields) -> dict:
    """Pure scoring function behind the form, so it can be tested without a browser."""
    row = dict(bundle["reference"])
    row.update(DEFAULT_ROW)
    row.update({k: v for k, v in fields.items() if v is not None})
    row["prior_visits"] = (
        row["number_outpatient"] + row["number_emergency"] + row["number_inpatient"]
    )
    risk, reasons = explain(bundle, row)
    return {
        "risk": risk,
        "status": band(risk, bundle["capacity_threshold"]),
        "threshold": bundle["capacity_threshold"],
        "reasons": [r.sentence() for r in reasons],
    }


def build(model_path: Path = OUTPUT_DIR / "model.joblib"):
    import gradio as gr

    bundle = joblib.load(model_path)

    def run(age, days, inpatient, emergency, outpatient, n_diag, n_meds, admit, dest, diag):
        r = assess(
            bundle, age_mid=float(age), time_in_hospital=float(days),
            number_inpatient=float(inpatient), number_emergency=float(emergency),
            number_outpatient=float(outpatient), number_diagnoses=float(n_diag),
            num_medications=float(n_meds), admission_type=admit, discharge_to=dest,
            diag1_group=diag,
        )  # fmt: skip
        text = f"Estimated 30-day readmission risk: {r['risk']:.1%}  ({r['status']})\n"
        text += f"Call-list line for a 20% daily capacity: {r['threshold']:.1%}\n\n"
        text += "\n".join(f"- {s}" for s in r["reasons"]) or "No single input moves the risk much."
        return text

    with gr.Blocks(title="bedloop") as demo:
        gr.Markdown(
            "### bedloop\nThirty-day readmission risk for a diabetic inpatient at discharge. "
            "A research tool built on public data, not a clinical device."
        )
        with gr.Row():
            age = gr.Slider(15, 95, 65, step=10, label="Age (band midpoint)")
            days = gr.Slider(1, 14, 4, step=1, label="Days in hospital")
            n_diag = gr.Slider(1, 16, 7, step=1, label="Diagnoses recorded")
            n_meds = gr.Slider(1, 60, 15, step=1, label="Medications given")
        with gr.Row():
            inpatient = gr.Slider(0, 10, 0, step=1, label="Inpatient stays, past year")
            emergency = gr.Slider(0, 10, 0, step=1, label="Emergency visits, past year")
            outpatient = gr.Slider(0, 10, 0, step=1, label="Outpatient visits, past year")
        with gr.Row():
            admission = gr.Dropdown(
                ["emergency", "urgent", "elective", "trauma"],
                value="emergency",
                label="Admission type",
            )
            discharge = gr.Dropdown(
                ["home", "home_health", "facility", "short_stay_hospital", "other"],
                value="home", label="Discharged to",
            )  # fmt: skip
            diag = gr.Dropdown(
                ["circulatory", "respiratory", "digestive", "diabetes", "injury",
                 "musculoskeletal", "genitourinary", "neoplasm", "other"],
                value="circulatory", label="Main diagnosis group",
            )  # fmt: skip
        out = gr.Textbox(label="Result", lines=8)
        gr.Button("Score").click(
            run, [age, days, inpatient, emergency, outpatient, n_diag, n_meds, admission,
                  discharge, diag], out,
        )  # fmt: skip
    return demo
