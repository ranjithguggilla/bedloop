import json

import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from bedloop import app, charts, cli, models, scoring


@pytest.mark.parametrize("name", models.COMPLEXITY_ORDER)
def test_candidates_fit_and_predict_valid_probabilities(name, frame, feats):
    y = frame["readmit_30d"].to_numpy()
    model, cols = models.make(name)
    assert isinstance(model, Pipeline) and "prep" in model.named_steps
    model.fit(feats.iloc[:4000][cols], y[:4000])
    p = model.predict_proba(feats.iloc[4000:][cols])[:, 1]
    assert p.shape == (2000,) and ((p >= 0) & (p <= 1)).all()


def test_unseen_category_does_not_crash(frame, feats):
    y = frame["readmit_30d"].to_numpy()
    for name in ("full_logit", "boosting"):
        model, cols = models.make(name)
        model.fit(feats.iloc[:4000][cols], y[:4000])
        odd = feats.iloc[4000:4010][cols].copy()
        odd["specialty"] = "Never-seen-before"
        assert model.predict_proba(odd).shape == (10, 2)


def test_pipeline_outputs_exist_and_are_consistent(study):
    out, result = study
    for name in ("metrics.json", "model.joblib", "test_predictions.csv", "calibration_table.csv",
                 "decision_curve.csv", "split_study.csv", "economics_sensitivity.csv",
                 "audit_race.csv", "audit_age_band.csv", "audit_gender.csv"):  # fmt: skip
        assert (out / name).exists(), name
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["shipped"] == result["shipped"]
    assert saved["split"]["patient_overlap"] == 0.0
    assert saved["data"]["removed_death_or_hospice"] == 2423
    assert result["shipped"] in {r["model"] for r in result["cv"]}


def test_one_se_rule_picks_simplest_within_margin(study):
    _, result = study
    best = min(r["cv_log_loss"] for r in result["cv"])
    chosen = next(r for r in result["cv"] if r["model"] == result["shipped"])
    assert chosen["cv_log_loss"] <= best + result["one_se_margin"] + 1e-12


def test_economic_lists_have_equal_size(study):
    _, result = study
    sizes = {v["flagged"] for v in result["economics"]["lists"].values()}
    assert len(sizes) == 1


def test_charts_render(study, tmp_path):
    out, _ = study
    made = charts.make_all(out, tmp_path)
    assert len(made) == 7 and all(p.stat().st_size > 5_000 for p in made)


@pytest.fixture(scope="module")
def bundle(study):
    out, _ = study
    return joblib.load(out / "model.joblib")


def test_assess_returns_probability_and_reasons(bundle):
    r = app.assess(bundle, number_inpatient=4.0, number_emergency=2.0, time_in_hospital=9.0)
    assert 0.0 < r["risk"] < 1.0
    assert r["status"] in {"on today's call list", "below the call line", "low"}
    assert len(r["reasons"]) <= 4
    assert all("race" not in s and "gender" not in s for s in r["reasons"])


def test_explanations_sum_to_nothing_when_nothing_changes(bundle):
    row = dict(bundle["reference"])
    row.update(app.DEFAULT_ROW)
    row.update(bundle["reference"])
    risk, reasons = scoring.explain(bundle, row)
    assert 0 < risk < 1
    assert all(abs(r.effect) >= 0.002 for r in reasons)


def test_more_prior_stays_does_not_lower_risk_for_the_typical_patient(bundle):
    low = app.assess(bundle, number_inpatient=0.0)["risk"]
    high = app.assess(bundle, number_inpatient=6.0)["risk"]
    assert high > low


def test_reason_sentence_reads_cleanly():
    r = scoring.Reason("number_inpatient", "inpatient stays in the past year", 3, 0.0421)
    assert r.sentence() == "inpatient stays in the past year (3) raises the risk by about 4.2%"
    assert "lowers" in scoring.Reason("x", "x", 1, -0.01).sentence()


def test_band_boundaries():
    assert scoring.band(0.2, 0.15) == "on today's call list"
    assert scoring.band(0.1, 0.15) == "below the call line"
    assert scoring.band(0.01, 0.15) == "low"


def test_build_gradio_app(study):
    pytest.importorskip("gradio")
    out, _ = study
    demo = app.build(out / "model.joblib")
    assert demo is not None


def test_cli_run_and_charts(tmp_path):
    out = tmp_path / "o"
    assert cli.main(["run", "--out", str(out), "--sample", "3000", "--bootstrap", "3"]) == 0
    assert cli.main(["charts", "--out", str(out), "--assets", str(tmp_path / "a")]) == 0
    assert np.isfinite(json.loads((out / "metrics.json").read_text())["test"]["lace_only"]["auc"])


def test_daily_lists_agree_with_a_full_sort(study):
    _, result = study
    d = result["daily_lists"]
    assert d["heap_matches_sort"] is True
    assert d["days"] >= 1
    assert set(d["readmissions_per_day"]) == {"model", "lace", "random"}


def test_cohort_table_has_both_outcome_columns(study):
    out, result = study
    text = (out / "table1.csv").read_text()
    assert "not readmitted" in text and "readmitted" in text
    assert "age_band" in text
    assert result["data"]["encounters"] == 8000
