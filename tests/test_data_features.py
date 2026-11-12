import numpy as np
import pandas as pd

from bedloop import data, features


def test_exclusion_removes_only_death_and_hospice():
    raw = data.add_target(data.load_raw())
    kept, removed = data.exclude_non_readmittable(raw)
    assert removed == 2423
    assert len(kept) == len(raw) - removed
    assert not kept["discharge_disposition_id"].isin(data.NON_READMITTABLE_DISPOSITIONS).any()


def test_target_is_the_under_thirty_day_flag():
    raw = data.add_target(data.load_raw())
    assert set(raw["readmit_30d"].unique()) == {0, 1}
    assert (raw["readmit_30d"] == (raw["readmitted"] == "<30")).all()
    assert abs(raw["readmit_30d"].mean() - 0.1116) < 0.001


def test_features_keep_index_and_have_no_missing_values(frame, feats):
    assert feats.index.equals(frame.index)
    assert not feats[features.NUMERIC + features.CATEGORICAL].isna().any().any()


def test_features_never_see_the_label(feats):
    assert "readmit_30d" not in feats.columns
    assert "readmitted" not in feats.columns


def test_lace_components():
    frame = pd.DataFrame(
        {
            "time_in_hospital": [0, 1, 2, 3, 5, 10, 20],
            "admission_type_id": [1, 1, 3, 3, 1, 3, 1],
            "comorbidity_raw": [0, 1, 2, 3, 4, 0, 6],
            "number_emergency": [0, 0, 1, 2, 9, 0, 4],
        }
    )
    expected = [0 + 3 + 0 + 0, 1 + 3 + 1 + 0, 2 + 0 + 2 + 1, 3 + 0 + 3 + 2, 4 + 3 + 5 + 4,
                5 + 0 + 0 + 0, 7 + 3 + 5 + 4]  # fmt: skip
    assert features.lace_score(frame).tolist() == expected


def test_age_band_midpoints(feats, frame):
    assert feats["age_mid"].between(5, 95).all()
    assert (feats["prior_visits"] >= feats["number_inpatient"]).all()


def test_missing_categories_become_explicit_levels(feats):
    assert (feats["payer"] == "Unknown").any()
    assert (feats["a1c"] == "not_measured").any()
    assert np.isfinite(feats[features.NUMERIC].to_numpy()).all()
