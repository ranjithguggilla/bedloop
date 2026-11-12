import numpy as np
import pandas as pd
import pytest

from bedloop import evaluate, splits


def test_patient_split_has_no_shared_patients():
    groups = pd.Series(np.repeat(np.arange(500), 3))
    tr, te = splits.patient_split(groups, 0.2, seed=1)
    assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[te]))
    assert splits.patient_overlap(groups, tr, te) == 0.0
    assert len(tr) + len(te) == len(groups)


def test_row_split_leaks_patients():
    groups = pd.Series(np.repeat(np.arange(500), 3))
    tr, te = splits.row_split(len(groups), 0.2, seed=1)
    assert splits.patient_overlap(groups, tr, te) > 0.5


def test_ordered_split_is_chronological():
    key = pd.Series([5, 3, 9, 1, 7, 2, 8, 4, 6, 10])
    tr, te = splits.ordered_split(key, 0.2)
    assert key.iloc[tr].max() < key.iloc[te].min()


def test_grouped_folds_keep_patients_together():
    groups = pd.Series(np.repeat(np.arange(100), 4))
    for tr, va in splits.grouped_folds(groups, 5):
        assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[va]))


def test_ece_is_zero_for_a_perfectly_calibrated_constant():
    y = np.array([1] * 10 + [0] * 90)
    assert evaluate.expected_calibration_error(y, np.full(100, 0.1)) == pytest.approx(0.0)


def test_ece_detects_overconfidence():
    y = np.array([1] * 10 + [0] * 90)
    assert evaluate.expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.4)


def test_capture_at_known_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2])
    c = evaluate.capture_at(y, p, 0.2)
    assert c["flagged"] == 2 and c["precision"] == 1.0
    assert c["recall"] == pytest.approx(2 / 3)
    assert c["lift"] == pytest.approx(1.0 / 0.3)


def test_net_benefit_formulas():
    y = np.array([1, 0, 0, 0] * 25)
    p = np.array([0.8, 0.3, 0.2, 0.1] * 25)
    nb = evaluate.net_benefit(y, p, np.array([0.5]))
    assert nb["model"].iloc[0] == pytest.approx(0.25)  # 25 true positives of 100, no false ones
    assert nb["treat_all"].iloc[0] == pytest.approx(0.25 - 0.75 * 1.0)
    assert nb["treat_none"].iloc[0] == 0.0


def test_cluster_bootstrap_resamples_whole_patients():
    groups = np.repeat(np.arange(50), 4)
    seen = []

    def fn(idx):
        counts = pd.Series(groups[idx]).value_counts()
        seen.append(set(counts % 4))
        return np.array([len(idx)])

    out = evaluate.cluster_bootstrap(groups, fn, n_boot=20, seed=0)
    assert out.shape == (20, 1)
    assert all(s == {0} for s in seen)  # every patient shows up in whole multiples of four rows
    assert (out[:, 0] == 200).all()


def test_interval_is_ordered():
    lo, hi = evaluate.interval(np.arange(100.0))
    assert lo < hi
