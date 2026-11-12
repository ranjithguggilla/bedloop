import numpy as np
import pandas as pd
import pytest

from bedloop import economics, fairness
from bedloop.config import Economics
from bedloop.worklist import TopK, daily_list


def test_topk_matches_full_sort():
    rng = np.random.default_rng(0)
    scores = rng.random(500)
    got = daily_list(((s, i) for i, s in enumerate(scores)), 25)
    want = sorted(range(500), key=lambda i: -scores[i])[:25]
    assert [item for _, item in got] == want


def test_topk_ties_keep_arrival_order():
    got = daily_list([(0.5, "a"), (0.5, "b"), (0.5, "c"), (0.9, "d")], 3)
    assert [i for _, i in got] == ["d", "a", "b"]


def test_topk_smaller_than_k_and_bad_k():
    top = TopK(5)
    top.push(0.1, "x")
    assert len(top) == 1 and top.ranked() == [(0.1, "x")]
    with pytest.raises(ValueError):
        TopK(0)


def test_topk_never_compares_payloads():
    top = TopK(1)
    top.push(0.4, {"a": 1})
    top.push(0.4, {"b": 2})  # dicts cannot be ordered, so a tie must not reach them
    assert len(top) == 1


def test_outreach_value_arithmetic():
    econ = Economics(cost_per_readmission=10_000, cost_per_outreach=100, effect_of_outreach=0.5)
    y = np.array([1, 1, 0, 0])
    flagged = np.array([True, False, True, False])
    v = economics.outreach_value(y, flagged, econ)
    assert v["readmissions_caught"] == 1 and v["prevented"] == 0.5
    assert v["gross_saving"] == 5_000 and v["outreach_spend"] == 200 and v["net"] == 4_800


def test_break_even_helpers_agree():
    econ = Economics(cost_per_readmission=12_000, cost_per_outreach=300, effect_of_outreach=0.25)
    assert economics.break_even_probability(econ) == pytest.approx(0.1)
    assert economics.break_even_effect(0.1, econ) == pytest.approx(0.25)
    assert economics.per_year(2.0, econ, days=10) == 2.0 * econ.discharges_per_day * 10


def test_audit_reports_group_rates():
    frame = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 50})
    y = np.array([1] * 10 + [0] * 40 + [0] * 50)
    p = np.concatenate([np.linspace(0.9, 0.1, 50), np.full(50, 0.05)])
    t = fairness.audit(frame, y, p, "g", 0.2).set_index("group")
    assert t.loc["a", "flag_rate"] == pytest.approx(0.4)
    assert t.loc["b", "flag_rate"] == 0.0
    assert t.loc["a", "recall"] == 1.0
    assert t.loc["b", "obs_over_pred"] == 0.0
