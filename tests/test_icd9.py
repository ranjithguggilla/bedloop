import pytest

from bedloop import icd9
from bedloop.data import load_raw


def test_bisect_matches_linear_scan_on_every_code_in_the_data():
    raw = load_raw()
    codes = set(raw["diag_1"].dropna()) | set(raw["diag_2"].dropna()) | set(raw["diag_3"].dropna())
    assert len(codes) > 600
    for code in codes:
        assert icd9.group_of(code) == icd9.group_of_linear(code)


@pytest.mark.parametrize(
    "code,group",
    [
        ("250.83", "diabetes"),
        ("428", "circulatory"),
        ("786", "respiratory"),
        ("585", "genitourinary"),
        ("V57", "other"),
        ("E878", "other"),
        (None, "unknown"),
        ("?", "unknown"),
        ("999.99", "injury"),
        ("1000", "other"),
    ],
)
def test_group_lookup(code, group):
    assert icd9.group_of(code) == group


def test_range_edges_are_inclusive():
    assert icd9.group_of("390") == "circulatory"
    assert icd9.group_of("459.99") == "circulatory"
    assert icd9.group_of("460") == "respiratory"


def test_comorbidity_counts_each_condition_once():
    found = icd9.comorbidities("428", "428.0", "250.4")
    assert found == {"heart_failure": 2, "diabetes_end_organ": 2}
    assert icd9.charlson_points("428", "428.0", "250.4") == 4


def test_dialysis_v_code_counts_as_severe_renal():
    assert icd9.comorbidities("V56.0") == {"severe_liver_or_renal": 4}


def test_lace_comorbidity_mapping():
    assert [icd9.lace_comorbidity_points(i) for i in range(7)] == [0, 1, 2, 3, 5, 5, 5]


def test_missing_codes_score_zero():
    assert icd9.charlson_points(None, "?", "") == 0
