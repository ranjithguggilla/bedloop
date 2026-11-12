"""ICD-9 diagnosis codes into broad clinical groups and a LACE-style comorbidity score.

The group lookup uses a sorted table of range starts and ``bisect`` so that one code costs
O(log r) rather than a scan over every range. A linear reference implementation is kept
next to it and the tests check that both agree on every code in the data.
"""

from __future__ import annotations

from bisect import bisect_right

# (low, high inclusive, group). Ranges follow the grouping used in the original study of this
# dataset and must not overlap; gaps fall through to "other".
_GROUP_RANGES: list[tuple[float, float, str]] = [
    (140.0, 239.99, "neoplasm"),
    (250.0, 250.99, "diabetes"),
    (390.0, 459.99, "circulatory"),
    (460.0, 519.99, "respiratory"),
    (520.0, 579.99, "digestive"),
    (580.0, 629.99, "genitourinary"),
    (710.0, 739.99, "musculoskeletal"),
    (785.0, 785.99, "circulatory"),
    (786.0, 786.99, "respiratory"),
    (787.0, 787.99, "digestive"),
    (788.0, 788.99, "genitourinary"),
    (800.0, 999.99, "injury"),
]
_GROUP_RANGES.sort()
_STARTS = [r[0] for r in _GROUP_RANGES]

GROUPS = [
    "circulatory", "respiratory", "digestive", "diabetes", "injury",
    "musculoskeletal", "genitourinary", "neoplasm", "other", "unknown",
]  # fmt: skip


def parse_code(code: object) -> float | None:
    """Numeric part of an ICD-9 code, ``-1`` for V codes, ``-2`` for E codes, None if missing."""
    if code is None:
        return None
    text = str(code).strip()
    if not text or text in {"?", "nan", "None"}:
        return None
    if text[0] in "Vv":
        return -1.0
    if text[0] in "Ee":
        return -2.0
    try:
        return float(text)
    except ValueError:
        return None


def group_of(code: object) -> str:
    value = parse_code(code)
    if value is None:
        return "unknown"
    i = bisect_right(_STARTS, value) - 1
    if i >= 0 and value <= _GROUP_RANGES[i][1]:
        return _GROUP_RANGES[i][2]
    return "other"


def group_of_linear(code: object) -> str:
    """Slow reference used by the tests."""
    value = parse_code(code)
    if value is None:
        return "unknown"
    for lo, hi, name in _GROUP_RANGES:
        if lo <= value <= hi:
            return name
    return "other"


# Charlson-style weights as used by the LACE index (van Walraven et al., 2010).
# (low, high, label, weight). A condition counts once however many of the three diagnosis
# fields match it.
_COMORBIDITY: list[tuple[float, float, str, int]] = [
    (410.0, 410.99, "previous_mi", 1),
    (412.0, 412.99, "previous_mi", 1),
    (430.0, 438.99, "cerebrovascular", 1),
    (440.0, 443.99, "peripheral_vascular", 1),
    (785.4, 785.4, "peripheral_vascular", 1),
    (428.0, 428.99, "heart_failure", 2),
    (250.4, 250.79, "diabetes_end_organ", 2),
    (490.0, 496.99, "chronic_pulmonary", 2),
    (500.0, 505.99, "chronic_pulmonary", 2),
    (571.0, 571.99, "mild_liver_or_renal", 2),
    (582.0, 583.99, "mild_liver_or_renal", 2),
    (140.0, 165.99, "tumour", 2),
    (170.0, 195.99, "tumour", 2),
    (200.0, 208.99, "tumour", 2),
    (290.0, 290.99, "dementia", 3),
    (710.0, 710.99, "connective_tissue", 3),
    (714.0, 714.99, "connective_tissue", 3),
    (725.0, 725.99, "connective_tissue", 3),
    (42.0, 44.99, "aids", 4),
    (572.2, 572.89, "severe_liver_or_renal", 4),
    (585.0, 586.99, "severe_liver_or_renal", 4),
    (196.0, 199.99, "metastatic", 6),
]

COMORBIDITY_LABELS = sorted({c[2] for c in _COMORBIDITY})


def comorbidities(*codes: object) -> dict[str, int]:
    """Map of matched condition label to weight for a set of diagnosis codes."""
    found: dict[str, int] = {}
    for code in codes:
        value = parse_code(code)
        if value is None:
            continue
        if value == -1.0 and str(code).strip().upper().startswith("V56"):
            found["severe_liver_or_renal"] = 4  # dialysis encounter
            continue
        if value < 0:
            continue
        for lo, hi, label, weight in _COMORBIDITY:
            if lo <= value <= hi:
                found[label] = max(found.get(label, 0), weight)
    return found


def charlson_points(*codes: object) -> int:
    return sum(comorbidities(*codes).values())


def lace_comorbidity_points(raw: int) -> int:
    """Charlson total to the C component of LACE (0, 1, 2, 3, then 5 for four or more)."""
    return 5 if raw >= 4 else raw
