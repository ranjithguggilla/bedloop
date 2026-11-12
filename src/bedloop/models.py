"""Candidate models, simplest first. Every preprocessing step lives inside the pipeline."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import SEED
from .features import (
    CATEGORICAL,
    COMPACT_CATEGORICAL,
    COMPACT_NUMERIC,
    NUMERIC,
)


def _logit(numeric: list[str], categorical: list[str], c: float) -> Pipeline:
    parts = [("num", StandardScaler(), numeric)]
    if categorical:
        parts.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50),
                categorical,
            )
        )
    return Pipeline(
        [
            ("prep", ColumnTransformer(parts)),
            ("clf", LogisticRegression(C=c, max_iter=2000, random_state=SEED)),
        ]
    )


def _boosted() -> Pipeline:
    cols = NUMERIC + CATEGORICAL
    prep = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    min_frequency=50,
                    encoded_missing_value=-1,
                ),
                CATEGORICAL,
            ),
        ]
    )
    mask = [False] * len(NUMERIC) + [True] * len(CATEGORICAL)
    assert len(mask) == len(cols)
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=250,
        max_depth=4,
        min_samples_leaf=80,
        l2_regularization=2.0,
        categorical_features=mask,
        random_state=SEED,
    )
    return Pipeline([("prep", prep), ("clf", clf)])


CANDIDATES = {
    "lace_only": (lambda: _logit(["lace"], [], 1.0), ["lace"]),
    "compact_logit": (
        lambda: _logit(COMPACT_NUMERIC, COMPACT_CATEGORICAL, 0.5),
        COMPACT_NUMERIC + COMPACT_CATEGORICAL,
    ),
    "full_logit": (lambda: _logit(NUMERIC, CATEGORICAL, 0.05), NUMERIC + CATEGORICAL),
    "boosting": (_boosted, NUMERIC + CATEGORICAL),
}
# order of increasing complexity, used by the one-standard-error rule
COMPLEXITY_ORDER = ["lace_only", "compact_logit", "full_logit", "boosting"]


def make(name: str) -> tuple[Pipeline, list[str]]:
    factory, cols = CANDIDATES[name]
    return factory(), cols
