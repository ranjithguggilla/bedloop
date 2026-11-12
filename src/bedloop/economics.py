"""What a call list is worth, with every assumption passed in explicitly."""

from __future__ import annotations

import numpy as np

from .config import ECON, Economics


def outreach_value(y: np.ndarray, flagged: np.ndarray, econ: Economics = ECON) -> dict[str, float]:
    """Net value of contacting the flagged encounters, using their observed outcomes.

    A contacted patient who would have been readmitted is prevented with probability
    ``effect_of_outreach``. Everyone contacted costs ``cost_per_outreach``.
    """
    n_flagged = int(flagged.sum())
    caught = float(y[flagged].sum())
    prevented = caught * econ.effect_of_outreach
    gross = prevented * econ.cost_per_readmission
    spend = n_flagged * econ.cost_per_outreach
    return {
        "flagged": n_flagged,
        "readmissions_caught": caught,
        "prevented": prevented,
        "gross_saving": gross,
        "outreach_spend": spend,
        "net": gross - spend,
    }


def break_even_probability(econ: Economics = ECON) -> float:
    """Risk above which a call pays for itself in expectation."""
    return econ.cost_per_outreach / (econ.effect_of_outreach * econ.cost_per_readmission)


def break_even_effect(precision: float, econ: Economics = ECON) -> float:
    """Smallest outreach effect at which a list with this precision still breaks even."""
    return econ.cost_per_outreach / (precision * econ.cost_per_readmission)


def per_year(net_per_row: float, econ: Economics = ECON, days: int = 365) -> float:
    return net_per_row * econ.discharges_per_day * days
