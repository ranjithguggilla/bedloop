"""Constants shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "diabetic_data.csv.gz"
OUTPUT_DIR = ROOT / "outputs"
ASSET_DIR = ROOT / "assets"

SEED = 11
TARGET = "readmit_30d"

# Discharge dispositions after which a readmission cannot happen: expired, or hospice care.
# Taken from the IDS mapping that ships with the UCI dataset.
NON_READMITTABLE_DISPOSITIONS = (11, 13, 14, 19, 20, 21)


@dataclass(frozen=True)
class Economics:
    """Every number here is an assumption, not a measurement. Change them in one place."""

    cost_per_readmission: float = 15_000.0  # all-in cost avoided when a readmission is prevented
    cost_per_outreach: float = 250.0  # nurse call, med reconciliation, follow-up visit booking
    effect_of_outreach: float = 0.20  # share of readmissions prevented in contacted patients
    calls_per_day: int = 60  # care-team capacity
    discharges_per_day: int = 300


ECON = Economics()
