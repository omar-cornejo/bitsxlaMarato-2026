"""Relative muscle size: atrophy / (pseudo)hypertrophy flags.

Absolute areas depend on age and body size (patients range from infants to
adolescents), so each muscle is expressed as its share of the muscle area of
its region and side in the same slice. Normal shares come from public
healthy controls (scripts/public_learning.py normative), thigh only: there is
no public normative for the pelvis or the lower leg, so those stay 'unknown'.
Only large deviations are flagged (segmentation Dice ~0.83).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "knowledge" / "normative_area_t1.json"
ATROPHY_FACTOR = 0.5  # below 50% of the normal share (and below the 10th percentile of controls)
HYPERTROPHY_FACTOR = 1.8  # above 180% of the normal share (and above the 90th percentile)
# Chosen on public data: 1.8% of muscles flagged in healthy controls (leave-one-out) vs 21% in patients.


@lru_cache(maxsize=1)
def normative() -> dict:
    if not PATH.is_file():
        return {}
    with open(PATH, "rb") as f:
        return json.load(f)["rel_area"]


def volume_state(code: str, rel_area: float) -> str:
    ref = normative().get(code)
    if ref is None or rel_area != rel_area:
        return "unknown"
    if rel_area < min(ATROPHY_FACTOR * ref["median"], ref["p10"]):
        return "atrophy"
    if rel_area > max(HYPERTROPHY_FACTOR * ref["median"], ref["p90"]):
        return "hypertrophy"
    return "normal"
