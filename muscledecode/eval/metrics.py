"""Evaluation against the expert reference. Returns aggregates only."""
from __future__ import annotations

import numpy as np

from muscledecode import labels as L

N_GRADES = 5


def dice_per_label(pred: np.ndarray, ref: np.ndarray, label_ids) -> dict[int, float]:
    out = {}
    for k in label_ids:
        p, r = pred == k, ref == k
        s = p.sum() + r.sum()
        if s == 0:
            continue  # absent in both: not scored
        out[k] = float(2 * (p & r).sum() / s)
    return out


def identification_rate(dice: dict[int, float], threshold: float = 0.5) -> float:
    """Fraction of reference muscles found with Dice >= threshold."""
    return float(np.mean([d >= threshold for d in dice.values()])) if dice else float("nan")


def confusion(ref: list[int], pred: list[int], n: int = N_GRADES) -> np.ndarray:
    cm = np.zeros((n, n), int)
    for r, p in zip(ref, pred):
        cm[r, p] += 1
    return cm


def quadratic_weighted_kappa(ref: list[int], pred: list[int], n: int = N_GRADES) -> float:
    if len(ref) == 0:
        return float("nan")
    O = confusion(ref, pred, n).astype(float)
    i, j = np.indices((n, n))
    W = (i - j) ** 2 / (n - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else 1.0


def grade_agreement(ref: list[int], pred: list[int]) -> dict:
    ref, pred = np.asarray(ref), np.asarray(pred)
    return {
        "n": int(ref.size),
        "kappa_quadratic": quadratic_weighted_kappa(ref.tolist(), pred.tolist()),
        "exact": float((ref == pred).mean()) if ref.size else float("nan"),
        "within_1": float((np.abs(ref - pred) <= 1).mean()) if ref.size else float("nan"),
        "confusion": confusion(ref.tolist(), pred.tolist()).tolist(),
    }


def audit_report(report, expert_grades: dict[L.MuscleId, int]) -> dict:
    """Count omitted and unsupported findings.

    omitted: a muscle with an expert grade that the report neither grades nor
      marks as 'unable to assess'.
    unsupported: a sentence with no reference, or one that cites a finding
      that does not exist or has no measured evidence.
    """
    by_id = {f.id: f for f in report.findings}
    covered = {(f.muscle, f.side) for f in report.findings}
    cited = {r for s in report.sentences for r in s.refs}
    omitted = 0
    for m in expert_grades:
        f = next((f for f in report.findings if (f.muscle, f.side) == (m.code, m.side)), None)
        if (m.code, m.side) not in covered or f is None or f.id not in cited:
            omitted += 1
    unsupported = 0
    sugg_sentences = [x for sg in getattr(report, "suggestions", []) for x in sg.supporting + sg.against]
    for s in report.sentences + sugg_sentences:
        if not s.refs or any(r not in by_id for r in s.refs):
            unsupported += 1
            continue
        for r in s.refs:
            f = by_id[r]
            if f.status == "assessed" and "fat_fraction" not in f.evidence and "grade_source" not in f.evidence:
                unsupported += 1
                break
    return {"omitted": omitted, "unsupported": unsupported, "sentences": len(report.sentences)}
