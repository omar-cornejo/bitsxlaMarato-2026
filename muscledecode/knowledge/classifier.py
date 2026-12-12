"""Rank the literature patterns by how well they match the measured involvement.

Transparent scoring, no trained model (there are far too few cases per
disease to learn one, and every step must be traceable):

1. Spared-vs-involved contrasts: for every pair (A involved/early, B spared)
   in a disease profile, check whether A is more affected than B on this
   patient (bilateral mean grade). Concordant +1, opposite -1, tie 0.
2. Key contrasts: the few pairs that the papers single out as
   discriminating (e.g. semitendinosus > semimembranosus in TTN), weighted x2.
3. Intramuscular distribution: rim (outside-in) or core involvement where
   the profile expects it (COL6, LAMA2).

score = weighted mean of the checks in [-1, 1]. Only checks whose muscles
were assessable count; `coverage` reports how many could be evaluated.
Relative comparisons make the score independent of overall severity, which
changes with age and disease stage.

Output is a SUGGESTION list for the specialist, never a diagnosis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from muscledecode import labels as L
from muscledecode.knowledge.patterns import load_patterns

KEY_WEIGHT = 2.0
DIST_WEIGHT = 2.0
UNEXPECTED_DIST_WEIGHT = 1.0
MIN_DIFF = 1.0  # grades: A must exceed B by at least this to count as "more affected"
MIN_FF_DIFF = 0.08  # fat fraction: same idea on the continuous measure (within the patient)
LOW_INVOLVEMENT_MAX_GRADE = 1  # below this everywhere: no pattern to match


@dataclass
class Check:
    kind: str  # "contrast" | "key" | "distribution"
    text: str
    result: int  # +1 supports, -1 against, 0 neutral
    weight: float
    muscles: list[str]  # codes involved, to link findings


@dataclass
class Candidate:
    disease: str
    name: str
    score: float
    coverage: float
    checks: list[Check] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    @property
    def supporting(self) -> list[Check]:
        return [c for c in self.checks if c.result > 0]

    @property
    def against(self) -> list[Check]:
        return [c for c in self.checks if c.result < 0]


def bilateral_grades(measures, qc) -> dict[str, float]:
    """Mean grade per muscle code over assessable sides."""
    out: dict[str, list[int]] = {}
    for m, me in measures.items():
        if qc[m].assessable:
            out.setdefault(m.code, []).append(me.grade)
    return {c: float(np.mean(g)) for c, g in out.items()}


def bilateral_ff(measures, qc) -> dict[str, float] | None:
    """Mean fat fraction per muscle code, or None when only grades exist (expert CSV)."""
    out: dict[str, list[float]] = {}
    for m, me in measures.items():
        ff = getattr(me, "fat_fraction", None)
        if ff is None:
            return None
        if qc[m].assessable:
            out.setdefault(m.code, []).append(ff)
    return {c: float(np.mean(v)) for c, v in out.items()}


def bilateral_distribution(measures, qc) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for m, me in measures.items():
        if qc[m].assessable:
            out.setdefault(m.code, []).append(me.distribution)
    return out


def _compare(a: str, b: str, g: dict[str, float], min_diff: float = MIN_DIFF) -> int | None:
    if a not in g or b not in g:
        return None
    d = g[a] - g[b]
    return 1 if d >= min_diff else -1 if d <= -min_diff else 0


def score_disease(key: str, prof: dict, g: dict[str, float], dist: dict[str, list[str]],
                  min_diff: float = MIN_DIFF) -> Candidate:
    checks: list[Check] = []
    n_possible = 0
    affected = list(dict.fromkeys(prof["early"] + prof["involved"]))
    for a in affected:
        for b in prof["spared"]:
            n_possible += 1
            r = _compare(a, b, g, min_diff)
            if r is not None:
                checks.append(Check("contrast", f"{a} more affected than {b}", r, 1.0, [a, b]))
    for a, b in prof.get("key_contrasts", []):
        n_possible += 1
        r = _compare(a, b, g, min_diff)
        if r is not None:
            checks.append(Check("key", f"key sign: {a} more affected than {b}", r, KEY_WEIGHT, [a, b]))
    for code, expected in (prof.get("distribution") or {}).items():
        n_possible += 1
        if code in dist:
            seen = dist[code]
            hit = sum(s == expected for s in seen)
            opposite = sum(s in ("rim", "core") and s != expected for s in seen)
            r = 1 if hit else -1 if opposite else 0
            checks.append(Check("distribution", f"{code}: {expected} pattern ({'/'.join(seen)})", r, DIST_WEIGHT, [code]))
    # rim/core signatures that other profiles predict but this one does not
    for code, expected in sorted(_signature_distributions() - set((prof.get("distribution") or {}).items())):
        if code in dist and expected in dist[code]:
            checks.append(Check("distribution", f"{code}: {expected} pattern not expected in this disease",
                                -1, UNEXPECTED_DIST_WEIGHT, [code]))
    wsum = sum(c.weight for c in checks)
    score = sum(c.result * c.weight for c in checks) / wsum if wsum else 0.0
    n_evaluated = sum(1 for c in checks if "not expected" not in c.text)
    return Candidate(key, prof["name"], score, n_evaluated / max(n_possible, 1), checks,
                     prof.get("refs", []), prof.get("caveats", []))


def _signature_distributions() -> set[tuple[str, str]]:
    return {(c, d) for p in load_patterns().values() for c, d in (p.get("distribution") or {}).items()}


def rank(measures, qc) -> tuple[list[Candidate], str | None]:
    """Return candidates sorted by score, and a note if no pattern can be matched."""
    g = bilateral_grades(measures, qc)
    if not g:
        return [], "No assessable muscle: pattern matching not possible."
    if max(g.values()) <= LOW_INVOLVEMENT_MAX_GRADE:
        return [], "No muscle beyond Mercuri 1: no selective pattern to match (normal or very early)."
    dist = bilateral_distribution(measures, qc)
    ff = bilateral_ff(measures, qc)
    # relative comparisons on the continuous fat fraction when measured
    # (independent of grade thresholds); expert grades otherwise
    values, min_diff = (ff, MIN_FF_DIFF) if ff else (g, MIN_DIFF)
    cands = [score_disease(k, p, values, dist, min_diff) for k, p in load_patterns().items()]
    cands.sort(key=lambda c: (c.score, c.coverage), reverse=True)
    return cands, None
