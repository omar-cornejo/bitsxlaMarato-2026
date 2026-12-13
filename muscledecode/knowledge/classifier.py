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
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from muscledecode import labels as L
from muscledecode.knowledge.patterns import load_patterns

KEY_WEIGHT = 4.0  # tuned on half of Myo-Guide (976 expert-graded patients), validated on the other half
DIST_WEIGHT = 2.0
UNEXPECTED_DIST_WEIGHT = 1.0
VOLUME_WEIGHT = 1.5
EVIDENCE_PRIOR = 6.0  # pseudo-weight of "no evidence" added to the denominator (same tuning)
GATE_MIN_ABNORMAL = 2  # muscles beyond the healthy 95th percentile needed to look for a pattern
GATE_MARGIN = 0.03
GATE_MIN_REFERENCED = 4  # thigh muscles with a healthy reference needed to use this gate
MIN_DIFF = 1.0  # grades: A must exceed B by at least this to count as "more affected"
MIN_FF_DIFF = 0.04  # fat fraction: same idea on the continuous measure (within the patient);
# tuned on 87 public patients/controls (scripts/public_learning.py tune), not on hackathon cases
LOW_INVOLVEMENT_MAX_GRADE = 1  # below this everywhere: no pattern to match
LOW_INVOLVEMENT_MAX_FF = 0.20  # same on the measured fat fraction (a healthy control reached 0.15)
PEDIATRIC_AGE = 18  # below this, a profile's paediatric_key_contrasts are used when defined


@dataclass
class Check:
    kind: str  # "contrast" | "key" | "distribution"
    text: str
    result: float  # +1 supports, -1 against, 0 neutral (graded in between with soft comparisons)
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
        return [c for c in self.checks if c.result >= 0.5]

    @property
    def against(self) -> list[Check]:
        return [c for c in self.checks if c.result <= -0.5]


def bilateral_grades(measures, qc) -> dict[str, float]:
    """Mean grade per muscle code over assessable sides."""
    out: dict[str, list[int]] = {}
    for m, me in measures.items():
        if qc[m].assessable:
            out.setdefault(m.code, []).append(me.grade)
    return {c: float(np.mean(g)) for c, g in out.items()}


NORMATIVE_PATH = Path(__file__).with_name("normative_t1.json")


def normative_p95() -> dict[str, float]:
    if not NORMATIVE_PATH.is_file():
        return {}
    with open(NORMATIVE_PATH, "rb") as f:
        return {k: float(v) for k, v in json.load(f).get("p95_ff", {}).items()}


def _healthy_range_gate(ff: dict | None) -> bool | None:
    """True if >= GATE_MIN_ABNORMAL thigh muscles exceed the healthy 95th percentile.

    Chosen on 88 public subjects (healthy controls left out of their own
    reference): 100% of controls without a pattern, 79% of patients with one,
    vs 71% / 79% for a fixed fat-fraction threshold. None (fall back to the
    fixed threshold) when too few thigh muscles have a healthy reference.
    """
    p95 = normative_p95()
    if not ff or not p95:
        return None
    usable = [c for c in ff if c in p95]
    if len(usable) < GATE_MIN_REFERENCED:
        return None
    return sum(ff[c] > p95[c] + GATE_MARGIN for c in usable) >= GATE_MIN_ABNORMAL


def bilateral_ff(measures, qc) -> dict[str, float] | None:
    """Mean fat fraction per muscle code, or None when only grades exist (expert CSV).
    (Subtracting a healthy baseline per muscle did not help on public data.)"""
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


def _compare(a: str, b: str, g: dict[str, float], min_diff: float = MIN_DIFF, soft: bool = False):
    """+1 if a is clearly more affected than b, -1 if clearly less, 0 if similar.

    Only muscles of the same region are compared: each region can come from
    a different series (coil, sequence), so absolute values across regions
    are not comparable. soft=True returns a graded value in [-1, 1] so a
    small measurement error cannot flip a whole check.
    """
    if a not in g or b not in g or L.REGION.get(a) != L.REGION.get(b):
        return None
    d = g[a] - g[b]
    if soft:
        return float(np.clip(d / (2 * min_diff), -1, 1))
    return 1 if d >= min_diff else -1 if d <= -min_diff else 0


def effective_profile(prof: dict, age: float | None, pediatric_if_unknown: bool = False) -> dict:
    """Profile whose key contrasts apply at the patient's age.

    Some signs flip with age: in adult laminopathies the adductor longus is
    relatively spared, while in paediatric laminopathies it is infiltrated
    early (Lin 2018; Gomez-Andres 2016), so the adult AL-anchored contrasts
    would vote against LMNA in children. A profile may define
    `pediatric_key_contrasts` (validated on the paediatric public profiles);
    without a known age the base (adult) keys are used, unless pediatric_if_unknown
    (the hackathon pipeline: a paediatric cohort, and anonymised headers often lack the age).
    """
    child = age < PEDIATRIC_AGE if age is not None else pediatric_if_unknown
    if child and prof.get("pediatric_key_contrasts") is not None:
        p = dict(prof)
        p["key_contrasts"] = prof["pediatric_key_contrasts"]
        return p
    return prof


def _pairs(prof: dict) -> set[tuple[str, str]]:
    affected = list(dict.fromkeys(prof["early"] + prof["involved"]))
    out = {(a, b) for a in affected for b in prof["spared"] if L.REGION.get(a) == L.REGION.get(b)}
    return out | {tuple(x) for x in prof.get("key_contrasts", [])}


@lru_cache(maxsize=1)
def _specificity() -> dict[tuple[str, str], float]:
    """Weight of each 'A more affected than B' sign: rare across diseases -> high.

    log(1 + N / n_diseases_with_this_sign), normalised so the most specific
    sign weighs 1. A sign shared by most patterns tells little apart.

    An alternative was tested and dropped (REPRODUCIBILITY.md, "what did NOT
    work"): weighing by the sign's measured prevalence across the 975 public
    Myo-Guide patients (scripts/mine_signs.py weights) - it reshuffled first
    places between the generic profiles without a net gain and slightly hurt
    the sharp LAMA2/TK2 specificity.
    """
    pats = load_patterns()
    count: dict[tuple[str, str], int] = {}
    for prof in pats.values():
        for pr in _pairs(prof):
            count[pr] = count.get(pr, 0) + 1
    n = len(pats)
    w = {pr: np.log(1 + n / c) for pr, c in count.items()}
    top = max(w.values())
    return {pr: v / top for pr, v in w.items()}


def score_disease(key: str, prof: dict, g: dict[str, float], dist: dict[str, list[str]],
                  min_diff: float = MIN_DIFF, soft: bool = False, vol: dict | None = None,
                  grad: dict | None = None) -> Candidate:
    checks: list[Check] = []
    n_possible = 0
    spec = _specificity()
    vol = vol or {}
    grad = grad or {}
    affected = list(dict.fromkeys(prof["early"] + prof["involved"]))
    for a in affected:
        for b in prof["spared"]:
            n_possible += 1
            r = _compare(a, b, g, min_diff, soft)
            if r is not None:
                checks.append(Check("contrast", f"{a} more affected than {b}", r, spec.get((a, b), 1.0), [a, b]))
    for a, b in prof.get("key_contrasts", []):
        n_possible += 1
        r = _compare(a, b, g, min_diff, soft)
        if r is not None:
            checks.append(Check("key", f"key sign: {a} more affected than {b}", r,
                                KEY_WEIGHT * spec.get((a, b), 1.0), [a, b]))
    for code, expected in (prof.get("distribution") or {}).items():
        n_possible += 1
        if code in dist:
            seen = dist[code]
            hit = sum(s == expected for s in seen)
            opposite = sum(s in ("rim", "core") and s != expected for s in seen)
            r = 1 if hit else -1 if opposite else 0
            checks.append(Check("distribution", f"{code}: {expected} pattern ({'/'.join(seen)})", r, DIST_WEIGHT, [code]))
    for code, expected in (prof.get("volume") or {}).items():
        n_possible += 1
        states = vol.get(code, [])
        known = [x for x in states if x != "unknown"]
        if known:
            hit = sum(x == expected for x in known)
            opposite = sum(x in ("atrophy", "hypertrophy") and x != expected for x in known)
            r = 1 if hit else -1 if opposite else 0
            checks.append(Check("volume", f"{code}: {expected} ({'/'.join(known)})", r, VOLUME_WEIGHT, [code]))
    for code, expected in (prof.get("gradient") or {}).items():
        n_possible += 1
        states = [x for x in grad.get(code, []) if x not in ("unknown",)]
        if states:
            hit = sum(x == expected for x in states)
            opposite = sum(x in ("proximal", "distal") and x != expected for x in states)
            r = 1 if hit else -1 if opposite else 0
            checks.append(Check("gradient", f"{code}: {expected} predominance ({'/'.join(states)})", r,
                                DIST_WEIGHT, [code]))
    # rim/core signatures that other profiles predict but this one does not
    for code, expected in sorted(_signature_distributions() - set((prof.get("distribution") or {}).items())):
        if code in dist and expected in dist[code]:
            checks.append(Check("distribution", f"{code}: {expected} pattern not expected in this disease",
                                -1, UNEXPECTED_DIST_WEIGHT, [code]))
    wsum = sum(c.weight for c in checks)
    # evidence shrinkage: a few satisfied checks cannot give a perfect score
    score = sum(c.result * c.weight for c in checks) / (wsum + EVIDENCE_PRIOR) if wsum else 0.0
    n_evaluated = sum(1 for c in checks if "not expected" not in c.text)
    return Candidate(key, prof["name"], score, n_evaluated / max(n_possible, 1), checks,
                     prof.get("refs", []), prof.get("caveats", []))


def _signature_distributions() -> set[tuple[str, str]]:
    return {(c, d) for p in load_patterns().values() for c, d in (p.get("distribution") or {}).items()}


def rank(measures, qc, age: float | None = None, pediatric_if_unknown: bool = False
         ) -> tuple[list[Candidate], str | None]:
    """Return candidates sorted by score, and a note if no pattern can be matched.

    age in years, when known: profiles with a paediatric variant use it for
    patients below PEDIATRIC_AGE."""
    g = bilateral_grades(measures, qc)
    if not g:
        return [], "No assessable muscle: pattern matching not possible."
    ff = bilateral_ff(measures, qc)
    gate = _healthy_range_gate(ff)
    if gate is not None:
        if not gate:
            return [], (f"Fewer than {GATE_MIN_ABNORMAL} muscles beyond the healthy range: "
                        "no selective pattern to match (normal or very early).")
    elif max(g.values()) <= LOW_INVOLVEMENT_MAX_GRADE or (ff and max(ff.values()) < LOW_INVOLVEMENT_MAX_FF):
        return [], "No muscle clearly affected: no selective pattern to match (normal or very early)."
    return score_all(measures, qc, age, pediatric_if_unknown), None


def score_all(measures, qc, age: float | None = None, pediatric_if_unknown: bool = False) -> list[Candidate]:
    """Every pattern scored, best first, WITHOUT the abstention gates of rank().
    Used for the tentative ranking shown when rank() abstains: low evidence, labelled as such."""
    g = bilateral_grades(measures, qc)
    if not g:
        return []
    ff = bilateral_ff(measures, qc)
    dist = bilateral_distribution(measures, qc)
    # relative comparisons on the continuous fat fraction when measured
    # (independent of grade thresholds); expert grades otherwise
    values, min_diff, soft = (ff, MIN_FF_DIFF, True) if ff else (g, MIN_DIFF, False)
    vol = {}
    for m, me in measures.items():
        if qc[m].assessable and hasattr(me, "volume"):
            vol.setdefault(m.code, []).append(me.volume)
    grad = {}
    for m, me in measures.items():
        if qc[m].assessable and hasattr(me, "gradient"):
            grad.setdefault(m.code, []).append(me.gradient)
    cands = [score_disease(k, effective_profile(p, age, pediatric_if_unknown), values, dist, min_diff, soft, vol, grad)
             for k, p in load_patterns().items()]
    cands.sort(key=lambda c: (c.score, c.coverage), reverse=True)
    return cands
