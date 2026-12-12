"""Deterministic, traceable structured report.

Every finding carries its evidence (label id, slice, measured values). Every
sentence of the text lists the finding ids it is built from, so a reviewer
can click a sentence and see the contour and numbers behind it.
No language model is involved: same input, same report.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from muscledecode import labels as L

GRADE_WORD = {0: "normal", 1: "mild", 2: "moderate", 3: "severe", 4: "end-stage"}
UNABLE = "unable to assess"


@dataclass
class Finding:
    id: str
    muscle: str  # code, e.g. "SM"
    muscle_name: str
    side: str  # "R" / "L"
    status: str  # "assessed" | "unable to assess"
    grade: int | None
    reason: str | None
    evidence: dict = field(default_factory=dict)


@dataclass
class Sentence:
    text: str
    refs: list[str]


@dataclass
class Suggestion:
    disease: str
    name: str
    score: float
    coverage: float
    supporting: list[Sentence]
    against: list[Sentence]
    refs: list[str]
    caveats: list[str]


@dataclass
class Report:
    findings: list[Finding]
    sentences: list[Sentence]
    method: dict
    warnings: list[str] = field(default_factory=list)
    suggestions: list[Suggestion] = field(default_factory=list)
    suggestion_note: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def text(self) -> str:
        return "\n".join(f"{s.text} [{', '.join(s.refs)}]" for s in self.sentences)


def _names(fs: list[Finding]) -> str:
    return ", ".join(f"{L.SIDE_NAME[f.side]} {f.muscle_name}" for f in fs)


DIST_TEXT = {"rim": "peripheral (outside-in) involvement with relative central sparing",
             "core": "central involvement with relative peripheral sparing"}
N_SUGGESTIONS = 3


def build_report(measures, qc, slice_index: int = 0, method: dict | None = None, warnings=None,
                 candidates=None, candidates_note: str | None = None) -> Report:
    """measures: {MuscleId: MuscleMeasure}; qc: {MuscleId: QCResult}."""
    findings: list[Finding] = []
    for i, m in enumerate(L.ALL_MUSCLES, start=1):
        q = qc[m]
        meas = measures.get(m)
        ev = {"label": m.label, "slice": slice_index}
        if meas is not None:
            ev.update(
                n_pixels=meas.n_pixels,
                area_mm2=round(meas.area_mm2, 1),
                mean_intensity=round(meas.mean_intensity, 1),
                fat_fraction=round(meas.fat_fraction, 3),
                fat_fraction_rim=None if meas.ff_rim != meas.ff_rim else round(meas.ff_rim, 3),
                fat_fraction_core=None if meas.ff_core != meas.ff_core else round(meas.ff_core, 3),
                distribution=meas.distribution,
            )
        if q.assessable and meas is not None:
            findings.append(Finding(f"F{i:02d}", m.code, L.NAMES[m.code], m.side, "assessed", meas.grade, None, ev))
        else:
            findings.append(Finding(f"F{i:02d}", m.code, L.NAMES[m.code], m.side, UNABLE, None, q.reason or "no measurement", ev))

    S: list[Sentence] = []
    assessed = [f for f in findings if f.status == "assessed"]
    # 1. affected muscles, most severe first
    for g in (4, 3, 2):
        for f in (f for f in assessed if f.grade == g):
            ff = f.evidence.get("fat_fraction", 0)
            S.append(Sentence(
                f"{L.SIDE_NAME[f.side].capitalize()} {f.muscle_name}: {GRADE_WORD[g]} fatty infiltration "
                f"(Mercuri {g}; estimated fat fraction {ff:.0%}).",
                [f.id],
            ))
    mild = [f for f in assessed if f.grade == 1]
    if mild:
        S.append(Sentence(f"Mild changes (Mercuri 1): {_names(mild)}.", [f.id for f in mild]))
    preserved = [f for f in assessed if f.grade == 0]
    if preserved:
        S.append(Sentence(f"Relatively preserved (Mercuri 0): {_names(preserved)}.", [f.id for f in preserved]))
    # 2. compartment pattern per side
    for side in L.SIDES:
        by_comp = {}
        for f in assessed:
            if f.side == side:
                by_comp.setdefault(L.COMPARTMENT[f.muscle], []).append(f)
        if not by_comp:
            continue
        means = {c: sum(x.grade for x in fs) / len(fs) for c, fs in by_comp.items()}
        worst = max(means, key=means.get)
        if means[worst] >= 1.5:
            fs = by_comp[worst]
            S.append(Sentence(
                f"{L.SIDE_NAME[side].capitalize()} thigh: involvement predominates in the {worst} compartment "
                f"(mean Mercuri {means[worst]:.1f}).",
                [f.id for f in fs],
            ))
    # 3. symmetry
    pairs = []
    for code in L.CODES:
        r = next(f for f in findings if f.muscle == code and f.side == "R")
        l_ = next(f for f in findings if f.muscle == code and f.side == "L")
        if r.status == l_.status == "assessed" and abs(r.grade - l_.grade) >= 2:
            pairs.append((r, l_))
    if pairs:
        for r, l_ in pairs:
            S.append(Sentence(
                f"Asymmetry in {r.muscle_name}: right Mercuri {r.grade} vs left Mercuri {l_.grade}.",
                [r.id, l_.id],
            ))
    else:
        both = [f.id for f in assessed]
        if both:
            S.append(Sentence("No marked left-right asymmetry (no muscle differs by 2 or more grades).", both))
    # 3b. intramuscular distribution
    for f in assessed:
        d = f.evidence.get("distribution")
        if d in DIST_TEXT:
            S.append(Sentence(
                f"{L.SIDE_NAME[f.side].capitalize()} {f.muscle_name}: {DIST_TEXT[d]} "
                f"(fat fraction rim {f.evidence['fat_fraction_rim']:.0%} vs centre {f.evidence['fat_fraction_core']:.0%}).",
                [f.id],
            ))
    # 4. unable to assess
    for f in findings:
        if f.status == UNABLE:
            S.append(Sentence(f"{L.SIDE_NAME[f.side].capitalize()} {f.muscle_name}: {UNABLE} ({f.reason}).", [f.id]))

    suggestions = []
    by_code: dict[str, list[str]] = {}
    for f in assessed:
        by_code.setdefault(f.muscle, []).append(f.id)
    for c in (candidates or [])[:N_SUGGESTIONS]:
        def sent(chk):
            ids = sorted({i for code in chk.muscles for i in by_code.get(code, [])})
            return Sentence(chk.text, ids)
        suggestions.append(Suggestion(
            c.disease, c.name, round(c.score, 3), round(c.coverage, 3),
            [sent(x) for kind in ("distribution", "key", "contrast") for x in c.supporting if x.kind == kind],
            [sent(x) for x in c.against], c.refs, c.caveats,
        ))
    if suggestions:
        S.append(Sentence(
            "Pattern most consistent with (suggestion for the specialist, not a diagnosis): "
            + "; ".join(f"{x.name} (match {x.score:+.2f})" for x in suggestions) + ".",
            sorted({i for x in suggestions for s_ in x.supporting for i in s_.refs}),
        ))
    return Report(findings, S, method or {}, list(warnings or []), suggestions, candidates_note)
