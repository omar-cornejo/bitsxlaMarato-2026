"""Explicació determinista (Opció A): regles + plantilles sobre `narrative.py`.

No hi ha cap LLM. El text es construeix només amb els fets de Table A/B.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from muscledecode.report.narrative import T, as_text, narrative  # noqa: E402

TITLE = {
    "ca": "Explicació (regles)",
    "es": "Explicación (reglas)",
    "en": "Explanation (rules)",
}
LOW_COVERAGE = {
    "ca": "No interpretable per cobertura insuficient (<50%).",
    "es": "No interpretable por cobertura insuficiente (<50%).",
    "en": "Not interpretable due to insufficient coverage (<50%).",
}


def _check(x):
    return SimpleNamespace(text=str(x.get("text") or ""), refs=[])


def explanation_from_payload(payload: dict, lang: str = "ca") -> str:
    result = payload.get("result") or {}
    match = payload.get("match") or {}
    rows = result.get("rows") or []

    findings = []
    by_muscle = {}
    for i, r in enumerate(rows):
        code = r.get("code") or r.get("muscle")
        if not code:
            continue
        assessed = bool(r.get("assessable", r.get("status") == "ok")) and r.get("grade") is not None
        grade = r.get("grade") if assessed else None
        findings.append(SimpleNamespace(
            id=f"F{i + 1:02d}", muscle=code, side=r.get("side", "R"),
            status="assessed" if assessed else "unable to assess",
            grade=grade,
            evidence={
                "fat_fraction": r.get("ff"),
                "distribution": r.get("distribution"),
                "volume": r.get("volume"),
            },
        ))
        if assessed:
            by_muscle.setdefault(code, {})[r.get("side", "R")] = grade

    sentences = []
    for code, sides in by_muscle.items():
        if "R" in sides and "L" in sides and abs(sides["R"] - sides["L"]) >= 2:
            sentences.append(SimpleNamespace(
                text=f"Asymmetry in {code}: right {sides['R']} vs left {sides['L']}.",
                refs=[],
            ))

    suggestions = []
    for c in (match.get("top3") or [])[:3]:
        suggestions.append(SimpleNamespace(
            disease=c.get("disease") or "",
            name=c.get("name") or c.get("disease") or "",
            supporting=[_check(x) for x in (c.get("supporting") or [])],
            against=[_check(x) for x in (c.get("against") or [])],
        ))

    unlikely = []
    for s in suggestions[1:]:
        if s.against:
            unlikely.append((s.disease, s.name, s.against[0]))

    low_coverage = float(match.get("top1_coverage") or 0) < 0.5
    if low_coverage:
        suggestions, unlikely = [], []
    report = SimpleNamespace(
        findings=findings,
        sentences=sentences,
        suggestions=suggestions,
        unlikely=unlikely,
    )
    text = as_text(narrative(report, lang=lang, n_suggest=3, n_unlikely=3), with_refs=False)
    if low_coverage:
        text = text.replace(T[lang]["no_pattern"], LOW_COVERAGE.get(lang, LOW_COVERAGE["ca"]))
    return text
