"""Run the pattern matcher on Mercuri grades typed by an expert (no images).

CSV, one row per case, wide format:

    case,diagnosis,RF_R,RF_L,VL_R,VL_L,...,AB_R,AB_L

- `case`: any local identifier (only shown on screen, never needed elsewhere)
- `age` (optional): age in years; profiles with a paediatric variant use it
  (knowledge/classifier.py). Leave empty if unknown.
- `diagnosis` (optional): one of the knowledge-base keys (DMD, COL6, ...) to
  compute agreement; leave empty if unknown
- one column per muscle and side, integer Mercuri 0-4; empty or NA =
  not assessable / not visible. Missing columns are treated as NA.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np

from muscledecode import labels as L
from muscledecode.knowledge.classifier import rank
from muscledecode.knowledge.patterns import load_patterns
from muscledecode.qc.rules import QCResult

NA = {"", "na", "n/a", "nan", "-", "unable", "unable to assess"}


@dataclass
class _Measure:  # minimal stand-in for grade.fat.MuscleMeasure (expert grade only)
    grade: int
    distribution: str = "diffuse"
    fat_fraction: float | None = None
    n_pixels: int = 0
    area_mm2: float = 0.0
    mean_intensity: float = 0.0
    ff_rim: float = float("nan")
    ff_core: float = float("nan")


def columns() -> list[str]:
    return [f"{c}_{s}" for c in L.CODES for s in L.SIDES]


def _age(row: dict) -> float | None:
    raw = (row.get("age") or "").strip()
    return float(raw) if raw else None


def _parse(row: dict) -> tuple[dict, dict]:
    measures, qc = {}, {}
    for m in L.ALL_MUSCLES:
        raw = (row.get(f"{m.code}_{m.side}") or "").strip().lower()
        if raw in NA:
            qc[m] = QCResult(False, "not assessable")
            continue
        g = int(float(raw))
        if not 0 <= g <= 4:
            raise ValueError(f"grade out of range 0-4 for {m.code}_{m.side}: {raw}")
        measures[m] = _Measure(g)
        qc[m] = QCResult(True)
    return measures, qc


def classify_csv(path: str, show_cases: bool = True, explain: str | None = None) -> str:
    known = set(load_patterns())
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out, labelled = [], []
    for i, row in enumerate(rows, 1):
        case = row.get("case") or f"row {i}"
        measures, qc = _parse(row)
        cands, note = rank(measures, qc, age=_age(row))
        dx = (row.get("diagnosis") or "").strip().upper() or None
        top = [c.disease for c in cands[:3]]
        if dx:
            labelled.append((dx, top))
        if explain and show_cases:
            from muscledecode.report.narrative import as_text, narrative
            from muscledecode.report.structured import build_report

            rep = build_report(measures, qc, 0, {"grades": "expert"}, [], cands, note)
            out.append(f"\n--- {case}" + (f" (known: {dx})" if dx else ""))
            out.append(as_text(narrative(rep, explain)))
            continue
        if show_cases:
            out.append(f"\n--- {case}" + (f" (known: {dx})" if dx else ""))
            if note:
                out.append(f"    {note}")
            for c in cands[:3]:
                out.append(f"    {c.disease:6} match {c.score:+.2f}  coverage {c.coverage:.0%}  — {c.name}")
                for chk in [x for x in c.checks if x.result > 0 and x.kind == "key"][:3]:
                    out.append(f"           + {chk.text}")
                for chk in [x for x in c.checks if x.result < 0][:2]:
                    out.append(f"           - {chk.text}")
    if labelled:
        D = sorted(known)
        in_kb = [(d, t) for d, t in labelled if d in known]
        other = len(labelled) - len(in_kb)
        out.append("\n== Aggregate agreement with the known diagnosis ==")
        out.append(f"cases with a diagnosis: {len(labelled)}  (in the knowledge base: {len(in_kb)}, other: {other})")
        if in_kb:
            t1 = np.mean([t[:1] == [d] for d, t in in_kb])
            t3 = np.mean([d in t for d, t in in_kb])
            out.append(f"top-1: {t1:.0%}   top-3: {t3:.0%}")
            out.append("per disease (n, top-1, top-3):")
            for d in D:
                sub = [(x, t) for x, t in in_kb if x == d]
                if sub:
                    out.append(f"    {d:6} n={len(sub):3d}  top1={np.mean([t[:1] == [d] for _, t in sub]):.0%}"
                               f"  top3={np.mean([d in t for _, t in sub]):.0%}")
    return "\n".join(out)
