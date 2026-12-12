"""Adaptador entre el caso del visualizer y el informe HTML de held-out."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLEA = ROOT / "scratch" / "tableA"
for p in (str(ROOT), str(TABLEA)):
    if p not in sys.path:
        sys.path.insert(0, p)

from muscledecode import labels as L  # noqa: E402
from heldout_report import render_report  # noqa: E402


def _missing(rows, codes):
    present = {
        r.get("code") or r.get("muscle")
        for r in rows
        if r.get("assessable") or r.get("status") == "ok"
    }
    return sorted(set(codes) - present)


def build_payload(entry: dict, source: str = "hybrid") -> dict:
    case = entry.get("case") or {}
    part = (case.get("sources") or {}).get(source)
    if part is None:
        raise ValueError(f"source {source!r} not available")

    rows = part.get("rows") or []
    assessed = sum(1 for r in rows if r.get("assessable") or r.get("status") == "ok")
    coverage = {}
    for region, codes in L.REGIONS.items():
        cov = (part.get("coverage") or {}).get(region) or {}
        coverage[region] = {
            "assessed": int(cov.get("assessed", 0)),
            "total": int(cov.get("total", len(codes) * 2)),
            "missing": _missing(rows, codes),
        }

    result = {
        "case_id": case.get("label") or entry.get("id") or entry.get("key") or "—",
        "case_key": None,
        "group": "unknown",
        "sequence": part.get("sequence") or "T1",
        "rows": rows,
        "coverage": coverage,
        "quality": part.get("quality") or ("ok" if assessed >= 10 else "low_coverage"),
        "n_assessed": assessed,
        "regions": part.get("regions") or {},
        "warnings": list(part.get("warnings") or []) + list(case.get("notes") or []),
        "_res": None,
    }

    return {
        "result": result,
        "match": part.get("table_b") or {},
        "nearest": [],
        "normality": part.get("normality") or {},
        "filename": f"{result['case_id']}.html",
    }


def render_case_report(entry: dict, source: str = "hybrid", lang: str = "ca") -> str:
    return render_report(build_payload(entry, source), public=True, lang=lang)
