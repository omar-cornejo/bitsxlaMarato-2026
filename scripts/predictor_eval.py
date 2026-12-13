"""Evaluation harness for the 10-disease pattern predictor (PUBLIC data only, never cases).

Runs the knowledge engine (`knowledge/classifier.py rank`) on every public labelled
subject and reports, per dataset and overall:

  - gate: share of subjects WITHOUT a suggestion (for healthy controls this must be ~100 %)
  - top-1 / top-3 for the subjects whose diagnosis is in the knowledge base
  - first-place share per knowledge-base disease among subjects that do NOT have it
    (the LAMA2 / LMNA / TK2 "too generic" weakness shows up here)

Data (all public; see REPRODUCIBILITY.md):
  myoguide  975 patients, expert Mercuri grades, 10 MDs (Zenodo 4104578, CC0)
  lin       Lin 2018 LMNA profiles, text table (docs/Información/lmna/CMJ-131-1472.pdf)
  feats     88 public T1 subjects with diagnosis (public_learning.py extract -> feats.json)

The Myo-Guide half split is deterministic (sorted id, alternating), so pattern
mining on one half can be validated on the other.

    .venv/bin/python scripts/predictor_eval.py myoguide --xlsx PATH [--half 1|2]
    .venv/bin/python scripts/predictor_eval.py lin --txt PATH
    .venv/bin/python scripts/predictor_eval.py feats --feats PATH
    .venv/bin/python scripts/predictor_eval.py all --xlsx PATH --txt PATH --feats PATH [--ranks-json PATH]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muscledecode import labels as L  # noqa: E402
from muscledecode.knowledge.classifier import rank  # noqa: E402
from muscledecode.knowledge.patterns import load_patterns  # noqa: E402

KB = sorted(load_patterns())
# public diagnosis -> knowledge-base key; anything else is an "other" disease (useful
# to measure how often each of the 10 patterns is picked for a patient without it)
MG_MAP = {"Dyst": "DMD", "Lamina": "LMNA"}
TTN_RELATED = {"TMD", "HMERF", "LGMDR10"}

# Myo-Guide column names (R/L stripped) -> muscle code (same mapping as pattern_space.py)
MG_COLS = {"Iliacus": "IL", "Glutei Maximum": "GMX", "Glutei Medius": "GMD", "Glutei Minor": "GMN",
           "Tensor fasciae latae": "TFL", "Adductor brevis": "AB", "Adductor longus": "AL",
           "Adductor major": "AM", "Rectus femoris": "RF", "Vastus lateralis": "VL",
           "Vastus intermedius": "VI", "Vastus medialis": "VM", "Sartorius": "SA",
           "Gracillis": "GR", "Semimembranosus": "SM", "Semitendinosus": "ST",
           "Biceps  long head": "BL", "Biceps short head": "BB", "Tibialis anterior": "TA",
           "Extensor digitorum": "EDL", "Peroneus longus": "PER", "Gastrocnemius medialis": "MG",
           "Gastrocnemius lateralis": "LG", "Gastrocnemius laterallis": "LG", "Soleus": "SOL",
           "Flexor digitorum": "FDL", "Tibialis Posterior": "TP", "FHL": "FHL"}

LIN_COLS = ["GMX", "RF", "VL", "VI", "VM", "SA", "AL", "AM", "GR", "SM", "ST", "BL", "BB"]


def _grade_measures(grades: dict[str, dict[str, float]]):
    """{code: {side: 0-4}} -> (measures, qc) for the engine (discrete path)."""
    from muscledecode.knowledge.from_grades import _Measure
    from muscledecode.qc.rules import QCResult

    measures, qc = {}, {}
    for m in L.ALL_MUSCLES:
        g = grades.get(m.code, {}).get(m.side)
        if g is None:
            qc[m] = QCResult(False, "not assessable")
        else:
            measures[m] = _Measure(int(round(g)))
            qc[m] = QCResult(True)
    return measures, qc


def _ff_measures(ff: dict[str, float]):
    """{code: fat fraction} (one side, as stored in feats.json) -> (measures, qc)."""
    from muscledecode.grade.fat import MuscleMeasure, grade_from_ff
    from muscledecode.qc.rules import QCResult

    measures, qc = {}, {}
    for m in L.ALL_MUSCLES:
        v = ff.get(m.code)
        if v is None:
            qc[m] = QCResult(False, "not visible")
        else:
            measures[m] = MuscleMeasure(m, 1, 1.0, 0.0, float(v), grade_from_ff(float(v)))
            qc[m] = QCResult(True)
    return measures, qc


def load_myoguide(path: str, half: int | None = None) -> list[dict]:
    """One record per patient: {id, true (KB key or None), group, measures, qc}."""
    import openpyxl

    rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True))
    hdr = [str(h).strip() for h in rows[0]]
    idx: list[tuple[int, str, str]] = []  # (col, code, side)
    for j, h in enumerate(hdr[1:], 1):
        base, side = h[:-1].strip(), h[-1].strip()
        if base in MG_COLS and side in ("R", "L"):
            idx.append((j, MG_COLS[base], side))
    recs = []
    for r in rows[1:]:
        pid = str(r[0]).strip()
        g: dict[str, dict[str, float]] = {}
        for j, c, s in idx:
            if r[j] is not None:
                g.setdefault(c, {})[s] = float(r[j])
        if len(g) < 10:
            continue
        dx = re.sub(r"\d+$", "", pid).strip()
        recs.append({"id": pid, "true": MG_MAP.get(dx), "group": MG_MAP.get(dx, "other"),
                     **dict(zip(("measures", "qc"), _grade_measures(g)))})
    if half is not None:
        recs = [r for i, r in enumerate(sorted(recs, key=lambda r: r["id"])) if i % 2 == half - 1]
    return recs


def load_lin(path: str) -> list[dict]:
    """Lin 2018 paediatric LMNA profiles; 'n/age years' -> age in years."""
    recs = []
    for i, line in enumerate(open(path, errors="ignore"), 1):
        m = re.match(r"\s*\d+/([\d.]+) years\s+(EDMD|LGMD|CMD)\s+((?:\d\s+){13})", line)
        if not m:
            continue
        g = {c: {"R": float(v)} for c, v in zip(LIN_COLS, m.group(3).split())}  # one side, per patient
        recs.append({"id": f"lin{i:02d}", "true": "LMNA", "group": "LMNA", "age": float(m.group(1)),
                     **dict(zip(("measures", "qc"), _grade_measures(g)))})
    return recs


def load_feats(path: str, meta: str | None = None) -> list[dict]:
    feats = json.load(open(path))
    ages = {}
    if meta:
        import csv

        ages = {r["MRI sample"]: r.get("Age", "") for r in csv.DictReader(open(meta, encoding="utf-8-sig"))}
    recs = []
    for cid in sorted(feats):
        f = feats[cid]
        ff = f.get("ff", {})
        if len(ff) < 6:
            continue
        ph = f["phenotype"]
        if ph in TTN_RELATED:
            dx, group = "TTN", "TTN"
        elif ph == "Control":
            dx, group = None, "Control"
        else:
            dx, group = None, "other"
        age = None
        raw = str(ages.get(cid, "")).strip()
        if "-" in raw:  # metadata gives ranges like "20-30": use the midpoint
            parts = [float(x) for x in raw.split("-") if x]
            if parts:
                age = sum(parts) / len(parts)
        else:
            m = re.search(r"\d+(?:\.\d+)?", raw)  # also handles ">60"
            age = float(m.group()) if m else None
        recs.append({"id": cid, "true": dx, "group": group, "age": age,
                     **dict(zip(("measures", "qc"), _ff_measures(ff)))})
    return recs


def report(recs: list[dict], title: str) -> tuple[str, list[dict]]:
    lines = [f"== {title} ({len(recs)} subjects) =="]
    groups: dict[str, list[dict]] = {}
    for r in recs:
        groups.setdefault(r["group"], []).append(r)
    per: list[dict] = []
    first = {d: [] for d in KB}  # per KB disease: ids of subjects WITHOUT it ranked 1st
    n_gate = 0
    for r in recs:
        cands, note = rank(r["measures"], r["qc"], age=r.get("age"))
        top = [c.disease for c in cands]
        per.append({"id": r["id"], "group": r["group"], "true": r["true"], "top3": top[:3],
                    "abstained": note is not None})
        if note is not None:
            n_gate += 1
        else:
            for i, d in enumerate(top):
                if i == 0:
                    first.setdefault(d, [])
            d0 = top[0] if top else None
            if r["true"] != d0:
                first[d0].append(r["id"])
    for gname in ("Control", "DMD", "LMNA", "TTN") + tuple(sorted(set(groups) - {"Control", "DMD", "LMNA", "TTN"})):
        if gname not in groups:
            continue
        sub = groups[gname]
        abst = sum(p["abstained"] for p in per if p["group"] == gname)
        lab = [p for p in per if p["group"] == gname and p["true"]]
        lab_ans = [p for p in lab if not p["abstained"]]
        line = f"  {gname:8s} n={len(sub):3d}  no suggestion {abst}/{len(sub)}"
        if lab:
            t1 = np.mean([p["top3"][:1] == [p["true"]] for p in lab])
            t3 = np.mean([p["true"] in p["top3"] for p in lab])
            line += f"  top-1 {t1:.0%}  top-3 {t3:.0%}"
            if lab_ans:
                t1a = np.mean([p["top3"][:1] == [p["true"]] for p in lab_ans])
                t3a = np.mean([p["true"] in p["top3"] for p in lab_ans])
                line += f"  | answered: top-1 {t1a:.0%}  top-3 {t3a:.0%}"
        lines.append(line)
    lines.append("  first-place share per KB disease among subjects WITHOUT it (false-positive indicator):")
    for d in KB:
        without = [r for r in recs if r["true"] != d]
        fp = len(first.get(d, [])) / max(len(without), 1)
        lines.append(f"    {d:6s} {fp:5.1%}  ({len(first.get(d, []))}/{len(without)})")
    return "\n".join(lines), per


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_myo = sub.add_parser("myoguide")
    p_myo.add_argument("--xlsx", required=True)
    p_myo.add_argument("--half", type=int, choices=(1, 2))
    sub.add_parser("lin").add_argument("--txt", required=True)
    p_feats = sub.add_parser("feats")
    p_feats.add_argument("--feats", required=True)
    p_feats.add_argument("--meta")
    p_all = sub.add_parser("all")
    p_all.add_argument("--xlsx", required=True)
    p_all.add_argument("--txt", required=True)
    p_all.add_argument("--feats", required=True)
    p_all.add_argument("--meta")
    p_all.add_argument("--half", type=int, choices=(1, 2))
    p_all.add_argument("--ranks-json")
    a = ap.parse_args()

    parts = []
    if a.cmd in ("myoguide", "all"):
        parts.append(report(load_myoguide(a.xlsx, a.half), f"Myo-Guide{f' half {a.half}' if a.half else ''} (adults, age unknown)"))
    if a.cmd in ("lin", "all"):
        parts.append(report(load_lin(a.txt), "Lin 2018 (paediatric LMNA)"))
    if a.cmd in ("feats", "all"):
        parts.append(report(load_feats(a.feats, getattr(a, "meta", None)), "88 public T1 subjects (fat fraction)"))
    out = "\n\n".join(p for p, _ in parts)
    print(out)
    if getattr(a, "ranks_json", None):
        json.dump([p for _, per in parts for p in per], open(a.ranks_json, "w"), indent=1)
        print(f"\nper-subject ranks -> {getattr(a, 'ranks_json')} (public data only)")


if __name__ == "__main__":
    main()
