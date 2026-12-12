"""Learning experiments on PUBLIC thigh MRI with known diagnosis (never case data).

Data: github.com/Hirriririir/Multimodal-Multiethnic-Thigh-Muscle-MRI-analysis
(release 1.0 HuashanMyo.zip + Folkhalsan.zip, MRI_metadata.csv with the phenotype
of every MRI). Only T1 images are used, like the hackathon cases.

    # 1) features: segmentation (MuscleMap, in memory) + fat fraction per muscle
    .venv/bin/python scripts/public_learning.py extract --data DIR --meta MRI_metadata.csv --out feats.json
    # 2) experiments: leave-one-patient-out
    .venv/bin/python scripts/public_learning.py evaluate --feats feats.json

Features of public subjects may be stored (public data); hackathon case data never is.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

from muscledecode import labels as L

TTN_RELATED = {"TMD", "HMERF", "LGMDR10"}  # all caused by TTN variants
MIN_CLASS = 5


def to_dicom_like(path):
    """NIfTI -> list of (pixels rows=P cols=L, spacing) axial slices, any stored orientation."""
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(path))  # RAS+
    vol = np.asanyarray(img.dataobj).astype(np.float32)
    z = img.header.get_zooms()
    return vol, (float(z[1]), float(z[0])), lambda k: vol[::-1, ::-1, k].T.copy()


def extract(a):
    from muscledecode.grade import fat
    from muscledecode.qc import rules
    from muscledecode.segment.musclemap import MuscleMapSegmenter

    meta = {r["MRI sample"]: r for r in csv.DictReader(open(a.meta, encoding="utf-8-sig"))}
    t1 = {os.path.basename(p)[:9]: p for p in glob.glob(os.path.join(a.data, "**", "T1", "*.nii.gz"), recursive=True)}
    feats = json.load(open(a.out)) if os.path.exists(a.out) else {}
    seg = MuscleMapSegmenter()
    todo = [c for c in sorted(t1) if c in meta and c not in feats]
    print(f"{len(t1)} T1 volumes, {len(todo)} to process")
    for n, cid in enumerate(todo, 1):
        vol, sp, get = to_dicom_like(t1[cid])
        nz = vol.shape[2]
        ks = np.unique(np.linspace(nz * 0.3, nz * 0.7, a.slices).round().astype(int))
        ffs, rel = defaultdict(list), defaultdict(list)
        n_vis = []
        for k in ks:
            img = get(int(k))
            lab, conf = seg.predict(img, sp, (1, 0, 0, 0, 1, 0))
            ms = fat.measure(img, lab, sp)
            n_vis.append(len({m.code for m in ms}))
            region_area = defaultdict(float)
            for m, me in ms.items():
                region_area[L.REGION[m.code]] += me.area_mm2
            ok = {m for m in ms if rules.check_muscle(m, img, lab, sp, conf).assessable}
            per_code = defaultdict(list)
            for m in ok:
                ffs[m.code].append(ms[m].fat_fraction)
                per_code[m.code].append(ms[m].area_mm2 / max(region_area[L.REGION[m.code]], 1e-6))
            for c, v in per_code.items():
                rel[c].append(float(np.sum(v)))  # both sides over both sides' region total
        feats[cid] = {"phenotype": meta[cid]["Phenotype"], "dataset": meta[cid]["﻿Dataset"]
                      if "﻿Dataset" in meta[cid] else meta[cid].get("Dataset"),
                      "ff": {c: float(np.median(v)) for c, v in ffs.items()},
                      "rel_area": {c: float(np.median(v)) for c, v in rel.items()}, "visible": n_vis}
        json.dump(feats, open(a.out, "w"))
        print(f"[{n}/{len(todo)}] {cid} {meta[cid]['Phenotype']}: {len(ffs)} muscles")


def normative_area(a):
    """Normal share of each thigh muscle in its region (public healthy controls) -> JSON."""
    feats = json.load(open(a.feats))
    ctrl = [f for f in feats.values() if f["phenotype"] == "Control" and len(f.get("rel_area", {})) >= 6]
    out = {}
    for c in L.THIGH_CODES:
        v = [f["rel_area"][c] for f in ctrl if c in f["rel_area"]]
        if len(v) >= 5:
            out[c] = {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                      "p90": float(np.percentile(v, 90)), "n": len(v)}
    doc = {"rel_area": out, "n_controls": len(ctrl),
           "definition": "muscle cross-sectional area / total muscle area of the thigh (both sides), mid-thigh slices",
           "source": "public healthy controls (adults), T1, github.com/Hirriririir/Multimodal-Multiethnic-Thigh-Muscle-MRI-analysis"}
    json.dump(doc, open(a.out, "w"), indent=1)
    print(f"{len(ctrl)} controls ->", {c: round(v["median"], 3) for c, v in out.items()})


def matrix(feats, codes, with_area=False):
    X, y, ids = [], [], []
    for cid, f in sorted(feats.items()):
        ph = f["phenotype"]
        g = "TTN-related" if ph in TTN_RELATED else ph
        ff = f["ff"]
        if len(ff) < 6:
            continue
        med = float(np.median(list(ff.values())))
        rel = [ff.get(c, med) - med for c in codes]  # within-patient relative profile
        miss = [0.0 if c in ff else 1.0 for c in codes]
        row = rel + miss + [med, float(np.max(list(ff.values())))]
        if with_area:
            ra = f.get("rel_area", {})
            row += [ra.get(c, 0.0) for c in codes]
        X.append(row)
        y.append(g)
        ids.append(cid)
    return np.array(X), np.array(y), ids


def evaluate(a):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneOut
    from sklearn.neighbors import NearestCentroid
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = json.load(open(a.feats))
    codes = L.THIGH_CODES
    X, y, ids = matrix(feats, codes, with_area=a.area)
    print("features:", "fat fraction profile + relative areas" if a.area else "fat fraction profile")
    keep = np.isin(y, [k for k, v in Counter(y).items() if v >= MIN_CLASS])
    X, y = X[keep], y[keep]
    classes = sorted(set(y))
    print(f"subjects {len(y)}: {dict(Counter(y))}")
    models = {
        "majority class": None,
        "nearest centroid": make_pipeline(StandardScaler(), NearestCentroid()),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000,
                                                                                  class_weight="balanced")),
        "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                                random_state=0),
    }
    print("\nLeave-one-patient-out (model trained without the test patient each time):")
    for name, model in models.items():
        pred, top2 = [], []
        for tr, te in LeaveOneOut().split(X):
            if model is None:
                p = Counter(y[tr]).most_common(1)[0][0]; pred.append(p); top2.append(p == y[te][0]); continue
            model.fit(X[tr], y[tr])
            p = model.predict(X[te])[0]
            pred.append(p)
            if hasattr(model, "predict_proba"):
                pr = model.predict_proba(X[te])[0]
                top2.append(y[te][0] in model.classes_[np.argsort(-pr)[:2]])
            else:
                top2.append(p == y[te][0])
        pred = np.array(pred)
        bal = np.mean([np.mean(pred[y == c] == c) for c in classes])
        print(f"  {name:22s} accuracy {np.mean(pred == y):.0%}   balanced {bal:.0%}   top-2 {np.mean(top2):.0%}")
        if name == "random forest":
            print("    confusion (rows true, cols predicted):", classes)
            for c in classes:
                print(f"    {c:12s}", [int(np.sum((y == c) & (pred == d))) for d in classes])

    # knowledge-based engine on the same subjects (no training at all)
    from muscledecode.grade.fat import MuscleMeasure, grade_from_ff
    from muscledecode.knowledge.classifier import rank
    from muscledecode.qc.rules import QCResult

    print("\nKnowledge-based engine (rules from the literature, no training):")
    gate_ctrl, gate_dis, ttn_rank, other_rank = [], [], [], []
    for cid, f in sorted(feats.items()):
        ff = f["ff"]
        if len(ff) < 6:
            continue
        measures, qc = {}, {}
        for m in L.ALL_MUSCLES:
            if m.code in ff and m.side == "R":
                measures[m] = MuscleMeasure(m, 1, 1.0, 0.0, ff[m.code], grade_from_ff(ff[m.code]))
                qc[m] = QCResult(True)
            else:
                qc[m] = QCResult(False, "n/a")
        cands, note = rank(measures, qc)
        none = not cands
        ph = f["phenotype"]
        (gate_ctrl if ph == "Control" else gate_dis).append(none)
        if cands and ph != "Control":
            r = [c.disease for c in cands].index("TTN") + 1
            (ttn_rank if ph in TTN_RELATED else other_rank).append(r)
    print(f"  controls with no suggestion (specificity of the 'no pattern' gate): {np.mean(gate_ctrl):.0%} of {len(gate_ctrl)}")
    print(f"  patients with no suggestion (missed by the gate):                  {np.mean(gate_dis):.0%} of {len(gate_dis)}")
    if ttn_rank and other_rank:
        print(f"  rank of TTN among 10 patterns: TTN-related patients median {np.median(ttn_rank):.0f} "
              f"(top-3 in {np.mean(np.array(ttn_rank) <= 3):.0%} of {len(ttn_rank)}), other diseases median "
              f"{np.median(other_rank):.0f} (top-3 in {np.mean(np.array(other_rank) <= 3):.0%} of {len(other_rank)})")


def _engine_run(ff_adj: dict):
    """Rank patterns for one subject from (already baseline-adjusted) thigh fat fractions."""
    from muscledecode.grade.fat import MuscleMeasure, grade_from_ff
    from muscledecode.knowledge.classifier import rank
    from muscledecode.qc.rules import QCResult

    measures, qc = {}, {}
    for m in L.ALL_MUSCLES:
        if m.code in ff_adj and m.side == "R":
            measures[m] = MuscleMeasure(m, 1, 1.0, 0.0, ff_adj[m.code], grade_from_ff(max(ff_adj[m.code], 0)))
            qc[m] = QCResult(True)
        else:
            qc[m] = QCResult(False, "n/a")
    return rank(measures, qc)


def baseline(feats, exclude=None):
    ctrl = [f["ff"] for cid, f in feats.items() if f["phenotype"] == "Control" and cid != exclude and len(f["ff"]) >= 6]
    return {c: float(np.median([f[c] for f in ctrl if c in f])) for c in L.THIGH_CODES
            if sum(c in f for f in ctrl) >= 5}


def tune(a):
    """Grid over the engine's generic parameters, judged on public subjects only.

    Objective = gate balanced accuracy (controls -> no suggestion, patients ->
    suggestion) + TTN discrimination (TTN in top-3 for TTN-related patients
    minus TTN in top-3 for other patients). The healthy baseline is recomputed
    leaving the tested subject out.
    """
    import itertools

    from muscledecode.knowledge import classifier as C

    feats = {k: v for k, v in json.load(open(a.feats)).items() if len(v["ff"]) >= 6}
    base_all = baseline(feats)
    loo_base = {cid: (baseline(feats, cid) if f["phenotype"] == "Control" else base_all) for cid, f in feats.items()}
    rows = []
    grid = itertools.product([0.10, 0.15, 0.20, 0.25], [0.04, 0.06, 0.08, 0.12], [1.0, 3.0, 6.0], [False, True])
    for gate, diff, prior, norm in grid:
        C.LOW_INVOLVEMENT_MAX_FF, C.MIN_FF_DIFF, C.EVIDENCE_PRIOR = gate, diff, prior
        ctrl_none, dis_some, ttn_top3, oth_top3 = [], [], [], []
        for cid, f in feats.items():
            b = loo_base[cid] if norm else {}
            adj = {c: v - b.get(c, 0.0) for c, v in f["ff"].items()}
            cands, _ = _engine_run(adj)
            ph = f["phenotype"]
            if ph == "Control":
                ctrl_none.append(not cands)
            else:
                dis_some.append(bool(cands))
                top3 = [c.disease for c in cands[:3]]
                (ttn_top3 if ph in TTN_RELATED else oth_top3).append("TTN" in top3)
        gate_bal = (np.mean(ctrl_none) + np.mean(dis_some)) / 2
        ttn_gain = np.mean(ttn_top3) - np.mean(oth_top3)
        rows.append((gate_bal + ttn_gain, gate, diff, prior, norm, np.mean(ctrl_none), np.mean(dis_some),
                     np.mean(ttn_top3), np.mean(oth_top3)))
    rows.sort(key=lambda r: -r[0])
    print("score | gate diff prior normative | controls_no_sugg patients_sugg | TTN_top3(TTN pts) TTN_top3(others)")
    for r in rows[:10]:
        print(f"{r[0]:.2f} | {r[1]:.2f} {r[2]:.2f} {r[3]:.0f} {str(r[4]):5s} | {r[5]:.0%} {r[6]:.0%} | {r[7]:.0%} {r[8]:.0%}")
    cur = [r for r in rows if (r[1], r[2], r[3], r[4]) == (0.20, 0.08, 3.0, False)][0]
    print(f"current defaults: {cur[0]:.2f} | controls {cur[5]:.0%} patients {cur[6]:.0%} | TTN {cur[7]:.0%} vs {cur[8]:.0%}")
    if a.write_normative:
        out = {"median_ff": base_all, "n_controls": sum(f["phenotype"] == "Control" for f in feats.values()),
               "source": "public healthy controls, T1, github.com/Hirriririir/Multimodal-Multiethnic-Thigh-Muscle-MRI-analysis",
               "note": "apparent fat fraction of each thigh muscle in healthy people with this pipeline"}
        json.dump(out, open(a.write_normative, "w"), indent=1)
        print("normative baseline written to", a.write_normative, out["median_ff"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--data", required=True); e.add_argument("--meta", required=True)
    e.add_argument("--out", required=True); e.add_argument("--slices", type=int, default=6)
    v = sub.add_parser("evaluate"); v.add_argument("--feats", required=True); v.add_argument("--area", action="store_true")
    na = sub.add_parser("normative-area"); na.add_argument("--feats", required=True); na.add_argument("--out", required=True)
    t = sub.add_parser("tune"); t.add_argument("--feats", required=True); t.add_argument("--write-normative")
    a = ap.parse_args()
    {"extract": extract, "evaluate": evaluate, "tune": tune, "normative-area": normative_area}[a.cmd](a)
