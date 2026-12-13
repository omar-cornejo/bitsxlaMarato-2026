"""Calibrate the T1 pseudo fat fraction against Dixon proton-density fat fraction (PUBLIC data only).

HuashanMyo (github.com/Hirriririir/Multimodal-Multiethnic-Thigh-Muscle-MRI-analysis): T1, IDEAL fat and
water images of the same patient on the same grid, with manual labels of 11 thigh muscles.
Reference: Dixon FF = F / (F + W) per muscle. Ours: muscledecode.grade.fat on the T1 image.

Settings: (a) manual masks for both (tests the grading method only), (b) our MuscleMap
segmentation for ours (tests the whole pipeline), (c) the masks written by MuscleMap's own
`mm_segment` (<T1 name>_dseg.nii.gz, e.g. from scripts/marenostrum/segment_musclemap.slurm with
IN_DIR=<HuashanMyo dir>/T1). Reports R^2 of the calibrated line (= Pearson r^2), R^2 without
calibration (identity line), R^2 within patient (patient means removed: only differences between
muscles of the same patient, what the pattern rules use), bias, MAE, within-patient ranking and,
for (b) and (c), the Dice against the manual labels.

    .venv/bin/python scripts/calibrate_dixon.py <HuashanMyo dir> [--cases 61] [--slices 3] [--seg] [--dseg OUT_DIR]
"""
from __future__ import annotations

import argparse
import glob
import os

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy import stats

from muscledecode import labels as L
from muscledecode.grade import fat

MAP = {1: "SA", 2: "RF", 3: "VL", 4: "VI", 5: "VM", 6: "AM", 7: "GR", 8: "BL", 9: "ST", 10: "SM", 11: "BB"}

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--cases", type=int, default=61)
ap.add_argument("--slices", type=int, default=3)
ap.add_argument("--seg", action="store_true", help="also use our MuscleMap segmentation (slower)")
ap.add_argument("--dseg", help="also use the mm_segment results (*_dseg.nii.gz) found under this folder")
a = ap.parse_args()
seg = None
if a.seg:
    from muscledecode.segment.musclemap import MuscleMapSegmenter
    seg = MuscleMapSegmenter()


def sided(M):
    """Manual labels (no side) -> our label ids, side by image half (DICOM-like: patient right = image left)."""
    out = np.zeros_like(M)
    cols = np.arange(M.shape[1])[None, :]
    for k, c in MAP.items():
        out[(M == k) & (cols < M.shape[1] // 2)] = L.label_of(c, "R")
        out[(M == k) & (cols >= M.shape[1] // 2)] = L.label_of(c, "L")
    return out


def from_dseg(D):
    """mm_segment label ids (e.g. 7182) -> manual label ids 1-11 (side dropped, then set by sided())."""
    out = np.zeros(D.shape, int)
    for k, c in MAP.items():
        out[D // 10 == L.MUSCLEMAP_IDS[c]] = k
    return out


def dice(a, b):
    return 2 * np.sum(a & b) / max(a.sum() + b.sum(), 1)


KIND = {"manual": "manual masks: grading method only", "ours": "our segmentation: whole pipeline",
        "musclemap": "mm_segment results (_dseg.nii.gz): MuscleMap CLI"}
res = {k: [] for k in KIND}
rank_corr = {k: [] for k in KIND}
dices = {k: [] for k in KIND}
no_dseg = 0
for f in sorted(glob.glob(os.path.join(a.root, "T1", "*.nii.gz")))[: a.cases]:
    cid = os.path.basename(f)[:9]
    fat_p, wat_p = glob.glob(os.path.join(a.root, "Fat", cid + "*")), glob.glob(os.path.join(a.root, "Water", cid + "*"))
    lab_p = os.path.join(a.root, "Label", cid + ".nii.gz")
    if not fat_p or not wat_p or not os.path.exists(lab_p):
        continue
    t1i = nib.load(f)
    t1, F, W, M = (np.asanyarray(nib.load(x).dataobj).astype(np.float32) for x in (f, fat_p[0], wat_p[0], lab_p))
    if not (t1.shape == F.shape == W.shape == M.shape):
        continue
    z = t1i.header.get_zooms(); sp = (float(z[1]), float(z[0]))
    D = None
    if a.dseg:
        dseg_p = glob.glob(os.path.join(a.dseg, "**", cid + "*_dseg.nii.gz"), recursive=True)
        D = np.asanyarray(nib.load(dseg_p[0]).dataobj).astype(int) if dseg_p else None
        if D is None or D.shape != t1.shape:
            no_dseg += 1
            D = None
    ks = np.where(M.reshape(-1, M.shape[2]).any(0))[0]
    ks = ks[np.linspace(len(ks) * 0.3, len(ks) * 0.7, min(a.slices, len(ks))).astype(int)] if len(ks) else ks
    per = {k: {} for k in KIND}
    for k in ks:
        T, Fz, Wz = t1[:, :, k].T, F[:, :, k].T, W[:, :, k].T
        lab = sided(M[:, :, k].T.astype(int))
        pdff = Fz / np.maximum(Fz + Wz, 1e-6)
        masks = {"manual": lab}
        if seg is not None:
            masks["ours"], _ = seg.predict(T, sp, (1, 0, 0, 0, 1, 0))
        if D is not None:
            masks["musclemap"] = sided(from_dseg(D[:, :, k].T))
        for kind, mk in masks.items():
            if kind != "manual":
                dices[kind] += [dice(mk == m.label, lab == m.label) for m in L.ALL_MUSCLES
                                if m.code in MAP.values() and (lab == m.label).any()]
            ms = fat.measure(T, mk, sp)
            for m, me in ms.items():
                ref_mask = ndi.binary_erosion(lab == m.label)  # Dixon reference always on the manual mask
                if ref_mask.sum() < 30 or m.code not in MAP.values():
                    continue
                per[kind].setdefault(m, []).append((me.fat_fraction, float(np.mean(pdff[ref_mask]))))
    for kind in per:
        if per[kind]:
            pairs = [(np.median([x for x, _ in v]), np.median([y for _, y in v])) for v in per[kind].values()]
            res[kind] += [(x, y, cid) for x, y in pairs]
            if len(pairs) >= 6:
                rank_corr[kind].append(stats.spearmanr([x for x, _ in pairs], [y for _, y in pairs]).correlation)

for kind, pairs in res.items():
    if not pairs:
        continue
    x, y = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    pid = np.array([p[2] for p in pairs])
    slope, icpt = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (slope * x + icpt)) ** 2) / np.sum((y - y.mean()) ** 2)
    # (1) uncalibrated agreement: how well ours matches Dixon as is (identity line y = x)
    r2_id = 1 - np.sum((y - x) ** 2) / np.sum((y - y.mean()) ** 2)
    # (2) within-patient: remove each patient's mean, so only differences between muscles of the
    #     same patient count (what the pattern rules use)
    xc, yc = x.copy(), y.copy()
    for q in set(pid):
        xc[pid == q] -= x[pid == q].mean(); yc[pid == q] -= y[pid == q].mean()
    s_w, _ = np.polyfit(xc, yc, 1)
    r2_w = 1 - np.sum((yc - s_w * xc) ** 2) / np.sum(yc ** 2)
    r2_w_id = 1 - np.sum((yc - xc) ** 2) / np.sum(yc ** 2)
    print(f"\n[{KIND[kind]}]  {len(pairs)} muscles from {len(rank_corr[kind])} patients")
    if dices[kind]:
        d = np.array(dices[kind])
        print(f"  Dice vs manual labels (muscle-slices): median {np.median(d):.2f} "
              f"[p25 {np.percentile(d, 25):.2f} - p75 {np.percentile(d, 75):.2f}], Dice >= 0.5 in {np.mean(d >= 0.5):.0%}")
    print(f"  T1 pseudo-FF vs Dixon PDFF: R^2 {r2:.2f}, Pearson {stats.pearsonr(x, y)[0]:.2f}, "
          f"Spearman {stats.spearmanr(x, y).correlation:.2f}")
    print(f"  calibration: PDFF ~ {slope:.2f} x ours + {icpt:.3f}; mean bias (ours - PDFF) {np.mean(x - y):+.3f}, "
          f"MAE {np.mean(np.abs(x - y)):.3f}")
    print(f"  R^2 uncalibrated (identity y = x): {r2_id:.2f}")
    print(f"  R^2 within patient (patient means removed): {r2_w:.2f} with fitted slope {s_w:.2f}; "
          f"{r2_w_id:.2f} uncalibrated")
    rc = np.array(rank_corr[kind])
    print(f"  within-patient muscle ranking vs Dixon (Spearman): median {np.median(rc):.2f} "
          f"[p25 {np.percentile(rc, 25):.2f} - p75 {np.percentile(rc, 75):.2f}]")
if a.dseg and no_dseg:
    print(f"\n{no_dseg} patients without a usable _dseg.nii.gz (missing or not on the T1 grid): left out of mm_segment")
