"""Validate segmentation and grading robustness on a PUBLIC labelled thigh T1 dataset.

Development tool for public data only (e.g. the Folkhälsan subset of
github.com/Hirriririir/Multimodal-Multiethnic-Thigh-Muscle-MRI-analysis:
T1/THIGH_xxx_0000.nii.gz + Label/THIGH_xxx.nii.gz, labels 1-11, no side).

1. Dice per muscle of the in-memory MuscleMap segmentation vs manual labels
   (label id -> muscle found by majority overlap, sides merged).
2. Robustness: the same slices after rotation, noise, lower resolution,
   intensity gamma and bias field; reports Dice and the change in fat
   fraction per muscle relative to the original slice.

    .venv/bin/python scripts/validate_public_thigh.py DATASET_DIR [--cases 27] [--slices 4]
"""
from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from muscledecode import labels as L
from muscledecode.grade import fat
from muscledecode.segment.musclemap import MuscleMapSegmenter

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--cases", type=int, default=27)
ap.add_argument("--slices", type=int, default=4)
ap.add_argument("--robust-cases", type=int, default=8)
a = ap.parse_args()

seg = MuscleMapSegmenter()
rng = np.random.default_rng(0)
cases = sorted(glob.glob(os.path.join(a.root, "T1", "*_0000.nii.gz")))[: a.cases]


def code_map(labels: np.ndarray) -> np.ndarray:
    """Our label map -> muscle code index (0 = none), sides merged."""
    out = np.zeros_like(labels)
    for m in L.ALL_MUSCLES:
        out[labels == m.label] = L.CODES.index(m.code) + 1
    return out


def load(case):
    cid = os.path.basename(case)[:9]
    img = nib.load(case)
    assert nib.aff2axcodes(img.affine)[:2] == ("L", "P")
    vol = np.asanyarray(img.dataobj).astype(np.float32)
    lab = np.asanyarray(nib.load(os.path.join(a.root, "Label", f"{cid}.nii.gz")).dataobj).astype(int)
    z = img.header.get_zooms()
    ks = np.where(lab.reshape(-1, lab.shape[2]).any(0))[0]
    ks = ks[np.linspace(len(ks) * 0.25, len(ks) * 0.75, min(a.slices, len(ks))).astype(int)] if len(ks) else ks
    for k in ks:  # DICOM-like orientation: rows = P, cols = L
        yield cid, vol[:, :, k].T.copy(), lab[:, :, k].T.copy(), (float(z[1]), float(z[0]))


# --- 1. segmentation vs manual labels -------------------------------------
overlap = np.zeros((12, len(L.CODES) + 1))
store = []
for case in cases:
    for cid, img, ref, sp in load(case):
        pred, _ = seg.predict(img, sp, (1, 0, 0, 0, 1, 0))
        pc = code_map(pred)
        for k in range(1, 12):
            if (ref == k).any():
                overlap[k] += np.bincount(pc[ref == k], minlength=len(L.CODES) + 1)
        store.append((cid, img, ref, sp, pred))
ref2code = {k: int(np.argmax(overlap[k][1:])) + 1 for k in range(1, 12) if overlap[k].sum()}
print("manual label -> muscle:", {k: L.CODES[c - 1] for k, c in ref2code.items()})


def dice_by_code(ref, pc):
    out = {}
    for k, c in ref2code.items():
        r, p = ref == k, pc == c
        if r.sum() + p.sum():
            out[L.CODES[c - 1]] = 2 * (r & p).sum() / (r.sum() + p.sum())
    return out


dices = defaultdict(list)
for cid, img, ref, sp, pred in store:
    for c, d in dice_by_code(ref, code_map(pred)).items():
        dices[c].append(d)
print(f"\n1) Segmentation, {len(cases)} cases x {a.slices} slices, Dice median [p25-p75]:")
for c in sorted(dices, key=lambda c: -np.median(dices[c])):
    v = np.array(dices[c])
    print(f"   {c}: {np.median(v):.2f} [{np.percentile(v, 25):.2f}-{np.percentile(v, 75):.2f}]  n={len(v)}")
allv = np.concatenate([np.array(v) for v in dices.values()])
print(f"   ALL: {np.median(allv):.2f}   identification rate (Dice>=0.5): {np.mean(allv >= 0.5):.0%}")


# --- 2. robustness ----------------------------------------------------------
def bias(shape, s):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]] / np.array(shape).reshape(2, 1, 1)
    return 1 + s * (yy - 0.5) + s * (xx - 0.5)


def transforms(img, ref, sp):
    p99 = np.percentile(img, 99)
    yield "original", img, ref, sp
    for ang in (-10, 10):
        yield f"rotate {ang:+d} deg", ndi.rotate(img, ang, reshape=False, order=1), \
            ndi.rotate(ref, ang, reshape=False, order=0), sp
    yield "noise 5%", img + rng.normal(0, 0.05 * p99, img.shape).astype(np.float32), ref, sp
    yield "noise 10%", img + rng.normal(0, 0.10 * p99, img.shape).astype(np.float32), ref, sp
    f = 0.6  # 40% fewer pixels per axis
    small = ndi.zoom(img, f, order=1)
    yield "resolution x0.6", small, ndi.zoom(ref, f, order=0), (sp[0] / f, sp[1] / f)
    yield "blur (thick slice / partial volume)", ndi.gaussian_filter(img, 1.5), ref, sp
    yield "gamma 0.7", (img / p99).clip(0) ** 0.7 * p99, ref, sp
    yield "gamma 1.4", (img / p99).clip(0) ** 1.4 * p99, ref, sp
    yield "bias field +-25%", img * bias(img.shape, 0.5), ref, sp


per_t = defaultdict(lambda: {"dice": [], "dff": [], "rank": []})
sub = [s for i, s in enumerate(store) if i % a.slices == 0][: a.robust_cases * 1]
for cid, img, ref, sp, _ in sub:
    base = None
    for name, im2, ref2, sp2 in transforms(img, ref, sp):
        pred, _ = seg.predict(im2, sp2, (1, 0, 0, 0, 1, 0))
        ms = fat.measure(im2, pred, sp2)
        ff = defaultdict(list)
        for m, me in ms.items():
            ff[m.code].append(me.fat_fraction)
        ff = {c: float(np.mean(v)) for c, v in ff.items()}
        d = dice_by_code(ref2, code_map(pred))
        per_t[name]["dice"].append(np.mean(list(d.values())) if d else 0.0)
        if name == "original":
            base = ff
        else:
            common = [c for c in ff if c in base]
            if len(common) >= 3:
                per_t[name]["dff"].append(np.mean([abs(ff[c] - base[c]) for c in common]))
                ra = np.argsort(np.argsort([base[c] for c in common]))
                rb = np.argsort(np.argsort([ff[c] for c in common]))
                per_t[name]["rank"].append(np.corrcoef(ra, rb)[0, 1])

print(f"\n2) Robustness on {len(sub)} slices (mean Dice; mean |change| of muscle fat fraction vs original;"
      " Spearman of the muscle ranking vs original):")
for name, r in per_t.items():
    dff = f"{np.mean(r['dff']):.3f}" if r["dff"] else "  -  "
    rk = f"{np.mean(r['rank']):.2f}" if r["rank"] else " - "
    print(f"   {name:36s} Dice {np.mean(r['dice']):.2f}   dFF {dff}   rank corr {rk}")
