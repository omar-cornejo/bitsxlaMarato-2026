"""Public data only: check the implausible-contour QC rules (Folkhälsan T1 thigh + manual labels).

For each muscle/side segmented by MuscleMap: interior fraction after 1-px erosion,
main-component fraction, precision vs the manual label, and the Mercuri grade
measured on our mask vs on the manual mask (same image, same grading).
Prints rows as TSV to stdout.

    .venv/bin/python scripts/qc_contours_public.py DATASET_DIR 27 4 > rows.tsv
"""
import glob
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from muscledecode import labels as L
from muscledecode.grade import fat
from muscledecode.segment.musclemap import MuscleMapSegmenter

root, ncases, nslices = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seg = MuscleMapSegmenter()
cases = sorted(glob.glob(os.path.join(root, "T1", "*_0000.nii.gz")))[:ncases]


def slices(case):
    cid = os.path.basename(case)[:9]
    img = nib.load(case)
    vol = np.asanyarray(img.dataobj).astype(np.float32)
    lab = np.asanyarray(nib.load(os.path.join(root, "Label", f"{cid}.nii.gz")).dataobj).astype(int)
    z = img.header.get_zooms()
    ks = np.where(lab.reshape(-1, lab.shape[2]).any(0))[0]
    ks = ks[np.linspace(len(ks) * 0.25, len(ks) * 0.75, min(nslices, len(ks))).astype(int)]
    for k in ks:
        yield cid, vol[:, :, k].T.copy(), lab[:, :, k].T.copy(), (float(z[1]), float(z[0]))


store = []
overlap = {}
for case in cases:
    for cid, img, ref, sp in slices(case):
        pred, _ = seg.predict(img, sp, (1, 0, 0, 0, 1, 0))
        for k in range(1, 12):
            r = ref == k
            if r.any():
                for m in L.ALL_MUSCLES:
                    overlap.setdefault(k, {}).setdefault(m.code, 0)
                    overlap[k][m.code] += int((r & (pred == m.label)).sum())
        store.append((cid, img, ref, sp, pred))
ref2code = {k: max(v, key=v.get) for k, v in overlap.items()}
print("#ref2code", ref2code, file=sys.stderr)

print("case\tmuscle\tside\tarea_mm2\tinterior\tmain\tprecision\tgrade_pred\tgrade_ref")
for cid, img, ref, sp, pred in store:
    # manual label map in our convention: side from the patient-side of each pixel (DICOM-like: col < mid = right)
    body = ndi.binary_fill_holes(img > np.percentile(img, 60) * 0.3)
    mid = np.where(body.any(0))[0].mean()
    cols = np.arange(img.shape[1])[None, :].repeat(img.shape[0], 0)
    reflab = np.zeros_like(pred)
    for k, code in ref2code.items():
        for m in L.ALL_MUSCLES:
            if m.code == code:
                side_px = (cols < mid) if m.side == L.SIDES[0] else (cols >= mid)
                reflab[(ref == k) & side_px] = m.label
    mp = fat.measure(img, pred, sp)
    mr = fat.measure(img, reflab, sp)
    for m, me in mp.items():
        mask = pred == m.label
        n = mask.sum()
        interior = ndi.binary_erosion(mask).sum() / n
        comp, nc = ndi.label(mask)
        main = np.bincount(comp.ravel())[1:].max() / n
        prec = float((reflab[mask] == m.label).mean()) if m.code in ref2code.values() else float("nan")
        gr = mr[m].grade if m in mr else -1
        print(f"{cid}\t{m.code}\t{m.side}\t{me.area_mm2:.0f}\t{interior:.3f}\t{main:.3f}\t{prec:.3f}\t{me.grade}\t{gr}")
