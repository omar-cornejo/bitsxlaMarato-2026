"""Check the MuscleMap integration on a PUBLIC thigh MRI (NIfTI, LPS).

Development tool, never for case data. Simulates DICOM axial slices from the
volume, runs the in-memory segmenter, prints coverage per muscle and the
Dice of the union of muscles against a binary muscle mask (if given), and
saves an overlay figure to --out.

    .venv/bin/python scripts/validate_public_nifti.py IMG.nii.gz [--mask MASK.nii.gz] --out fig.png
"""
import argparse

import nibabel as nib
import numpy as np

from muscledecode import labels as L
from muscledecode.app.render import overlay_png
from muscledecode.knowledge.classifier import rank
from muscledecode.pipeline import analyse
from muscledecode.segment.musclemap import MuscleMapSegmenter

ap = argparse.ArgumentParser()
ap.add_argument("image"); ap.add_argument("--mask"); ap.add_argument("--out", required=True)
ap.add_argument("--slices", type=int, default=5)
a = ap.parse_args()

img = nib.load(a.image)
assert nib.aff2axcodes(img.affine)[:2] == ("L", "P"), nib.aff2axcodes(img.affine)
vol = np.asanyarray(img.dataobj).astype(np.float32)
zooms = img.header.get_zooms()
mask = np.asanyarray(nib.load(a.mask).dataobj) > 0 if a.mask else None
seg = MuscleMapSegmenter()

ks = np.linspace(vol.shape[2] * 0.35, vol.shape[2] * 0.65, a.slices).astype(int)
best = None
for k in ks:
    pix = vol[:, :, k].T  # DICOM-like: rows = P, cols = L
    labels, conf = seg.predict(pix, (zooms[1], zooms[0]), (1, 0, 0, 0, 1, 0))
    found = sorted({str(L.muscle_of(int(v))) for v in np.unique(labels) if v})
    line = f"slice {k}: {len(found)} muscles {found}"
    if mask is not None:
        mk = mask[:, :, k].T
        pred = labels > 0
        line += f" | Dice(all muscle vs mask) = {2 * (pred & mk).sum() / max(pred.sum() + mk.sum(), 1):.3f}"
    print(line)
    if best is None or len(found) > best[0]:
        best = (len(found), k, pix, labels)


class Fixed:
    def __init__(self, lab): self.lab = lab
    def predict(self, image, spacing): return self.lab, {}


_, k, pix, labels = best
res = analyse(pix, (zooms[1], zooms[0]), Fixed(labels))
open(a.out, "wb").write(overlay_png(pix, res, title=f"Public MRI, slice {k}, MuscleMap in-memory segmentation",
                                  image_label="Public thigh MRI (BMD, IDEAL in-phase)"))
print("suggestions:", [(s.disease, s.score) for s in res.report.suggestions])
