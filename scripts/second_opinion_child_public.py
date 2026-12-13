"""PUBLIC data only. Does the second opinion (team UNet) block muscles in small children?

Folkhälsan T1 slices; 'child' = anatomy shrunk to SHRINK x inside the same field of view
(same pixel spacing), as in case.py's small-child test. MuscleMap at scale 1.0 (adult) or 1.6 (child),
like the pipeline. Counts thigh muscles whose MuscleMap/UNet Dice < DISAGREE_DICE (= not graded).
"""
import glob
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from muscledecode.segment import scratch_unet as S
from muscledecode.segment.musclemap import MuscleMapSegmenter

root, ncases, shrink = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
mm, un = MuscleMapSegmenter(), S.ScratchThighSegmenter()


def shrunk(img):
    z = ndi.zoom(img, shrink, order=1)
    out = np.zeros_like(img)
    y0, x0 = (img.shape[0] - z.shape[0]) // 2, (img.shape[1] - z.shape[1]) // 2
    out[y0:y0 + z.shape[0], x0:x0 + z.shape[1]] = z
    return out


def blocked(img, sp, scale, predict):
    mm.scale = scale
    lab, _ = mm.predict(img, sp, (1, 0, 0, 0, 1, 0))
    ag = S.agreement(lab, predict(img))
    return len(ag), sum(d < S.DISAGREE_DICE for d in ag.values())


tot = {}
for case in sorted(glob.glob(os.path.join(root, "T1", "*_0000.nii.gz")))[:ncases]:
    vol = np.asanyarray(nib.load(case).dataobj).astype(np.float32)
    zz = nib.load(case).header.get_zooms()
    k = vol.shape[2] // 2
    img, sp = vol[:, :, k].T.copy(), (float(zz[1]), float(zz[0]))
    for name, im, sc in [("adult", img, 1.0), ("child", shrunk(img), 1.6)]:
        for mode in ("full", "scaled"):
            pred = un.predict_codes if mode == "full" else (lambda x, s=sc: un.predict_codes(x, scale=s))
            n, b = blocked(im, sp, sc, pred)
            t = tot.setdefault((name, mode), [0, 0])
            t[0] += n; t[1] += b
for (name, mode), (n, b) in tot.items():
    print(f"{name:5s} {mode:4s}: muscles compared {n}, blocked by the second opinion {b} ({b / max(n, 1):.0%})")
