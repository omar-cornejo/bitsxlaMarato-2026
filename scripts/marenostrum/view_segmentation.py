"""Show an MRI with its MuscleMap segmentation on top. Nothing is saved.

    python view_segmentation.py IMAGE.nii.gz IMAGE_dseg.nii.gz [MODEL_JSON]

Slider (or arrow keys) = change slice. Mouse over a muscle = its name in the
bottom bar (pass the model .json for names). On MareNostrum connect with
`ssh -X` so the window opens on your screen.
"""
import json, sys

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.widgets import Slider

img = nib.as_closest_canonical(nib.load(sys.argv[1])).get_fdata()[::-1]  # [::-1]: patient right on image left
seg = np.asarray(nib.as_closest_canonical(nib.load(sys.argv[2])).dataobj).astype(int)[::-1]
names = {e["value"]: f'{e["side"]} {e["anatomy"]}' for e in json.load(open(sys.argv[3]))["labels"]} if len(sys.argv) > 3 else {}
ids, colour_idx = np.unique(seg, return_inverse=True)   # big label ids -> 0, 1, 2... for the colours
colour_idx = colour_idx.reshape(seg.shape)

fig, ax = plt.subplots(figsize=(8, 8))
plt.subplots_adjust(bottom=0.12)
k = seg.shape[2] // 2
mri = ax.imshow(img[:, :, k].T, cmap="gray", origin="lower")
over = ax.imshow(np.ma.masked_equal(colour_idx[:, :, k].T, 0), cmap="tab20", alpha=0.45, origin="lower",
                 vmin=1, vmax=max(len(ids) - 1, 1), interpolation="nearest")
ax.set_title(sys.argv[2].split("/")[-1]); ax.axis("off")
slider = Slider(plt.axes([0.2, 0.04, 0.6, 0.03]), "slice", 0, seg.shape[2] - 1, valinit=k, valstep=1)


def show(v):
    mri.set_data(img[:, :, int(v)].T); over.set_data(np.ma.masked_equal(colour_idx[:, :, int(v)].T, 0))
    fig.canvas.draw_idle()


def name_at(x, y):
    i, j = int(round(x)), int(round(y))
    if 0 <= i < seg.shape[0] and 0 <= j < seg.shape[1] and seg[i, j, int(slider.val)]:
        v = seg[i, j, int(slider.val)]
        return f"{v} {names.get(v, '')}"
    return ""


slider.on_changed(show)
ax.format_coord = name_at
fig.canvas.mpl_connect("key_press_event", lambda e: slider.set_val(
    min(max(slider.val + {"up": 1, "right": 1, "down": -1, "left": -1}.get(e.key, 0), 0), seg.shape[2] - 1)))
plt.show()
