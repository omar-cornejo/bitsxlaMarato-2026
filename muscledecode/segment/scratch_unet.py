"""Second thigh segmenter: the team's UNet2D trained from scratch on public data only
(HuashanMyo + Folkhälsan T1, 11 thigh muscles, no side; branch `scratch`, notebook unet2d_v1).

Used as a second opinion: where it and MuscleMap disagree on a muscle, that muscle is not graded
in that slice. Weights: models/unet2d_v1/best.pt, next to the MuscleMap weights (runs/unet2d_v1/best.pt,
where the training notebook leaves it, also works; or the same checkpoint unpacked as a folder),
loaded with weights_only=True, inference in memory on CPU. Without weights the second opinion is off.
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from muscledecode import labels as L

# class index of the model -> muscle code. The model predicts the dataset's label ids, which are
# 1 SA, 2 RF, 3 VL, 4 VI, 5 VM, 6 AM, 7 GR, 8 BL, 9 ST, 10 SM, 11 BB (checked on the held-out test cases:
# each manual label overlaps the same class index). The CLASS_NAMES list in the notebook is a different order.
CLASS_CODES = [None, "SA", "RF", "VL", "VI", "VM", "AM", "GR", "BL", "ST", "SM", "BB"]
# below this Dice between the two models a muscle is not graded in that slice. On the 14 held-out public
# test cases it flags 6 % of muscle-slices, where MuscleMap Dice vs manual is 0.63 (0.83 elsewhere) and
# the fat fraction error vs Dixon 0.144 (0.094 elsewhere).
DISAGREE_DICE = 0.5
IMAGE_SIZE = 256
_ROOT = Path(__file__).resolve().parents[2]
WEIGHT_PLACES = (_ROOT / "models" / "unet2d_v1" / "best.pt", _ROOT / "runs" / "unet2d_v1" / "best.pt")
DEFAULT_WEIGHTS = WEIGHT_PLACES[0]


def _build(torch):
    nn = torch.nn

    class DoubleConv(nn.Module):
        def __init__(self, i, o, dropout=0.0):
            super().__init__()
            layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.GELU(),
                      nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))
            self.block = nn.Sequential(*layers)

        def forward(self, x):
            return self.block(x)

    class UNet2D(nn.Module):
        def __init__(self, in_ch=1, out_ch=12, base=32, dropout=0.1):
            super().__init__()
            c = [base, base * 2, base * 4, base * 8]
            self.down1, self.down2 = DoubleConv(in_ch, c[0]), DoubleConv(c[0], c[1])
            self.down3, self.down4 = DoubleConv(c[1], c[2]), DoubleConv(c[2], c[3], dropout=dropout)
            self.pool = nn.MaxPool2d(2)
            self.up3, self.conv3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2), DoubleConv(c[2] * 2, c[2])
            self.up2, self.conv2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2), DoubleConv(c[1] * 2, c[1])
            self.up1, self.conv1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2), DoubleConv(c[0] * 2, c[0])
            self.out = nn.Conv2d(c[0], out_ch, 1)

        def forward(self, x):
            x1 = self.down1(x)
            x2 = self.down2(self.pool(x1))
            x3 = self.down3(self.pool(x2))
            x4 = self.down4(self.pool(x3))
            y = self.conv3(torch.cat([self.up3(x4), x3], 1))
            y = self.conv2(torch.cat([self.up2(y), x2], 1))
            y = self.conv1(torch.cat([self.up1(y), x1], 1))
            return self.out(y)

    return UNet2D()


def _load_checkpoint(torch, path: Path):
    """A .pt file, or the same checkpoint unpacked as a folder (re-zipped in memory, nothing written)."""
    if path.is_dir():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for dp, _, fs in os.walk(path):
                for f in fs:
                    p = Path(dp) / f
                    z.writestr(zipfile.ZipInfo(str(p.relative_to(path.parent)), (1980, 1, 1, 0, 0, 0)), p.read_bytes())
        buf.seek(0)
        return torch.load(buf, map_location="cpu", weights_only=True)
    return torch.load(path, map_location="cpu", weights_only=True)


def find_weights(path: str | Path | None = None) -> Path | None:
    """The checkpoint given, or else MUSCLEDECODE_UNET, models/unet2d_v1/best.pt, runs/unet2d_v1/best.pt."""
    env = os.environ.get("MUSCLEDECODE_UNET")
    places = [Path(path)] if path else ([Path(env)] if env else []) + list(WEIGHT_PLACES)
    for p in places:
        for cand in (p, p.with_suffix("")):  # best.pt or the unpacked folder best/
            if cand.exists():
                return cand
    return None


class ScratchThighSegmenter:
    def __init__(self, weights: str | Path | None = None):
        import torch

        self.torch = torch
        path = find_weights(weights)
        if path is None:
            raise FileNotFoundError("second segmenter weights not found (models/unet2d_v1/best.pt)")
        ck = _load_checkpoint(torch, path)
        self.net = _build(torch)
        self.net.load_state_dict(ck["model"] if "model" in ck else ck)
        self.net.eval()

    def predict_codes(self, image: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """image: DICOM-like slice (rows = P, cols = L). Returns class index map (0 = none, see CLASS_CODES).
        scale > 1: enlarge the anatomy as MuscleMap does for small children (pipeline image enlargement):
        a window 1/scale of the field of view, same proportions, centred on the body. Without it a small
        child's thighs are tiny in the 256x256 input and the two models disagree on almost every muscle."""
        if scale > 1.0:
            (y0, y1), (x0, x1) = _window(image, scale)
            out = np.zeros(image.shape, np.int16)
            out[y0:y1, x0:x1] = self.predict_codes(image[y0:y1, x0:x1])
            return out
        torch, F = self.torch, self.torch.nn.functional
        ras = np.ascontiguousarray(image.T[::-1, ::-1], dtype=np.float32)  # training orientation (RAS array slice)
        lo, hi = np.percentile(ras, [0.5, 99.5])
        x = np.clip(ras, lo, hi)
        x = (x - x.mean()) / (x.std() + 1e-6)
        t = F.interpolate(torch.from_numpy(x)[None, None], size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                          align_corners=False)
        with torch.no_grad():
            logits = self.net(t)
            logits = F.interpolate(logits, size=ras.shape, mode="bilinear", align_corners=False)
        cls = logits[0].argmax(0).numpy().astype(np.int16)
        return np.ascontiguousarray(cls[::-1, ::-1].T)


def _window(image: np.ndarray, scale: float):
    """Rows and columns of a window 1/scale of the image, centred on the body, inside the image."""
    from skimage.filters import threshold_otsu

    body = image > 0.5 * threshold_otsu(image)
    cy, cx = ndi.center_of_mass(body) if body.any() else (image.shape[0] / 2, image.shape[1] / 2)
    out = []
    for c, n in ((cy, image.shape[0]), (cx, image.shape[1])):
        w = max(int(round(n / scale)), 1)
        a = int(np.clip(round(c - w / 2), 0, n - w))
        out.append((a, a + w))
    return out


def agreement(mm_labels: np.ndarray, scratch_cls: np.ndarray) -> dict:
    """Dice between MuscleMap and the second segmenter for each thigh muscle and side.
    The second model has no side: its pixels take the side of the nearer MuscleMap thigh centroid."""
    cols = {}
    for side in "LR":
        mk = np.isin(mm_labels, [m.label for m in L.ALL_MUSCLES if m.side == side and L.REGION[m.code] == "thigh"])
        if mk.any():
            cols[side] = float(np.nonzero(mk)[1].mean())
    if not cols:
        return {}
    cc = np.arange(mm_labels.shape[1])[None, :].repeat(mm_labels.shape[0], 0)
    if len(cols) == 2:
        mid = (cols["L"] + cols["R"]) / 2
        side_map = np.where((cc > mid) == (cols["L"] > mid), "L", "R")
    else:
        side_map = np.full(mm_labels.shape, next(iter(cols)))
    out = {}
    for m in L.ALL_MUSCLES:
        if m.code not in CLASS_CODES or m.side not in cols:
            continue
        a = mm_labels == m.label
        if not a.any():
            continue
        b = (scratch_cls == CLASS_CODES.index(m.code)) & (side_map == m.side)
        out[m] = 2.0 * float((a & b).sum()) / float(a.sum() + b.sum())
    return out
