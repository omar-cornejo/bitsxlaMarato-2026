"""MuscleMap thigh model, run entirely in memory on one axial slice.

Re-implements the preprocessing of MuscleMap's `mm_segment` (orientation to
RAS, resampling to the model spacing, non-zero intensity normalisation,
foreground crop with a 20-voxel margin, padding to 256x256, 2D sliding
window with gaussian blending) on a numpy array, so that no NIfTI file or
temporary file is ever written. Weights are loaded from a local folder; no
download is attempted.

Model: MuscleMap contrast-agnostic thigh model (MIT licence),
https://github.com/MuscleMap/MuscleMap, weights from Zenodo record 19633000.
Put `contrast_agnostic_thigh_model.pth` and `.json` in `models/musclemap/`
(or set MUSCLEDECODE_MODELS).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from muscledecode import labels as L

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "models" / "musclemap"
# Preference order: the whole-body model covers thigh, leg, pelvis and trunk
# (MuscleMap ids, Zenodo 21929873 = v1.4); the thigh model only the thigh.
MODEL_NAMES = ("contrast_agnostic_wholebody_model", "contrast_agnostic_thigh_model")
MODEL_NAME = MODEL_NAMES[-1]  # kept for backwards compatibility


def model_dir() -> Path:
    return Path(os.environ.get("MUSCLEDECODE_MODELS", DEFAULT_DIR))


def _looks_like_weights(path: Path) -> bool:
    """PyTorch checkpoints are zip archives (PK..) or raw pickles (\\x80..), never text."""
    try:
        with open(path, "rb") as f:
            head = f.read(2)
    except OSError:
        return False
    return head == b"PK" or head[:1] == b"\x80"


def model_problems(directory: Path | None = None) -> list[str]:
    d = Path(directory) if directory else model_dir()
    out = []
    for n in MODEL_NAMES:
        pth, js = d / f"{n}.pth", d / f"{n}.json"
        if pth.is_file() and not _looks_like_weights(pth):
            out.append(f"{pth.name} is not a PyTorch weights file ({pth.stat().st_size} bytes; "
                       "probably the .json or a web page saved with the wrong name) - ignored")
        elif pth.is_file() != js.is_file():
            out.append(f"{n}: .pth and .json must both be present - ignored")
    return out


def available_models(directory: Path | None = None) -> list[str]:
    d = Path(directory) if directory else model_dir()
    return [n for n in MODEL_NAMES if (d / f"{n}.pth").is_file() and (d / f"{n}.json").is_file()
            and _looks_like_weights(d / f"{n}.pth")]


def weights_available() -> bool:
    return bool(available_models())


def to_ras(pixels: np.ndarray, iop) -> tuple[np.ndarray, callable]:
    """Reorient a DICOM axial slice (rows, cols) to RAS array axes (x->Right... see below).

    DICOM: column index increases along the row cosine iop[:3], row index
    along the column cosine iop[3:], both in LPS patient coordinates.
    MONAI's Orientationd("RAS") gives axis0 increasing towards the patient's
    left->right... precisely: towards +R, axis1 towards +A.
    Returns the reoriented array and a function that maps back.
    """
    rc = np.asarray(iop[:3], float)  # direction of increasing column index (LPS)
    cc = np.asarray(iop[3:], float)  # direction of increasing row index (LPS)
    if abs(rc[2]) > 0.5 or abs(cc[2]) > 0.5:
        raise ValueError("slice is not axial")
    # which LPS axis (x or y) each image axis follows, and its sign
    col_axis, col_sign = int(np.argmax(np.abs(rc[:2]))), np.sign(rc[int(np.argmax(np.abs(rc[:2])))])
    row_axis, row_sign = int(np.argmax(np.abs(cc[:2]))), np.sign(cc[int(np.argmax(np.abs(cc[:2])))])
    arr = pixels  # axes: (row -> LPS[row_axis]*row_sign, col -> LPS[col_axis]*col_sign)
    # RAS +x = LPS -x ; RAS +y = LPS -y
    axes_lps = [row_axis, col_axis]
    signs_ras = [-row_sign, -col_sign]
    flip = [i for i in range(2) if signs_ras[i] < 0]
    out = np.flip(arr, axis=flip) if flip else arr
    if axes_lps == [1, 0]:  # rows follow y, cols follow x -> transpose so axis0 = x
        out = out.T
    elif axes_lps != [0, 1]:
        raise ValueError("unsupported in-plane orientation")
    out = np.ascontiguousarray(out)

    def back(a: np.ndarray) -> np.ndarray:
        b = a.T if axes_lps == [1, 0] else a
        return np.ascontiguousarray(np.flip(b, axis=flip) if flip else b)

    return out, back


class MuscleMapSegmenter:
    def __init__(self, directory: Path | None = None, overlap: float = 0.75, device: str = "cpu",
                 model: str | None = None):
        import torch
        from monai.networks.layers import Norm
        from monai.networks.nets import UNet

        d = Path(directory) if directory else model_dir()
        names = available_models(d)
        name = model or os.environ.get("MUSCLEDECODE_MODEL") or (names[0] if names else MODEL_NAME)
        if not name.startswith("contrast_agnostic"):
            name = f"contrast_agnostic_{name}_model"
        self.name = name
        with open(d / f"{name}.json", "rb") as f:
            cfg = json.load(f)
        m, p = cfg["model"], cfg["parameters"]
        self.roi = tuple(p["roi_size"])[:2]
        self.pix = tuple(float(x) for x in p["pix_dim"])[:2]  # -1 would mean native spacing
        self.batch = int(p.get("spatial_window_batch_size", 4))
        # class index -> our label id. Configs either give anatomy + side per
        # value (regional models, value = class index) or MuscleMap whole-body
        # ids (>= 1000, class index = rank of the sorted values).
        entries = cfg["labels"]
        n_out = int(m["out_channels"])
        self.lut = np.zeros(n_out, np.int16)
        values = sorted({int(e["value"]) for e in entries})
        by_name = {name: code for code, name in L.NAMES.items()}
        for e in entries:
            v = int(e["value"])
            if v >= 1000:
                k = values.index(v) + 1
                if k < n_out:
                    self.lut[k] = L.from_musclemap(v)
                continue
            code = by_name.get(str(e.get("anatomy", "")).strip().lower())
            side = {"left": "L", "right": "R"}.get(str(e.get("side", "")).strip().lower())
            if code and side and v < n_out:
                self.lut[v] = L.label_of(code, side)
        self.label_names = {int(e["value"]): f"{e.get('anatomy', e.get('name', ''))} {e.get('side', '')}".strip()
                            for e in entries}
        def _cls(v: int) -> int:
            return values.index(v) + 1 if v >= 1000 else v

        self.femur_classes = [_cls(int(e["value"])) for e in entries
                              if ("femur" in str(e.get("anatomy", e.get("name", ""))).lower()
                                  or int(e["value"]) // 10 == 617)]
        self.femur_classes = [c for c in self.femur_classes if c < n_out]
        # tibia and fibula: tell a leg slice from a thigh slice (one bone vs two)
        self.leg_bone_classes = [c for c in (_cls(int(e["value"])) for e in entries
                                 if str(e.get("anatomy", e.get("name", ""))).lower() in ("tibia", "fibula")) if c < n_out]
        self.last_femur_px = self.last_leg_bone_px = 0
        with open(d / f"{name}.pth", "rb") as f:
            state = torch.load(f, map_location="cpu", weights_only=True)
        self.net = UNet(spatial_dims=2, in_channels=m["in_channels"], out_channels=m["out_channels"],
                        channels=m["channels"], strides=m["strides"], num_res_units=m["num_res_units"],
                        act=m["act"], norm=Norm.INSTANCE)
        self.net.load_state_dict(state)
        self.net.eval().to(device)
        self.device, self.overlap, self.torch = device, overlap, torch
        self.scale = 1.0  # >1 enlarges the anatomy before inference (small children)

    def predict(self, image: np.ndarray, spacing: tuple[float, float], iop=(1, 0, 0, 0, 1, 0)):
        """image: DICOM pixel array (rows, cols); spacing: (row, col) mm."""
        from monai.inferers import sliding_window_inference

        torch = self.torch
        ras, back = to_ras(image.astype(np.float32), iop)
        sp_ras = (spacing[1], spacing[0]) if (np.argmax(np.abs(np.asarray(iop[3:5]))) == 1) else spacing
        zoom = tuple((sp_ras[i] / self.pix[i] if self.pix[i] > 0 else 1.0) * self.scale for i in range(2))
        x = ndi.zoom(ras, zoom, order=1)
        nz = x != 0
        if nz.sum() < 10:
            return np.zeros_like(image, np.int16), {}
        x = np.where(nz, (x - x[nz].mean()) / (x[nz].std() + 1e-8), 0).astype(np.float32)
        fg = np.argwhere(x > 0)
        lo = np.maximum(fg.min(0) - 20, 0)
        hi = np.minimum(fg.max(0) + 21, x.shape)
        crop = x[lo[0]:hi[0], lo[1]:hi[1]]
        ph, pw = max(256 - crop.shape[0], 0), max(256 - crop.shape[1], 0)
        padded = np.pad(crop, ((0, ph), (0, pw)))
        with torch.no_grad():
            t = torch.from_numpy(padded)[None, None].to(self.device)
            batch = int(os.environ.get("MUSCLEMAP_BATCH", self.batch if self.device == "cpu" else max(self.batch, 1)))
            logits = sliding_window_inference(t, self.roi, batch, self.net, overlap=self.overlap, mode="gaussian")
            prob = torch.softmax(logits, 1)[0].float().cpu().numpy()
        prob = prob[:, : crop.shape[0], : crop.shape[1]]
        full = np.zeros((prob.shape[0], *x.shape), np.float32)
        full[0] = 1.0
        full[:, lo[0]:hi[0], lo[1]:hi[1]] = prob
        # back to the original grid (probabilities, then argmax)
        inv = np.stack([ndi.zoom(c, (ras.shape[0] / x.shape[0], ras.shape[1] / x.shape[1]), order=1) for c in full])
        inv = inv[:, : ras.shape[0], : ras.shape[1]]
        cls = inv.argmax(0)
        conf_map = inv.max(0)
        self.last_femur_px = int(np.isin(cls, self.femur_classes).sum()) if self.femur_classes else 0
        self.last_leg_bone_px = int(np.isin(cls, self.leg_bone_classes).sum()) if self.leg_bone_classes else 0
        lab_ras = self.lut[np.clip(cls, 0, len(self.lut) - 1)]
        labels = back(lab_ras).astype(np.int16)
        conf_img = back(conf_map)
        conf = {}
        for m in L.ALL_MUSCLES:
            mk = labels == m.label
            if mk.any():
                conf[m] = float(conf_img[mk].mean())
        return labels, conf
