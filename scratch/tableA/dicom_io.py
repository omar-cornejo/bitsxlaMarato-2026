"""Lectura DICOM en memoria y preprocesado de cortes.

No escribe nada en disco. Los DICOM se leen en modo read-only.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from scipy import ndimage
import torch
import torch.nn.functional as F


@dataclass
class SeriesInfo:
    series_uid: str
    description: str
    files: list
    rows: int
    cols: int
    pixel_spacing: tuple
    z: np.ndarray
    patient_age: str
    patient_sex: str


def _z_position(ds):
    ipp = getattr(ds, "ImagePositionPatient", None)
    if ipp is None or len(ipp) < 3:
        return 0.0
    try:
        return float(ipp[2])
    except (TypeError, ValueError):
        return 0.0


def list_series(case_dir):
    """Agrupa los .dcm de una carpeta por SeriesInstanceUID."""
    case_dir = Path(case_dir)
    groups = {}

    skip_suffixes = {".zip", ".lnk", ".png", ".jpg", ".jpeg", ".json", ".txt", ".csv"}

    for f in sorted(case_dir.rglob("*")):
        if not f.is_file():
            continue
        if f.name.upper() == "DICOMDIR":
            continue
        if f.suffix.lower() in skip_suffixes:
            continue

        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
        except Exception:
            continue

        uid = str(getattr(ds, "SeriesInstanceUID", ""))
        rows = getattr(ds, "Rows", None)
        modality = str(getattr(ds, "Modality", "")).upper()

        if not uid or not rows:
            continue
        if modality and modality != "MR":
            continue

        groups.setdefault(uid, []).append((f, ds))

    out = []
    for uid, items in groups.items():
        items.sort(key=lambda x: _z_position(x[1]))
        ds0 = items[0][1]
        spacing = getattr(ds0, "PixelSpacing", [1.0, 1.0])
        try:
            spacing = (float(spacing[0]), float(spacing[1]))
        except (TypeError, ValueError, IndexError):
            spacing = (1.0, 1.0)

        z = np.array([_z_position(ds) for _, ds in items], dtype=np.float64)

        out.append(
            SeriesInfo(
                series_uid=uid,
                description=str(getattr(ds0, "SeriesDescription", "")),
                files=[f for f, _ in items],
                rows=int(getattr(ds0, "Rows", 0)),
                cols=int(getattr(ds0, "Columns", 0)),
                pixel_spacing=spacing,
                z=z,
                patient_age=str(getattr(ds0, "PatientAge", "")),
                patient_sex=str(getattr(ds0, "PatientSex", "")),
            )
        )

    out.sort(key=lambda s: (-len(s.files), s.description))
    return out


def select_series(series_list, wanted, z_max=None):
    """Selecciona por substring de descripción y, si hay varias, por z_max."""
    if not series_list:
        raise RuntimeError("No hay series DICOM.")

    wanted_l = wanted.lower()
    candidates = [s for s in series_list if wanted_l in s.description.lower()]

    if not candidates:
        print(f"  AVISO: no encuentro '{wanted}'. Uso la serie con z_max más alto.")
        candidates = series_list

    if z_max is not None:
        return min(candidates, key=lambda s: abs(float(s.z.max()) - float(z_max)))

    return max(candidates, key=lambda s: len(s.files))


def load_series(info):
    """Carga una serie en un volumen float32 [rows, cols, slices]."""
    arrays = []

    for f in info.files:
        ds = pydicom.dcmread(f, force=True)
        a = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        a = a * slope + intercept

        arrays.append(a)

    if not arrays:
        raise RuntimeError(f"Serie vacía: {info.description}")

    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise RuntimeError(f"Los cortes tienen formas distintas: {shapes}")

    vol = np.stack(arrays, axis=-1)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
    return vol, info.pixel_spacing, info


def body_leg_stats(img):
    """Estadísticas simples para decidir si un corte parece muslo.

    Muslo: dos componentes grandes y separadas (las dos piernas).
    Pelvis: normalmente un componente grande.
    Pierna distal: dos componentes, pero más pequeñas.
    """
    h, w = img.shape
    p1, p99 = np.percentile(img, [1, 99])
    threshold = max(10.0, float(p1 + 0.10 * (p99 - p1)))

    mask = img > threshold
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = ndimage.binary_closing(mask, iterations=2)
    lab, n = ndimage.label(mask)

    if n == 0:
        return {"two_legs": False, "area": 0.0, "ratio": 0.0, "n": 0}

    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    order = np.argsort(sizes)[::-1]

    comps = []
    for idx in order:
        if sizes[idx] < 0.01 * h * w:
            continue
        _, xs = np.where(lab == idx + 1)
        cx = xs.mean()
        if 0.15 * w <= cx <= 0.85 * w:
            comps.append(idx)
        if len(comps) >= 2:
            break

    if len(comps) < 2:
        return {
            "two_legs": False,
            "area": float(sizes[order[0]]) if len(order) else 0.0,
            "ratio": 0.0,
            "n": len(comps),
        }

    a = float(sizes[comps[0]])
    b = float(sizes[comps[1]])
    ratio = min(a, b) / (max(a, b) + 1e-6)

    return {
        "two_legs": ratio > 0.35,
        "area": a + b,
        "ratio": ratio,
        "n": 2,
    }


def body_crop(img, margin=0.08):
    """Devuelve crop, bbox (x0,y0,x1,y1), midline y máscara de cuerpo.

    El crop incluye las dos piernas si están separadas, con margen.
    """
    h, w = img.shape
    p1, p99 = np.percentile(img, [1, 99])
    threshold = max(10.0, float(p1 + 0.10 * (p99 - p1)))

    mask = img > threshold
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = ndimage.binary_closing(mask, iterations=2)

    lab, n = ndimage.label(mask)
    if n == 0:
        return img.copy(), (0, 0, w, h), w / 2.0, mask

    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    order = np.argsort(sizes)[::-1]

    comps = []
    for idx in order:
        if sizes[idx] < 0.01 * h * w:
            continue
        _, xs = np.where(lab == idx + 1)
        cx = xs.mean()
        if 0.15 * w <= cx <= 0.85 * w:
            comps.append(idx)
        if len(comps) >= 2:
            break

    if not comps:
        comps = [int(order[0])]

    selected = np.isin(lab, [i + 1 for i in comps])
    ys, xs = np.where(selected)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    my = int((y1 - y0) * margin)
    mx = int((x1 - x0) * margin)
    y0, y1 = max(0, y0 - my), min(h, y1 + my)
    x0, x1 = max(0, x0 - mx), min(w, x1 + mx)

    if (x1 - x0) < 0.2 * w or (y1 - y0) < 0.2 * h:
        return img.copy(), (0, 0, w, h), w / 2.0, selected

    if len(comps) >= 2:
        cxs = []
        for idx in comps[:2]:
            _, xs_i = np.where(lab == idx + 1)
            cxs.append(xs_i.mean())
        midline = float(np.mean(cxs))
    else:
        midline = w / 2.0

    return img[y0:y1, x0:x1].copy(), (x0, y0, x1, y1), midline, selected


def preprocess_crop(crop, image_size=256):
    """Percentiles + z-score + resize a image_size (sin preservar aspecto)."""
    lo, hi = np.percentile(crop, [0.5, 99.5])
    crop = np.clip(crop, lo, hi)
    crop = (crop - crop.mean()) / (crop.std() + 1e-6)

    x = torch.from_numpy(crop).float()[None, None]  # 1,1,H,W
    x = F.interpolate(
        x, size=(image_size, image_size),
        mode="bilinear", align_corners=False,
    )
    return x


def preprocess_crop_square(crop, image_size=256, fill=0.96):
    """Normaliza, preserva aspecto y rellena a cuadrado con negro.

    Así el cuerpo ocupa una fracción parecida a las imágenes públicas
    (que tienen márgenes negros laterales).
    """
    lo, hi = np.percentile(crop, [0.5, 99.5])
    crop = np.clip(crop, lo, hi)
    crop = (crop - crop.mean()) / (crop.std() + 1e-6)

    h, w = crop.shape
    scale = (image_size * fill) / max(h, w)
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))

    x = torch.from_numpy(crop).float()[None, None]
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)[0, 0].numpy()

    canvas = np.zeros((image_size, image_size), dtype=np.float32)
    y0 = (image_size - nh) // 2
    x0 = (image_size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = x

    info = {"scale": scale, "nh": nh, "nw": nw, "y0": y0, "x0": x0}
    return torch.from_numpy(canvas).float()[None, None], info


def undo_fit_square(mask_small, info, crop_shape):
    """Invierte preprocess_crop_square para una máscara."""
    nh, nw = info["nh"], info["nw"]
    y0, x0 = info["y0"], info["x0"]

    m = mask_small[y0:y0 + nh, x0:x0 + nw]
    m = torch.from_numpy(m.astype(np.float32))[None, None]
    m = F.interpolate(
        m, size=crop_shape, mode="nearest"
    )[0, 0].numpy().astype(np.uint8)
    return m


def undo_fit_square_float(map_small, info, crop_shape):
    """Invierte preprocess_crop_square para un mapa float."""
    nh, nw = info["nh"], info["nw"]
    y0, x0 = info["y0"], info["x0"]

    m = map_small[y0:y0 + nh, x0:x0 + nw]
    m = torch.from_numpy(m.astype(np.float32))[None, None]
    m = F.interpolate(
        m, size=crop_shape, mode="bilinear", align_corners=False
    )[0, 0].numpy().astype(np.float32)
    return m


def mask_to_full(mask_small, box, full_shape):
    """Pega una máscara 2D pequeña en la imagen original."""
    x0, y0, x1, y1 = box
    m = torch.from_numpy(mask_small.astype(np.float32))[None, None]
    m = F.interpolate(
        m, size=(y1 - y0, x1 - x0), mode="nearest"
    )[0, 0].numpy().astype(np.uint8)

    full = np.zeros(full_shape, dtype=np.uint8)
    full[y0:y1, x0:x1] = m
    return full


def map_to_full(map_small, box, full_shape):
    """Pega un mapa float 2D (confianza) en la imagen original."""
    x0, y0, x1, y1 = box
    m = torch.from_numpy(map_small.astype(np.float32))[None, None]
    m = F.interpolate(
        m, size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False
    )[0, 0].numpy().astype(np.float32)

    full = np.zeros(full_shape, dtype=np.float32)
    full[y0:y1, x0:x1] = m
    return full
