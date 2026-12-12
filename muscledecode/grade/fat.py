"""Fat infiltration per muscle from a T1 slice and a muscle label map.

Method (simple and explainable):
1. Reference fat intensity  I_fat = median of bright non-muscle body pixels
   (subcutaneous and intermuscular fat), estimated per thigh.
2. Reference muscle intensity I_mus = low percentile of that thigh's muscle
   pixels (assumes some muscle tissue is still preserved).
3. Pseudo fat fraction per pixel = clip((I - I_mus) / (I_fat - I_mus), 0, 1).
4. Mean pseudo fat fraction per muscle -> Mercuri grade via thresholds.

Known limitations: T1 alone is not a true fat fraction (Dixon is); bias
field and partial volume shift the estimate; if every muscle of a thigh is
severely affected, I_mus is overestimated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from muscledecode import labels as L

# Upper bounds of mean pseudo fat fraction for Mercuri 0, 1, 2, 3 (else 4).
# Calibrated on synthetic phantoms; recalibrate on expert grades (F2/F4).
DEFAULT_THRESHOLDS = (0.04, 0.13, 0.30, 0.60)
MUSCLE_REF_PERCENTILE = 10
RIM_FRACTION = 0.4  # outer 40% of the normalised distance to the border
RIMCORE_DELTA = 0.15
RIMCORE_MIN_FF = 0.15


@dataclass
class MuscleMeasure:
    muscle: L.MuscleId
    n_pixels: int
    area_mm2: float
    mean_intensity: float
    fat_fraction: float  # pseudo fat fraction, 0-1
    grade: int
    ff_rim: float = float("nan")  # outer band of the muscle
    ff_core: float = float("nan")  # central part
    rel_area: float = float("nan")  # share of the muscle area of its region and side, same slice
    gradient: str = "unknown"  # 'proximal', 'distal' or 'uniform' fat predominance along the muscle

    @property
    def volume(self) -> str:
        """'atrophy', 'hypertrophy', 'normal' or 'unknown' (no normative for this muscle)."""
        from muscledecode.grade.volume import volume_state

        return volume_state(self.muscle.code, self.rel_area)

    @property
    def distribution(self) -> str:
        """'rim' (outside-in), 'core' (central) or 'diffuse'."""
        if np.isnan(self.ff_rim) or max(self.ff_rim, self.ff_core) < RIMCORE_MIN_FF:
            return "diffuse"
        if self.ff_rim - self.ff_core > RIMCORE_DELTA:
            return "rim"
        if self.ff_core - self.ff_rim > RIMCORE_DELTA:
            return "core"
        return "diffuse"


def _subcutaneous(muscle_mask, body_mask):
    """Body pixels outside the convex hull of the muscles (subcutaneous fat + skin)."""
    from skimage.morphology import convex_hull_image

    hull = convex_hull_image(muscle_mask)
    return body_mask & ~ndi.binary_dilation(hull, iterations=2)


def _references(image, muscle_mask, body_mask):
    muscle_px = image[muscle_mask]
    p_low = float(np.percentile(muscle_px, MUSCLE_REF_PERCENTILE))
    # fat reference from the subcutaneous fat of this thigh (pure fat, unlike
    # intermuscular regions); fall back to all non-muscle body pixels
    sub = image[_subcutaneous(muscle_mask, body_mask)]
    if sub.size < 50:
        sub = image[body_mask & ~ndi.binary_dilation(muscle_mask, iterations=2)]
    thr = threshold_otsu(sub) if sub.size > 10 else p_low
    fat_px = sub[sub > thr]
    i_fat = float(np.percentile(fat_px, 60)) if fat_px.size else float(image.max())
    # robust lean-muscle level: median of the clearly muscle-like pixels
    # (a low percentile alone is biased downwards by noise)
    lean = muscle_px[muscle_px < p_low + 0.15 * (i_fat - p_low)]
    i_mus = float(np.median(lean)) if lean.size else p_low
    return i_mus, i_fat


def grade_from_ff(ff: float, thresholds=DEFAULT_THRESHOLDS) -> int:
    return int(np.searchsorted(np.asarray(thresholds), ff, side="right"))


def measure(
    image: np.ndarray,
    muscle_labels: np.ndarray,
    spacing: tuple[float, float],
    thresholds=DEFAULT_THRESHOLDS,
    refs_out: dict | None = None,
) -> dict[L.MuscleId, MuscleMeasure]:
    """refs_out, if given, receives {side: (lean muscle intensity, fat intensity)}."""
    body = image > threshold_otsu(image) * 0.5
    body = ndi.binary_fill_holes(body)
    px_area = spacing[0] * spacing[1]
    out: dict[L.MuscleId, MuscleMeasure] = {}
    for side in L.SIDES:
        ids = [m for m in L.ALL_MUSCLES if m.side == side]
        side_mask = np.isin(muscle_labels, [m.label for m in ids])
        if not side_mask.any():
            continue
        # body region of this thigh: connected component(s) touching its muscles
        comp, _ = ndi.label(body)
        touched = np.unique(comp[side_mask])
        thigh = np.isin(comp, touched[touched > 0])
        i_mus, i_fat = _references(image, side_mask, thigh)
        if refs_out is not None:
            refs_out[side] = (i_mus, i_fat)
        denom = max(i_fat - i_mus, 1e-6)
        ffpx = np.clip((image - i_mus) / denom, 0, 1)
        for m in ids:
            mask = muscle_labels == m.label
            n = int(mask.sum())
            if n == 0:
                continue
            vals = image[mask]
            ff = float(ffpx[mask].mean())
            ff_rim, ff_core = _rim_core(ffpx, mask)
            out[m] = MuscleMeasure(m, n, n * px_area, float(vals.mean()), ff, grade_from_ff(ff, thresholds),
                                   ff_rim, ff_core)
    return out


def _rim_core(ffpx: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Mean pseudo fat fraction in the outer band vs the centre of a muscle.

    The outermost pixel is skipped (partial volume with surrounding fat).
    """
    inner = ndi.binary_erosion(mask)
    if inner.sum() < 30:
        return float("nan"), float("nan")
    d = ndi.distance_transform_edt(inner)
    d = d / d.max()
    rim, core = inner & (d < RIM_FRACTION), inner & (d >= RIM_FRACTION)
    if not rim.any() or not core.any():
        return float("nan"), float("nan")
    return float(ffpx[rim].mean()), float(ffpx[core].mean())
