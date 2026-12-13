"""'Unable to assess' rules, applied per muscle before reporting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from muscledecode import labels as L

MIN_AREA_MM2 = 20.0  # children: small muscles are real
MIN_CONFIDENCE = 0.5
# Implausible contours (geometry only, any region). Public T1 thigh data with manual labels
# (Folkhälsan, 2319 MuscleMap contours, see REPRODUCIBILITY.md):
MIN_INTERIOR_FRACTION = 0.40  # pixels left after a 1-pixel erosion: below this, mostly partial volume with fat.
# Flags 1.2 % of contours beyond the area rule; of those 44 % lie mostly on another muscle (4.4 % of the
# rest) and 75 % get a different grade than the manual contour (25 % of the rest).
MIN_MAIN_COMPONENT = 0.60  # share of the largest connected piece: below this, the contour is fragmented.
# Safety net for gross failures: 2/2319 public contours, too few to validate.
CORNER_FRACTION = 0.12


@dataclass
class QCResult:
    assessable: bool
    reason: str | None = None


def check_muscle(
    m: L.MuscleId,
    image: np.ndarray,
    muscle_labels: np.ndarray,
    spacing: tuple[float, float],
    confidence: dict[L.MuscleId, float] | None = None,
) -> QCResult:
    mask = muscle_labels == m.label
    area = mask.sum() * spacing[0] * spacing[1]
    if area == 0:
        return QCResult(False, "muscle not identified in this slice")
    if area < MIN_AREA_MM2:
        return QCResult(False, f"visible area too small ({area:.0f} mm²)")
    if _touches_border(mask) or _borders_no_signal(mask, image):
        return QCResult(False, "muscle extends beyond the field of view")
    if confidence is not None and confidence.get(m, 1.0) < MIN_CONFIDENCE:
        return QCResult(False, f"low segmentation confidence ({confidence[m]:.2f})")
    n = int(mask.sum())
    interior = int(ndi.binary_erosion(mask).sum()) / n
    if interior < MIN_INTERIOR_FRACTION:
        return QCResult(False, f"contour too thin to grade, mostly partial volume with fat ({interior:.0%} interior)")
    comp, k = ndi.label(mask)
    if k > 1:
        main = int(np.bincount(comp.ravel())[1:].max()) / n
        if main < MIN_MAIN_COMPONENT:
            return QCResult(False, f"contour fragmented, possible segmentation error ({k} pieces, largest {main:.0%})")
    return QCResult(True)


def _touches_border(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def _borders_no_signal(mask: np.ndarray, image: np.ndarray, max_fraction: float = 0.05) -> bool:
    """A muscle is surrounded by fat, bone or other muscle, never by air.

    If much of its outline touches no-signal pixels, the slice was cropped
    (incomplete field of view) or there is a signal dropout artefact.
    """
    ring = ndi.binary_dilation(mask, iterations=2) & ~mask
    if not ring.any():
        return False
    low = image < 0.08 * np.percentile(image, 99)
    # only no-signal regions open to the outside (air / cropped FOV), not
    # enclosed dark structures such as cortical bone
    comp, _ = ndi.label(low)
    edge_ids = np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))
    outside = np.isin(comp, edge_ids[edge_ids > 0])
    return outside[ring].mean() > max_fraction


def burned_in_text_suspect(image: np.ndarray, burned_in_tag: str | None = None) -> bool:
    """Flag possible text burned into pixels (names, dates) -> stop and tell mentors.

    Uses the DICOM BurnedInAnnotation tag when present, plus a heuristic:
    the image corners should be dark background; many very bright, sharp
    pixels there suggest overlaid text.
    """
    if burned_in_tag and str(burned_in_tag).upper() == "YES":
        return True
    H, W = image.shape
    h, w = int(H * CORNER_FRACTION), int(W * CORNER_FRACTION)
    hi = np.percentile(image, 99.5)
    for corner in (image[:h, :w], image[:h, -w:], image[-h:, :w], image[-h:, -w:]):
        comp, n = ndi.label(corner > 0.6 * hi)
        if n == 0:
            continue
        sizes = np.bincount(comp.ravel())[1:]
        # text = several small separate bright marks; anatomy = one large blob
        if ((sizes >= 4) & (sizes <= 300)).sum() >= 3:
            return True
    return False
