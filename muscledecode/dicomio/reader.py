"""Read DICOM slices read-only, straight into memory.

Never copies, converts or caches the source file. Only the tags needed for
the analysis are kept; everything else stays in the file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom


@dataclass
class Slice:
    image: np.ndarray  # float32, rescaled
    spacing: tuple[float, float]  # (row, col) mm
    position_z: float | None
    burned_in_annotation: str | None  # (0028,0301): "YES" / "NO" / None
    series_description: str | None


def read_slice(path: str | Path) -> Slice:
    with open(path, "rb") as f:  # read-only by construction
        ds = pydicom.dcmread(f)
        arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    sp = getattr(ds, "PixelSpacing", None) or [1.0, 1.0]
    ipp = getattr(ds, "ImagePositionPatient", None)
    return Slice(
        image=arr * slope + intercept,
        spacing=(float(sp[0]), float(sp[1])),
        position_z=float(ipp[2]) if ipp else None,
        burned_in_annotation=getattr(ds, "BurnedInAnnotation", None),
        series_description=getattr(ds, "SeriesDescription", None),
    )


def read_series(paths: list[str | Path]) -> list[Slice]:
    """Read several slices of one series, ordered along z."""
    slices = [read_slice(p) for p in paths]
    return sorted(slices, key=lambda s: (s.position_z is None, s.position_z or 0.0))
