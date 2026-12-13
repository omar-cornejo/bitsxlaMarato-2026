"""Find the axial T1 thigh series of each study in a folder (read-only).

Works whatever the folder layout: files are grouped by StudyInstanceUID
(one study = one case) and SeriesInstanceUID. Only headers are read to
choose; pixels are loaded only for the chosen series, into memory.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom

from muscledecode.dicomio.reader import Slice

IMAGE_SOPS = {"1.2.840.10008.5.1.4.1.1.4", "1.2.840.10008.5.1.4.1.1.4.1"}  # MR, Enhanced MR
EXCLUDE_WORDS = ("STIR", "TIRM", "T2", "DWI", "DIFF", "LOC", "SCOUT", "SURVEY", "CAL", "FLAIR", "PD", "MAP")
THIGH_WORDS = ("MUSLO", "THIGH", "CUISSE", "CUIXA", "FEMUR", "MUSCLE")
NOT_THIGH_WORDS = ("TIBIA", "PEUS", "PIE", "PIES", "PIERNA", "CALF", "MOLLET", "TORAX", "ABD", "COLUMNA",
                   "SPINE", "CERV", "BRAZO", "BRAC", "ARM", "HEAD", "CAP", "CRANI")
FAT_SUPPRESSED_WORDS = ("STIR", "TIRM", "FS", "FATSAT", "SPAIR", "SPIR")


@dataclass
class SeriesInfo:
    files: list[Path] = field(default_factory=list)
    description: str = ""
    image_type: str = ""
    axial: bool = True
    rows: int = 0
    sop: str = ""
    patient_age: str = ""  # DICOM PatientAge, e.g. "12Y" (all series of a study share it)

    def score(self) -> float:
        d = (self.description + " " + self.image_type).upper()
        s = 0.0
        if "T1" in d:
            s += 10
        if any(w in d for w in EXCLUDE_WORDS) and "T1" not in d:
            s -= 20
        if any(w in d for w in ("FAT", "WATER", "_F", "_W", "OUT", "OPP")) and "T1" not in d:
            s -= 5  # Dixon maps: usable later, not as the T1 image
        if any(w in d for w in THIGH_WORDS):
            s += 3
        if any(w in d for w in NOT_THIGH_WORDS):
            s -= 3
        if any(w in d.split() or w in d.replace("_", " ").split() for w in FAT_SUPPRESSED_WORDS):
            s -= 4  # fat-suppressed: segmentation may work, fat grading on T1 logic will not
        if not self.axial:
            s -= 50
        if self.sop not in IMAGE_SOPS:
            s -= 100
        s += min(len(self.files), 60) / 10
        return s


def scan(root: str | Path) -> dict[str, dict[str, SeriesInfo]]:
    """{study_uid: {series_uid: SeriesInfo}} for all DICOM files below root."""
    studies: dict[str, dict[str, SeriesInfo]] = {}
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            p = Path(dirpath) / fn
            try:
                with open(p, "rb") as f:
                    ds = pydicom.dcmread(f, stop_before_pixels=True)
            except Exception:
                continue
            st = str(getattr(ds, "StudyInstanceUID", "nostudy"))
            se = str(getattr(ds, "SeriesInstanceUID", "noseries"))
            info = studies.setdefault(st, {}).setdefault(se, SeriesInfo())
            info.files.append(p)
            if not info.description:
                info.description = str(getattr(ds, "SeriesDescription", ""))
                info.patient_age = str(getattr(ds, "PatientAge", "") or "")
                it = getattr(ds, "ImageType", None)
                info.image_type = "\\".join(str(x) for x in it) if it else ""
                info.sop = str(getattr(ds, "SOPClassUID", ""))
                info.rows = int(getattr(ds, "Rows", 0) or 0)
                iop = getattr(ds, "ImageOrientationPatient", None)
                if iop:
                    n = np.cross(np.asarray(iop[:3], float), np.asarray(iop[3:], float))
                    info.axial = abs(n[2]) > 0.8
    return studies


def best_series(series: dict[str, SeriesInfo]) -> SeriesInfo | None:
    cands = candidate_series(series)
    return cands[0] if cands else None


def candidate_series(series: dict[str, SeriesInfo]) -> list[SeriesInfo]:
    """Usable axial MR series, best header score first."""
    return sorted((s for s in series.values() if s.score() > -50), key=lambda s: -s.score())


def is_fat_suppressed(info: SeriesInfo) -> bool:
    d = (info.description + " " + info.image_type).upper().replace("_", " ")
    return any(w in d.split() for w in FAT_SUPPRESSED_WORDS)


@dataclass
class Volume:
    slices: list[Slice]
    iop: tuple
    description: str
    errors: dict = field(default_factory=dict)


def load_series(info: SeriesInfo) -> Volume:
    slices, iop = [], (1, 0, 0, 0, 1, 0)
    errors: dict[str, int] = {}
    for p in info.files:
        try:
            with open(p, "rb") as f:
                ds = pydicom.dcmread(f)
            if "PixelData" not in ds:
                continue
            arr = ds.pixel_array.astype(np.float32)
        except Exception as e:  # one unreadable slice must not stop the case
            errors[type(e).__name__] = errors.get(type(e).__name__, 0) + 1
            continue
        if arr.ndim != 2:
            continue
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        icpt = float(getattr(ds, "RescaleIntercept", 0) or 0)
        sp = getattr(ds, "PixelSpacing", None) or [1.0, 1.0]
        ipp = getattr(ds, "ImagePositionPatient", None)
        iop = tuple(float(x) for x in getattr(ds, "ImageOrientationPatient", iop))
        slices.append(Slice(arr * slope + icpt, (float(sp[0]), float(sp[1])),
                            float(ipp[2]) if ipp else None,
                            getattr(ds, "BurnedInAnnotation", None), info.description))
    slices.sort(key=lambda s: (s.position_z is None, s.position_z or 0.0))
    if not slices and errors:
        raise RuntimeError(f"no slice could be decoded ({errors})")
    return Volume(slices, iop, info.description, errors)
