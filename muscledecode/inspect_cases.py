"""Describe a folder of DICOM cases with AGGREGATE information only.

Prints counts and ranges (formats, SOP classes, series descriptions, matrix
sizes, spacing, Dixon hints, burned-in annotation flags). Never prints
patient names, ids, dates, UIDs or file paths, so the output can be shared
with people who must not see patient data. Reads files read-only.
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import UID

from muscledecode.qc.rules import burned_in_text_suspect


def _sop_name(uid) -> str:
    try:
        return UID(str(uid)).name or "unknown"
    except Exception:
        return "unknown"


def inspect(root: str | Path, check_pixels: bool = False, list_flagged: bool = False) -> str:
    root = Path(root)
    ext, sop, modality, series_desc, image_type = Counter(), Counter(), Counter(), Counter(), Counter()
    sizes, burned, field = Counter(), Counter(), Counter()
    spacing, thickness = [], []
    per_series: Counter = Counter()
    n_files = n_dicom = n_unreadable = 0
    flagged: list[str] = []
    top_dirs = set()

    for dirpath, _, files in os.walk(root):
        for fn in files:
            n_files += 1
            p = Path(dirpath) / fn
            rel = p.relative_to(root)
            if len(rel.parts) > 1:
                top_dirs.add(rel.parts[0])
            ext[p.suffix.lower() or "(none)"] += 1
            try:
                with open(p, "rb") as f:
                    ds = pydicom.dcmread(f, stop_before_pixels=not check_pixels)
            except Exception:
                n_unreadable += 1
                continue
            n_dicom += 1
            sop[_sop_name(getattr(ds, "SOPClassUID", ""))] += 1
            modality[str(getattr(ds, "Modality", "?"))] += 1
            series_desc[str(getattr(ds, "SeriesDescription", "(none)")).strip()[:40]] += 1
            it = getattr(ds, "ImageType", None)
            if it:
                image_type["\\".join(str(x) for x in it)[:50]] += 1
            if hasattr(ds, "Rows"):
                sizes[f"{ds.Rows}x{ds.Columns}"] += 1
            sp = getattr(ds, "PixelSpacing", None)
            if sp:
                spacing.append(float(sp[0]))
            th = getattr(ds, "SliceThickness", None)
            if th:
                thickness.append(float(th))
            fs = getattr(ds, "MagneticFieldStrength", None)
            if fs:
                field[f"{float(fs):g} T"] += 1
            burned[str(getattr(ds, "BurnedInAnnotation", "(absent)"))] += 1
            per_series[str(getattr(ds, "SeriesInstanceUID", "?"))] += 1
            if check_pixels and "PixelData" in ds:
                try:
                    arr = ds.pixel_array.astype(np.float32)
                    if arr.ndim == 2 and burned_in_text_suspect(arr, getattr(ds, "BurnedInAnnotation", None)):
                        flagged.append(str(rel))
                except Exception:
                    pass

    def top(c: Counter, k=12):
        return "\n".join(f"    {v:6d}  {key}" for key, v in c.most_common(k)) or "    -"

    def rng(xs):
        return f"{min(xs):.2f} - {max(xs):.2f} (median {np.median(xs):.2f})" if xs else "-"

    slices = list(per_series.values())
    out = [
        "== Aggregate description (no names, ids, dates, UIDs or paths) ==",
        f"files: {n_files}   DICOM readable: {n_dicom}   not DICOM/unreadable: {n_unreadable}",
        f"first-level sub-folders: {len(top_dirs)}",
        f"series: {len(per_series)}   slices per series: {rng(slices) if slices else '-'}",
        "file extensions:", top(ext),
        "SOP classes (image / segmentation / RT structure ...):", top(sop),
        "modality:", top(modality),
        "series descriptions (truncated to 40 chars):", top(series_desc, 20),
        "image type (Dixon hints: FAT / WATER / IN_PHASE / OUT_PHASE):", top(image_type),
        "matrix sizes:", top(sizes),
        f"pixel spacing (mm): {rng(spacing)}",
        f"slice thickness (mm): {rng(thickness)}",
        "field strength:", top(field),
        "BurnedInAnnotation tag:", top(burned),
    ]
    if check_pixels:
        out.append(f"images flagged for possible burned-in text: {len(flagged)}"
                   + (" -> inform the mentors" if flagged else ""))
        if list_flagged and flagged:
            out.append("flagged files (LOCAL USE ONLY, do not share):")
            out += [f"    {f}" for f in flagged]
    return "\n".join(out)
