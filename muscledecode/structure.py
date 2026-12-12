"""How are cases organised? Counts only (no names, ids, UIDs or paths).

For each disease folder: DICOM files, sub-folders (depth 1 and 2), distinct
PatientID / StudyInstanceUID / SeriesInstanceUID values, and how they nest.
Used to decide how files are grouped into patients.
"""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import pydicom


def describe(root: str | Path) -> str:
    out = ["== Folder structure (counts only) ==",
           "folder | files | DICOM | subfolders d1/d2 | patients | studies | series | "
           "studies per patient (max) | patients per study (max) | d1 subfolders per patient (max)"]
    for sub in sorted(Path(root).iterdir()):
        if not sub.is_dir():
            continue
        n_files = n_dcm = 0
        d1, d2 = set(), set()
        pat_st, st_pat, pat_d1 = defaultdict(set), defaultdict(set), defaultdict(set)
        series = set()
        for dirpath, _, files in os.walk(sub):
            rel = Path(dirpath).relative_to(sub).parts
            if len(rel) >= 1:
                d1.add(rel[0])
            if len(rel) >= 2:
                d2.add(rel[:2])
            for fn in files:
                n_files += 1
                try:
                    with open(Path(dirpath) / fn, "rb") as f:
                        ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=[
                            "PatientID", "StudyInstanceUID", "SeriesInstanceUID"])
                except Exception:
                    continue
                n_dcm += 1
                pid = str(getattr(ds, "PatientID", "")) or "(empty)"
                st = str(getattr(ds, "StudyInstanceUID", "")) or "(empty)"
                series.add(str(getattr(ds, "SeriesInstanceUID", "")))
                pat_st[pid].add(st)
                st_pat[st].add(pid)
                pat_d1[pid].add(rel[0] if rel else ".")
        mx = lambda d: max((len(v) for v in d.values()), default=0)  # noqa: E731
        out.append(f"{sub.name[:12]:12} | {n_files} | {n_dcm} | {len(d1)}/{len(d2)} | {len(pat_st)} | {len(st_pat)} | "
                   f"{len(series)} | {mx(pat_st)} | {mx(st_pat)} | {mx(pat_d1)}")
    return "\n".join(out)
