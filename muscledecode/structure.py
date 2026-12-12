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
           "studies per patient (max) | patients per study (max) | d1 subfolders per patient (max) || "
           "distinct person profiles (age/sex/weight/height/birth) | distinct study/series dates | "
           "distinct scanners | person fields present || frames of reference | how series relate along z",
           "(person profiles > 1 in a folder => series from different people despite a shared id)"]
    for sub in sorted(Path(root).iterdir()):
        if not sub.is_dir():
            continue
        n_files = n_dcm = 0
        d1, d2 = set(), set()
        pat_st, st_pat, pat_d1 = defaultdict(set), defaultdict(set), defaultdict(set)
        series = set()
        se_person, se_visit, se_scanner, filled = {}, {}, {}, set()
        se_for, se_z, se_xy = {}, {}, {}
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
                            "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "PatientAge", "PatientSex",
                            "PatientWeight", "PatientSize", "StudyDate", "SeriesDate", "PatientBirthDate",
                            "InstitutionName", "StationName", "MagneticFieldStrength", "FrameOfReferenceUID",
                            "ImagePositionPatient"])
                except Exception:
                    continue
                n_dcm += 1
                pid = str(getattr(ds, "PatientID", "")) or "(empty)"
                st = str(getattr(ds, "StudyInstanceUID", "")) or "(empty)"
                se = str(getattr(ds, "SeriesInstanceUID", ""))
                series.add(se)
                # attributes that differ between patients even if ids were blanked (values never printed)
                person = tuple(str(getattr(ds, t, "")) for t in ("PatientAge", "PatientSex", "PatientWeight",
                                                                  "PatientSize", "PatientBirthDate"))
                visit = tuple(str(getattr(ds, t, "")) for t in ("StudyDate", "SeriesDate"))
                scanner = tuple(str(getattr(ds, t, "")) for t in ("InstitutionName", "StationName",
                                                                   "MagneticFieldStrength"))
                se_person.setdefault(se, set()).add(person)
                se_visit.setdefault(se, set()).add(visit)
                se_scanner.setdefault(se, set()).add(scanner)
                se_for.setdefault(se, set()).add(str(getattr(ds, "FrameOfReferenceUID", "")))
                ipp = getattr(ds, "ImagePositionPatient", None)
                if ipp:
                    se_z.setdefault(se, []).append(float(ipp[2]))
                    se_xy.setdefault(se, set()).add((round(float(ipp[0])), round(float(ipp[1]))))
                filled.update(t for t, v in zip(("age", "sex", "weight", "height", "birth date"), person) if v)
                pat_st[pid].add(st)
                st_pat[st].add(pid)
                pat_d1[pid].add(rel[0] if rel else ".")
        mx = lambda d: max((len(v) for v in d.values()), default=0)  # noqa: E731
        fors = {f for v in se_for.values() for f in v if f}
        # how series relate along the body axis: contiguous blocks, full repeats, or unrelated
        rel = {"contiguous/partial": 0, "full overlap": 0, "far apart (>300 mm)": 0}
        ses = [k for k in se_z if len(se_z[k]) > 1]
        for i in range(len(ses)):
            for j in range(i + 1, len(ses)):
                a, b = se_z[ses[i]], se_z[ses[j]]
                lo, hi = max(min(a), min(b)), min(max(a), max(b))
                ov = max(0.0, hi - lo) / max(min(max(a) - min(a), max(b) - min(b)), 1e-6)
                gap = max(min(a), min(b)) - min(max(a), max(b))
                if ov > 0.8:
                    rel["full overlap"] += 1
                elif gap > 300:
                    rel["far apart (>300 mm)"] += 1
                else:
                    rel["contiguous/partial"] += 1
        geo = f"{len(fors)} frames of ref | series pairs: " + ", ".join(f"{k} {v}" for k, v in rel.items() if v)
        persons = {p for v in se_person.values() for p in v}
        visits = {p for v in se_visit.values() for p in v}
        scanners = {p for v in se_scanner.values() for p in v}
        out.append(f"{sub.name[:12]:12} | {n_files} | {n_dcm} | {len(d1)}/{len(d2)} | {len(pat_st)} | {len(st_pat)} | "
                   f"{len(series)} | {mx(pat_st)} | {mx(st_pat)} | {mx(pat_d1)} || "
                   f"{len(persons)} | {len(visits)} | {len(scanners)} | {', '.join(sorted(filled)) or 'none'} || {geo}")
    return "\n".join(out)
