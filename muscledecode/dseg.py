"""Table A from MuscleMap segmentations computed elsewhere (mm_segment, e.g. on MareNostrum 5).

Input: the NIfTI images given to mm_segment (scripts/marenostrum/dicom_to_nifti.sh) and its
results, <name>_dseg.nii.gz, in a folder with the same layout (segment_musclemap.slurm).
Every folder that holds images is one case; a <disease>/<case>/ layout, like the DICOM
cases folder, keeps the disease out of the case id with --blind.

Same analysis as `diagnose` from the slice selection on (fat measures, QC, median over
slices, pattern ranking, Table A); only the segmentation is read instead of computed.
Differences: no confidence per muscle (mm_segment saves labels only) and no retry with an
enlarged image for small children (the segmentation is already fixed).

Read-only: run it through `muscledecode.cli diagnose-dseg`, which seals the process.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from muscledecode import labels as L
from muscledecode.case import (FAT_MUSCLE_MIN_RATIO, MIN_REGION_MUSCLES, CaseResult, _aggregate,
                               _fat_muscle_ratio, _finalize, _print_key, _region_pass, _SegCache, _visible,
                               case_json, table_a)
from muscledecode.dicomio.reader import Slice
from muscledecode.dicomio.series import IMAGE_SOPS, SeriesInfo, Volume, is_fat_suppressed
from muscledecode.qc.rules import QCResult

DSEG_SUFFIX = "_dseg.nii.gz"


def _stem(p: Path) -> str:
    n = p.name
    return n[: -len(".nii.gz")] if n.endswith(".nii.gz") else n[: -len(".nii")]


def find_pairs(nifti_root: str | Path, dseg_root: str | Path) -> dict[Path, list[tuple[Path, Path]]]:
    """{case folder relative to nifti_root: [(image, its _dseg)]}, images without a _dseg skipped."""
    nifti_root, dseg_root = Path(nifti_root), Path(dseg_root)
    cases: dict[Path, list[tuple[Path, Path]]] = {}
    for img in sorted(list(nifti_root.rglob("*.nii.gz")) + list(nifti_root.rglob("*.nii"))):
        if img.name.endswith(DSEG_SUFFIX) or "_dseg" in img.name:
            continue
        rel = img.parent.relative_to(nifti_root)
        seg = dseg_root / rel / (_stem(img) + DSEG_SUFFIX)
        if seg.is_file():
            cases.setdefault(rel, []).append((img, seg))
    return cases


def series_score(name: str) -> float:
    """Header-style score from the file name (dcm2niix -f %s_%d keeps the series description)."""
    return SeriesInfo(description=name, sop=next(iter(IMAGE_SOPS))).score()


class PrecomputedLabels:
    """Stands in for the segmenter: returns the mm_segment labels of the slice asked for."""

    name = "mm_segment results (_dseg.nii.gz)"

    def __init__(self):
        self.by_image: dict[int, np.ndarray] = {}
        self.last_femur_px = 0  # no femur detection: slice choice relies on the muscles found

    def add(self, image: np.ndarray, labels: np.ndarray) -> None:
        self.by_image[id(image)] = labels

    def predict(self, image, spacing, iop=None):
        return self.by_image[id(image)], {}  # {}: no confidence available


def load_pair(img_path: Path, seg_path: Path, segmenter: PrecomputedLabels) -> Volume:
    """Image + labels as a Volume of axial slices (RAS, z towards the head = proximal)."""
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(str(img_path)))
    seg = nib.load(str(seg_path))
    if seg.shape[:3] != img.shape[:3] or not np.allclose(nib.as_closest_canonical(seg).affine, img.affine,
                                                         atol=1e-3):
        from nibabel.processing import resample_from_to

        seg = resample_from_to(seg, (img.shape[:3], img.affine), order=0)  # nearest: labels stay labels
    seg = nib.as_closest_canonical(seg)
    data = np.asanyarray(img.dataobj).astype(np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    mm = np.asanyarray(seg.dataobj).astype(np.int32)
    if mm.ndim == 4:
        mm = mm[..., 0]
    ours = np.zeros(mm.shape, np.int16)
    for v in np.unique(mm[mm > 0]).tolist():
        ours[mm == v] = L.from_musclemap(int(v))  # e.g. 7182 -> right biceps femoris long head
    zoom = img.header.get_zooms()
    spacing = (float(zoom[1]), float(zoom[0]))  # rows = y, columns = x after the transpose below
    slices = []
    for k in range(data.shape[2]):
        z = float((img.affine @ np.array([data.shape[0] / 2, data.shape[1] / 2, k, 1.0]))[2])
        s = Slice(np.ascontiguousarray(data[:, :, k].T), spacing, z, None, _stem(img_path))
        segmenter.add(s.image, np.ascontiguousarray(ours[:, :, k].T))
        slices.append(s)
    return Volume(slices, (1, 0, 0, 0, 1, 0), _stem(img_path))


def analyse_pairs(pairs: list[tuple[Path, Path]], log=None) -> tuple[CaseResult | None, dict]:
    """Same steps as case._analyse_case_once, each region from the series that shows it best."""
    seg = PrecomputedLabels()
    cache = _SegCache(seg)
    vols = []
    for img_p, seg_p in pairs:
        try:
            vols.append(load_pair(img_p, seg_p, seg))
        except Exception as e:  # one unreadable series must not stop the case
            if log:
                log(f"    a series could not be read ({type(e).__name__})")
    warnings: list[str] = []
    measures, qc, reasons, contrasts, used = {}, {}, Counter(), [], []
    regions_info, scan, best, n_slices = {}, [], None, 0
    for r, codes in L.REGIONS.items():
        ranked = []
        for vol in vols:
            nv = max((_visible(cache.get(vol, i)[0], codes) for i in range(len(vol.slices))), default=0)
            fs = is_fat_suppressed(SeriesInfo(description=vol.description))
            if not fs and nv:
                i_best = max(range(len(vol.slices)), key=lambda i: _visible(cache.get(vol, i)[0], codes))
                ratio = _fat_muscle_ratio(vol.slices[i_best].image, cache.get(vol, i_best)[0])
                fs = ratio == ratio and ratio < FAT_MUSCLE_MIN_RATIO
            ranked.append((nv >= MIN_REGION_MUSCLES[r], not fs, nv, series_score(vol.description), vol))
        if not ranked or max(x[2] for x in ranked) < MIN_REGION_MUSCLES[r]:
            regions_info[r] = None
            continue
        vol = max(ranked, key=lambda x: x[:4])[4]
        p = _region_pass(vol, cache, codes, warnings)
        if p["fat_suppressed"]:
            for m in L.ALL_MUSCLES:
                if m.code in codes:
                    qc[m] = QCResult(False, "only a fat-suppressed series shows this region: fat cannot be graded")
            regions_info[r] = {"series": vol.description, "slices": 0, "assessed": 0, "fat_suppressed": True}
            continue
        _aggregate(p["ffs"], codes, measures, qc, f"not reliably segmented ({r})",
                   z_of=lambda i, v=vol: v.slices[i].position_z, mreasons=p["mreasons"])
        reasons.update(p["reasons"]); contrasts += p["contrasts"]
        used += [c[0] for c in p["chosen"]]
        regions_info[r] = {"series": vol.description, "slices": len(p["chosen"]),
                           "assessed": len(p["ffs"]), "best": p["best"], "scan": p["scan"]}
        if r == "thigh":
            scan, best, n_slices = p["scan"], p["best"], len(vol.slices)
    if not any(regions_info.values()):
        return None, regions_info
    for m in L.ALL_MUSCLES:
        qc.setdefault(m, QCResult(False, f"{L.REGION[m.code]} not covered by any series"))
    method = {"segmentation": PrecomputedLabels.name, "regions": {k: v for k, v in regions_info.items() if v},
              "aggregation": "median fat fraction over the slices that best show each region"}
    res = _finalize(n_slices, scan, reasons, used, measures, qc, warnings, method, contrasts, best)
    res.scale = 1.0
    return res, regions_info


def diagnose_dseg(nifti_root, dseg_root, table: bool = True, as_json: bool = False, blind: bool = False,
                  log=print) -> int:
    """Print Table A (and/or the JSON) of every case. Screen only. Returns the number of cases."""
    import random

    cases = find_pairs(nifti_root, dseg_root)
    folders = sorted(cases)
    if blind:
        random.Random().shuffle(folders)
    key, k_of = [], Counter()
    for n_case, rel in enumerate(folders, 1):
        cid = f"C{n_case:03d}"
        disease = rel.parts[0].upper() if rel.parts else "?"  # folder names below may identify the patient
        k_of[disease] += 1
        key.append((cid, disease))
        log(f"\n[{cid if blind else f'{disease} case {k_of[disease]}'}] {len(cases[rel])} segmented series")
        res, info = analyse_pairs(cases[rel], log)
        if res is None:
            log("    no thigh, pelvis or leg muscles in the segmentations")
            continue
        for r, v in info.items():
            if not v:
                log(f"    {r:6}: not found in any series")
            elif v.get("fat_suppressed"):
                log(f"    {r:6}: only fat-suppressed series: not graded")
            else:
                log(f"    {r:6}: {v['slices']} slices used, {v['assessed']} muscles assessed"
                    + ("" if blind else f" (series '{v['series'][:28]}')"))
        for w in res.warnings:
            log(f"    WARNING: {w}")
        log(f"    -> {', '.join(f'{c.disease} {c.score:+.2f}' for c in res.candidates[:3]) or res.note}")
        if table:
            log(table_a(res, cid))
        if as_json:
            import json

            d = case_json(res, info, n_case)
            d["pipeline"] = "musclemap_mm_segment_dseg"
            log(json.dumps(d, indent=1))
    if not folders:
        log("No image with a matching <name>_dseg.nii.gz found (check the two folders have the same layout).")
    if blind and folders:
        _print_key(key, log)
    return len(folders)
