"""Cases from MuscleMap segmentations computed elsewhere (mm_segment, e.g. on MareNostrum 5).

Input: the NIfTI images given to mm_segment (scripts/marenostrum/dicom_to_nifti.sh) and its
results, <name>_dseg.nii.gz, in a folder with the same layout (segment_musclemap.slurm):

    NIFTI_DIR/<disease>/<case>/<series>.nii.gz      DSEG_DIR/<disease>/<case>/<series>_dseg.nii.gz

Every folder that holds images is one case. The analysis is the one of the DICOM route
(case.analyse_regions): only the segmentation is read instead of computed. Differences: no
confidence per muscle (mm_segment saves labels only), no retry with an enlarged image for small
children and no TTA (the segmentation is fixed). Used by `muscledecode.cli diagnose/evaluate
--nifti ... --dseg ...`, which seals the process (read-only).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from muscledecode import labels as L
from muscledecode.case import (FAT_MUSCLE_MIN_RATIO, MIN_REGION_MUSCLES, CaseInput, _fat_muscle_ratio, _SegCache,
                               _visible, analyse_regions, wanted)
from muscledecode.dicomio.reader import Slice
from muscledecode.dicomio.series import IMAGE_SOPS, SeriesInfo, Volume, is_fat_suppressed

DSEG_SUFFIX = "_dseg.nii.gz"
AXIAL_IOP = (1, 0, 0, 0, 1, 0)  # slices are given in the usual DICOM axial orientation (see load_pair)


def _stem(p: Path) -> str:
    return p.name[: -len(".nii.gz")] if p.name.endswith(".nii.gz") else p.name[: -len(".nii")]


def find_pairs(nifti_root: str | Path, dseg_root: str | Path) -> dict[Path, list[tuple[Path, Path]]]:
    """{case folder relative to nifti_root: [(image, its _dseg)]}; images without a _dseg are skipped."""
    nifti_root, dseg_root = Path(nifti_root), Path(dseg_root)
    cases: dict[Path, list[tuple[Path, Path]]] = {}
    for img in sorted(list(nifti_root.rglob("*.nii.gz")) + list(nifti_root.rglob("*.nii"))):
        if "_dseg" in img.name:
            continue
        rel = img.parent.relative_to(nifti_root)
        seg = dseg_root / rel / (_stem(img) + DSEG_SUFFIX)
        if seg.is_file():
            cases.setdefault(rel, []).append((img, seg))
    return cases


class PrecomputedLabels:
    """Stands in for the segmenter: returns the mm_segment labels of the slice asked for.
    `second` (team UNet, optional) gives the second opinion on the thigh, as in the DICOM route."""

    name = "mm_segment results (_dseg.nii.gz)"

    def __init__(self, second=None):
        self.by_image: dict[int, np.ndarray] = {}
        self.second = second
        self.last_femur_px = 0  # no femur detection: the slice choice relies on the muscles found

    def add(self, image: np.ndarray, labels: np.ndarray) -> None:
        self.by_image[id(image)] = labels

    def predict(self, image, spacing, iop=None):
        return self.by_image[id(image)], {}  # {}: no confidence available


def load_pair(img_path: Path, seg_path: Path, segmenter: PrecomputedLabels) -> Volume:
    """Image + labels as a Volume of axial slices like DICOM ones: rows from anterior to posterior,
    columns from the patient's right to left, position_z towards the head (proximal)."""
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(str(img_path)))  # RAS: x to the right, y anterior, z up
    seg = nib.load(str(seg_path))
    if seg.shape[:3] != img.shape[:3] or not np.allclose(nib.as_closest_canonical(seg).affine, img.affine, atol=1e-3):
        from nibabel.processing import resample_from_to

        seg = resample_from_to(seg, (img.shape[:3], img.affine), order=0)  # nearest: labels stay labels
    seg = nib.as_closest_canonical(seg)
    data = np.asanyarray(img.dataobj).astype(np.float32)
    mm = np.asanyarray(seg.dataobj).astype(np.int32)
    data, mm = (a[..., 0] if a.ndim == 4 else a for a in (data, mm))
    ours = np.zeros(mm.shape, np.int16)
    for v in np.unique(mm[mm > 0]).tolist():
        ours[mm == v] = L.from_musclemap(int(v))  # e.g. 7182 -> right biceps femoris long head
    zoom = img.header.get_zooms()
    spacing = (float(zoom[1]), float(zoom[0]))  # (row, column) in mm

    def dicom_like(a2d):  # RAS slice (x, y) -> (rows posterior-wards, columns towards the left)
        return np.ascontiguousarray(a2d[::-1, ::-1].T)

    slices = []
    for k in range(data.shape[2]):
        z = float((img.affine @ np.array([data.shape[0] / 2, data.shape[1] / 2, k, 1.0]))[2])
        s = Slice(dicom_like(data[:, :, k]), spacing, z, None, _stem(img_path))
        segmenter.add(s.image, dicom_like(ours[:, :, k]))
        slices.append(s)
    return Volume(slices, AXIAL_IOP, _stem(img_path))


def analyse_pairs(pairs: list[tuple[Path, Path]], second=None, trace: dict | None = None,
                  age: float | None = None):
    """One case: each region from the segmented series that shows it best (like case.choose_series:
    enough muscles of the region, not fat-suppressed, most muscles, header-style name score).
    age is unknown for mm_segment results (no patient headers)."""
    seg = PrecomputedLabels(second)
    cache = _SegCache(seg)
    vols = []
    for img_p, seg_p in pairs:
        try:
            vols.append(load_pair(img_p, seg_p, seg))
        except Exception:  # one unreadable series must not stop the case
            continue

    def pick(region, codes):
        ranked = []
        for vol in vols:
            visible = [_visible(cache.get(vol, i)[0], codes) for i in range(len(vol.slices))]
            nv = max(visible, default=0)
            fs = is_fat_suppressed(SeriesInfo(description=vol.description))
            if nv and not fs:
                i = int(np.argmax(visible))
                ratio = _fat_muscle_ratio(vol.slices[i].image, cache.get(vol, i)[0])
                fs = ratio == ratio and ratio < FAT_MUSCLE_MIN_RATIO
            score = SeriesInfo(description=vol.description, sop=next(iter(IMAGE_SOPS))).score()
            ranked.append((nv >= MIN_REGION_MUSCLES[region], not fs, nv, score, vol))
        if not ranked or max(x[2] for x in ranked) < MIN_REGION_MUSCLES[region]:
            return None, None
        vol = max(ranked, key=lambda x: x[:4])[4]
        return vol.description, vol

    res, info = analyse_regions(pick, cache, PrecomputedLabels.name, trace, age)
    if res is not None:
        res.scale = 1.0
    return res, info


def dseg_cases(nifti_root: str | Path, dseg_root: str | Path, second=None,
               only: str | None = None) -> tuple[list[str], list[CaseInput]]:
    """Same output as case.dicom_cases: (top folders, cases). The top folder is the disease."""
    pairs = find_pairs(nifti_root, dseg_root)
    folders = sorted({rel.parts[0].upper() for rel in pairs if rel.parts and wanted(rel.parts[0], only)})
    cases, k_of = [], {}
    for rel in sorted(pairs):
        if not rel.parts or not wanted(rel.parts[0], only):
            continue  # folder names below the disease may identify the patient: never printed
        disease = rel.parts[0].upper()
        k_of[disease] = k_of.get(disease, 0) + 1
        cases.append(CaseInput(disease, k_of[disease], len(pairs[rel]),
                               lambda wrap=None, p=pairs[rel]: analyse_pairs(p, second), tta=False))
    return folders, cases


def diagnose_dseg(nifti_root, dseg_root, table: bool = True, as_json: bool = False, blind: bool = False,
                  only: str | None = None, tta: bool = False, pca: bool = False, log=print) -> int:
    """Deprecated compatibility entry point for `diagnose-dseg`.

    The unified command is `diagnose --nifti ... --dseg ...`; this wrapper keeps old scripts
    working and returns the number of cases found (0 means nothing was printed).
    """
    from muscledecode.case import diagnose_folder

    source = dseg_cases(nifti_root, dseg_root, only=only)
    if not source[1]:
        log("No image with a matching <name>_dseg.nii.gz found (check the two folders have the same layout).")
        return 0
    diagnose_folder(None, None, table=table, as_json=as_json, blind=blind, tta=tta, pca=pca,
                    source=source, log=log, pipeline="musclemap_mm_segment_dseg")
    return len(source[1])
