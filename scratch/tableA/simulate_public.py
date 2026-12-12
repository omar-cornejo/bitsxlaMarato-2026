"""Convierte casos públicos NIfTI (imagen) a carpetas DICOM sintéticas.

Sirve para simular el contrato de entrada del held-out. No usa datos locales
ni guarda máscaras; los DICOM sintéticos van a /tmp/opencode.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from public_features import find_public_pairs


DEFAULT_SPEC = {
    "HMERF": 2,
    "LGMDR2": 3,
    "LGMDR1": 2,
    "DM2": 2,
    "IBM": 1,
    "TMD": 1,
    "Control": 2,
}


def load_public_features(path="artifacts/public_features.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def select_cases(public, spec=None):
    spec = spec or DEFAULT_SPEC
    by_pheno = {}
    for case in public:
        by_pheno.setdefault(str(case.get("phenotype")), []).append(case)
    selected = []
    for pheno, n in spec.items():
        cases = sorted(by_pheno.get(pheno, []), key=lambda c: str(c["case_id"]))
        selected.extend(cases[:n])
    return selected


def convert_nifti(img_path, out_dir, case_id):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = nib.as_closest_canonical(nib.load(str(img_path)))
    data = img.get_fdata(dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Se esperaba un volumen 3D: {data.shape}")

    affine = np.asarray(img.affine, dtype=float)
    # NIfTI usa RAS+; DICOM usa LPS.
    lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine
    row_dir = lps[:3, 0] / max(np.linalg.norm(lps[:3, 0]), 1e-8)
    col_dir = lps[:3, 1] / max(np.linalg.norm(lps[:3, 1]), 1e-8)
    normal = np.cross(row_dir, col_dir)
    slice_step = lps[:3, 2]
    row_spacing = float(np.linalg.norm(lps[:3, 0]))
    col_spacing = float(np.linalg.norm(lps[:3, 1]))
    slice_thickness = float(np.linalg.norm(slice_step))

    lo, hi = np.percentile(data[data != 0], [1, 99]) if np.any(data != 0) else (0.0, 1.0)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(data)), float(np.nanmax(data))
    if hi <= lo:
        hi = lo + 1.0

    study_uid = generate_uid()
    series_uid = generate_uid()
    for k in range(data.shape[2]):
        pixel = np.clip((data[:, :, k] - lo) / (hi - lo), 0, 1)
        pixel = (pixel * 65535).astype(np.uint16)

        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.Modality = "MR"
        ds.PatientName = "ANON"
        ds.PatientID = case_id
        ds.PatientBirthDate = ""
        ds.StudyDescription = "SIMULATED_PUBLIC"
        ds.SeriesDescription = "T1_TSE_AX"
        ds.ProtocolName = "T1_TSE_AX"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "M", "ND"]
        ds.SeriesNumber = 1
        ds.InstanceNumber = k + 1
        ds.Rows, ds.Columns = pixel.shape
        ds.PixelSpacing = [row_spacing, col_spacing]
        ds.SliceThickness = slice_thickness
        ds.ImageOrientationPatient = [*row_dir.tolist(), *col_dir.tolist()]
        ds.ImagePositionPatient = (lps[:3, 3] + k * slice_step).tolist()
        ds.SliceLocation = float(ds.ImagePositionPatient[2])
        ds.PixelRepresentation = 0
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelData = pixel.tobytes()
        ds.RescaleSlope = 1.0
        ds.RescaleIntercept = 0.0

        ds.save_as(out_dir / f"slice_{k:04d}.dcm", write_like_original=False)

    return {
        "case_id": case_id,
        "slices": int(data.shape[2]),
        "shape": tuple(int(x) for x in data.shape),
        "spacing": (row_spacing, col_spacing, slice_thickness),
        "normal_z": float(normal[2]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/opencode/heldout_sim")
    ap.add_argument("--features", default="artifacts/public_features.pkl")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    public = load_public_features(args.features)
    selected = select_cases(public)
    if args.limit:
        selected = selected[: args.limit]

    pairs = {p[2]: p for p in find_public_pairs()}
    out_root = Path(args.out)
    for i, case in enumerate(selected, 1):
        case_id = str(case["case_id"])
        pheno = str(case.get("phenotype"))
        pair = pairs.get(case_id)
        if not pair:
            print(f"[{i}/{len(selected)}] SKIP {case_id}: sin imagen pública")
            continue
        img_path, _lab_path, _case, _dataset = pair
        folder = out_root / f"{pheno}_{case_id}"
        info = convert_nifti(img_path, folder, case_id=f"{pheno}_{case_id}")
        print(f"[{i}/{len(selected)}] {pheno} {case_id}: {info['slices']} cortes -> {folder}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
