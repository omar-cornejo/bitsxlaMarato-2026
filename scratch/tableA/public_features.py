"""Features desde NIfTI públicos con máscaras ground-truth.

Se usan para:
- controles y rangos de normalidad,
- referencia pública de PCA.

No se usan para entrenar; el modelo v1 ya está entrenado.
"""

import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from config import CLASS_NAMES, METADATA_PATH, PUBLIC_ROOT
from dicom_io import body_crop
from features import compute_slice_records, aggregate_records

CASE_RE = re.compile(r"(THIGH_\d+)")


def find_public_pairs(root=PUBLIC_ROOT):
    root = Path(root).expanduser()
    pairs = []

    for img_path in sorted(root.glob("**/T1/*.nii.gz")):
        m = CASE_RE.search(img_path.name)
        if not m:
            continue
        case = m.group(1)

        dataset_dir = img_path.parent.parent
        label_path = dataset_dir / "Label" / f"{case}.nii.gz"

        if label_path.exists():
            pairs.append((str(img_path), str(label_path), case, dataset_dir.name))

    by_case = {}
    for p in pairs:
        by_case.setdefault(p[2], p)

    return sorted(by_case.values(), key=lambda x: x[2])


def load_metadata(path=METADATA_PATH):
    df = pd.read_csv(path, encoding="utf-8-sig")
    meta = {}
    for _, row in df.iterrows():
        meta[str(row["MRI sample"])] = {
            "dataset": str(row["Dataset"]),
            "phenotype": str(row["Phenotype"]),
            "age": str(row["Age"]),
            "sex": str(row["Gender"]),
        }
    return meta


def features_from_gt_case(img_path, lab_path, case_id, dataset, phenotype):
    img_nii = nib.as_closest_canonical(nib.load(img_path))
    lab_nii = nib.as_closest_canonical(nib.load(lab_path))

    img = img_nii.get_fdata(dtype=np.float32)
    lab = lab_nii.get_fdata().astype(np.int16)

    if img.ndim == 4:
        img = img[..., 0]
    if lab.ndim == 4:
        lab = lab[..., 0]

    if img.shape != lab.shape:
        raise ValueError(f"Shape mismatch: {img_path} {img.shape} vs {lab.shape}")

    zooms = np.abs(np.array(img_nii.header.get_zooms()[:2], dtype=np.float64))
    spacing = (float(zooms[0]), float(zooms[1]))
    dz = float(abs(img_nii.header.get_zooms()[2])) if img_nii.ndim >= 3 else 1.0

    records = []
    used = 0

    for z in range(lab.shape[2]):
        lab_slice = lab[:, :, z]
        if not ((lab_slice > 0) & (lab_slice < 12)).any():
            continue

        img_slice = img[:, :, z]
        _, _, midline, _ = body_crop(img_slice)

        records.extend(
            compute_slice_records(
                case_id=case_id,
                series="GT",
                slice_index=z,
                z=z * dz,
                img=img_slice,
                mask=lab_slice,
                conf_map=None,
                spacing=spacing,
                midline=midline,
                sequence="T1",
                assess_fat=True,
            )
        )
        used += 1

    coverage = {"series": "GT", "slices_used": used}
    rows = aggregate_records(
        records,
        case_id=case_id,
        series="GT",
        sequence="T1",
        assess_fat=True,
        coverage=coverage,
        group="public_gt",
    )

    return {
        "case_id": case_id,
        "dataset": dataset,
        "phenotype": phenotype,
        "rows": rows,
        "coverage": coverage,
        "source": "ground_truth",
    }


def public_features_all(root=PUBLIC_ROOT, metadata_path=METADATA_PATH, limit=None):
    meta = load_metadata(metadata_path)
    pairs = find_public_pairs(root)
    if limit:
        pairs = pairs[:limit]
    out = []

    for i, (img_path, lab_path, case, dataset) in enumerate(pairs, 1):
        info = meta.get(case, {})
        phenotype = info.get("phenotype", "Unknown")
        print(f"[public {i:02d}/{len(pairs)}] {case} | {dataset} | {phenotype}")
        try:
            out.append(
                features_from_gt_case(
                    img_path,
                    lab_path,
                    case_id=case,
                    dataset=dataset,
                    phenotype=phenotype,
                )
            )
        except Exception as exc:
            print(f"  ERROR: {case}: {type(exc).__name__}: {exc}")

    return out


def control_features(public_features, dataset="HuashanMyo"):
    """Controles de Huashan con labels de 11 músculos."""
    return [
        f for f in public_features
        if f["dataset"] == dataset and f["phenotype"] == "Control"
    ]
