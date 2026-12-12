"""List the muscles MuscleMap found in each case, with their size.

For every <name>_dseg.nii.gz under OUT_DIR it prints one table and saves it
as <name>_muscles.csv next to the segmentation.

    python musclemap_summary.py OUT_DIR MODEL_JSON

MODEL_JSON is contrast_agnostic_wholebody_model.json, the file next to the
model .pth: it holds the name of every label id.
"""
import csv, json, sys
from pathlib import Path

import nibabel as nib
import numpy as np

out_dir, model_json = Path(sys.argv[1]), sys.argv[2]
names = {e["value"]: e for e in json.load(open(model_json))["labels"]}

for seg_path in sorted(out_dir.rglob("*_dseg.nii.gz")):
    seg = nib.load(seg_path)
    lab = np.asarray(seg.dataobj).astype(int)                # label id per voxel, 0 = background
    cm3 = float(np.prod(seg.header.get_zooms()[:3])) / 1000  # volume of one voxel
    rows = []
    for i in np.unique(lab[lab > 0]).tolist():
        e = names.get(i, {})
        mask = lab == i
        rows.append({"label": i, "side": e.get("side", ""), "structure": e.get("anatomy", "unknown"),
                     "region": e.get("region", ""), "slices": int(mask.any(axis=(0, 1)).sum()),
                     "volume_cm3": round(mask.sum() * cm3, 2)})
    thigh = sum(7101 <= r["label"] <= 7222 for r in rows)  # the 13 thigh muscles x 2 sides (not patella)
    print(f"\n{seg_path.relative_to(out_dir)}: {lab.shape[2]} slices, {thigh}/26 thigh muscles found")
    for r in rows:
        print(f"  {r['label']:5d}  {r['side']:6s} {r['structure']:32s} {r['volume_cm3']:8.1f} cm3  in {r['slices']} slices")
    with open(seg_path.with_name(seg_path.name.replace("_dseg.nii.gz", "_muscles.csv")), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "side", "structure", "region", "slices", "volume_cm3"])
        w.writeheader(); w.writerows(rows)
