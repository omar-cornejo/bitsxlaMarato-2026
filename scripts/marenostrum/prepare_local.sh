#!/usr/bin/env bash
# Step 1, on a machine with internet (MN5 has none), from the repo root:
#   scripts/marenostrum/prepare_local.sh [STAGE_DIR, default ../mm_stage]
# then copy the folder to MN5:  rsync -a ../mm_stage/ <user>@<mn5 login>:mm_stage/
set -euo pipefail
S=${1:-../mm_stage}; PY=${PY_VER:-3.11}   # PY_VER: the Python of the MN5 module you will load
URL=https://zenodo.org/api/records/21929873/files   # MuscleMap whole-body model v1.4
PLAT=(--only-binary=:all: --python-version "$PY" --platform manylinux1_x86_64 --platform manylinux2014_x86_64
      --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64)
mkdir -p "$S/muscledecode/docs" "$S/muscledecode/models/musclemap"

# code: MuscleMap (for mm_segment) and ours, with the model weights found in models/ (see models/README.md)
rsync -a --exclude .git --exclude assets MuscleMap/ "$S/musclemap/"
rsync -a --exclude __pycache__ pyproject.toml requirements.txt muscledecode models "$S/muscledecode/"
for f in contrast_agnostic_wholebody_model.{pth,json}; do
  [[ -f "$S/muscledecode/models/musclemap/$f" ]] || curl -fL -A python-requests -o "$S/muscledecode/models/musclemap/$f" "$URL/$f/content"
done

# wheels: MuscleMap's environment (venv) and ours (venv_md: requirements.txt with the CUDA build of torch)
pip download -r MuscleMap/requirements.txt dcm2niix setuptools -d "$S/wheelhouse" "${PLAT[@]}"
grep -v -- '--extra-index-url' requirements.txt | sed 's/+cpu//' > "$S/muscledecode/requirements-mn5.txt"
pip download -r "$S/muscledecode/requirements-mn5.txt" setuptools -d "$S/wheelhouse_md" "${PLAT[@]}"

cp scripts/marenostrum/{README.md,setup_env_mn5.sh,dicom_to_nifti.sh,segment_musclemap.slurm,table_a.slurm,musclemap_summary.py,view_segmentation.py} "$S/"
echo "Ready: $S  ->  rsync -a $S/ <user>@<mn5 login>:mm_stage/"
