#!/usr/bin/env bash
# Run from the repo root on a machine with internet (MN5 has none). Then rsync ../mm_stage/ to MN5.
set -euo pipefail
S=${1:-../mm_stage}; URL=https://zenodo.org/api/records/21929873/files   # whole-body model v1.4
mkdir -p "$S/models"
rsync -a --exclude .git --exclude assets MuscleMap/ "$S/musclemap/"
for f in contrast_agnostic_wholebody_model.{pth,json}; do curl -fL -A python-requests -o "$S/models/$f" "$URL/$f/content"; done
pip download -r MuscleMap/requirements.txt dcm2niix -d "$S/wheelhouse" --only-binary=:all: --python-version "${PY_VER:-3.11}" \
  --platform manylinux1_x86_64 --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64
cp scripts/marenostrum/{setup_env_mn5.sh,segment_musclemap.slurm,dicom_to_nifti.sh} "$S/"
