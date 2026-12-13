#!/usr/bin/env bash
# DICOM -> NIfTI -> MuscleMap segmentation in one job (dicom_to_nifti.sh + segment_musclemap.slurm).
#   sbatch --account=<account> pipeline_musclemap.sh DICOM_DIR NIFTI_DIR
# Relative paths are taken from MM_ROOT (default: $HOME). Writes <name>_dseg.nii.gz to OUT_DIR with the
# same folder layout. Override with environment variables: MM_ROOT, VENV, MODEL, OUT_DIR.
#SBATCH --job-name=musclemap
#SBATCH --qos=acc_debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:00:00
#SBATCH --output=musclemap_%j.out
set -euo pipefail
[[ $# -eq 2 ]] || { echo "Usage: sbatch --account=<account> $0 DICOM_DIR NIFTI_DIR"; exit 2; }

MM_ROOT=${MM_ROOT:-$HOME}
VENV=${VENV:-$MM_ROOT/envs/MuscleMap}
MODEL=${MODEL:-$MM_ROOT/musclemap_model/contrast_agnostic_wholebody_model.pth}
OUT_DIR=${OUT_DIR:-$MM_ROOT/casos-todos-sanos-OUTPUT}
abs() { [[ $1 = /* ]] && echo "$1" || echo "$MM_ROOT/$1"; }
DICOM_DIR=$(abs "$1"); IN_DIR=$(abs "$2")

source "$VENV/bin/activate"   # mm_segment and dcm2niix (pip install dcm2niix) live in this venv
command -v dcm2niix >/dev/null || { echo "dcm2niix not found in $VENV"; exit 1; }
[[ -f "$MODEL" && -f "${MODEL%.pth}.json" ]] || { echo "Model not found: $MODEL and ${MODEL%.pth}.json"; exit 1; }

# 1. DICOM (.dcm) -> NIfTI (.nii.gz), same folder layout (names: <series number>_<series description>)
find "$DICOM_DIR" -type f -name '*.dcm' -printf '%h\n' | sort -u | while read -r d; do
  rel=${d#"$DICOM_DIR"}; rel=${rel#/}
  out="$IN_DIR${rel:+/$rel}"; mkdir -p "$out"
  dcm2niix -z y -d 0 -f %s_%d -o "$out" "$d"
done

# 2. MuscleMap segmentation of every NIfTI
find "$IN_DIR" -name '*.nii*' | sort | while read -r f; do
  rel=$(dirname "${f#"$IN_DIR"/}")
  out="$OUT_DIR"; [[ $rel != . ]] && out="$OUT_DIR/$rel"; mkdir -p "$out"
  mm_segment -i "$f" -o "$out" -c auto -m "$MODEL"
done
