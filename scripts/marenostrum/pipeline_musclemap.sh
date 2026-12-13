#!/usr/bin/env bash
#SBATCH -A nct_404
#SBATCH --job-name=musclemap
#SBATCH --qos=acc_debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:00:00
#SBATCH --output=musclemap_%j.out


set -euo pipefail

MM_ROOT="/home/nct/nct01043"

VENV="$MM_ROOT/envs/MuscleMap"
MODEL="$MM_ROOT/musclemap_model/contrast_agnostic_wholebody_model.pth"
OUT_DIR="$MM_ROOT/casos-todos-sanos-OUTPUT"


source "$VENV/bin/activate"
# DICOM (.dcm) -> NIfTI (.nii.gz) for MuscleMap, same folder structure.  Usage: dicom_to_nifti.sh DICOM_DIR NIFTI_DIR
PATH="$(cd "$(dirname "$0")" && pwd)/venv/bin:$PATH"   # dcm2niix installed in the stage venv

find "$1" -type f -name '*.dcm' -printf '%h\n' | sort -u | while read -r d; do
  out="$2/${d#"$1"/}"; mkdir -p "$out"
  dcm2niix -z y -d 0 -f %s_%d -o "$MM_ROOT/$out" "$d"
done

IN_DIR="$MM_ROOT/$2"

[[ -f "$MODEL" && -f "${MODEL%.pth}.json" ]] || { echo "Model not found: $MODEL and ${MODEL%.pth}.json"; exit 1; }
find "$IN_DIR" -name '*.nii*' | sort | while read -r f; do
  out="$OUT_DIR/$(dirname "${f#"$IN_DIR"/}")"; mkdir -p "$out"
  mm_segment -i "$f" -o "$out" -c auto -m "$MODEL"
done
