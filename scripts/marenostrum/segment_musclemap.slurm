#!/bin/bash
# VENV=<your venv> MODEL=<folder>/contrast_agnostic_wholebody_model.pth IN_DIR=<nifti folder> OUT_DIR=<output folder> \
#   sbatch --account=<account> segment_musclemap.slurm        (the model .json must sit next to the .pth)
#SBATCH --job-name=musclemap
#SBATCH --qos=acc_debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=01:00:00
#SBATCH --output=musclemap_%j.out
set -euo pipefail
if [[ -n "${PY_MODULE:-}" ]]; then module load "$PY_MODULE"; fi   # the module you used to create the venv
source "$VENV/bin/activate"
[[ -f "$MODEL" && -f "${MODEL%.pth}.json" ]] || { echo "Model not found: $MODEL and ${MODEL%.pth}.json"; exit 1; }
find "$IN_DIR" -name '*.nii*' | sort | while read -r f; do
  out="$OUT_DIR/$(dirname "${f#"$IN_DIR"/}")"; mkdir -p "$out"
  mm_segment -i "$f" -o "$out" -c auto -m "$MODEL"
done
