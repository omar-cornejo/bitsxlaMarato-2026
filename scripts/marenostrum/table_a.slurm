#!/bin/bash
# Step 4, inside mm_stage: Table A of every case (blind), analysed in memory. Two sources:
#   from DICOM, segmented here on the GPU:  DICOM_DIR=<cases> sbatch --account=<account> table_a.slurm
#   from mm_segment results (step 3b):     NIFTI_DIR=<nifti> DSEG_DIR=<dseg> sbatch --account=<account> table_a.slurm
# The folders hold <disease>/<case>/...  Extra options: ARGS="--json --only dmd,lmna"
# Result: muscledecode/docs/tabla_a_<job id>.txt (the job log, with errors only, is next to it).
#SBATCH --job-name=tabla_a
#SBATCH --qos=acc_debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=muscledecode/docs/tabla_a_%j.log
set -euo pipefail
if [[ -n "${PY_MODULE:-}" ]]; then module load "$PY_MODULE"; fi
source venv_md/bin/activate
if [[ -n "${DICOM_DIR:-}" ]]; then SRC=(--dir "$(realpath "$DICOM_DIR")" --device cuda)
elif [[ -n "${NIFTI_DIR:-}" && -n "${DSEG_DIR:-}" ]]; then SRC=(--nifti "$(realpath "$NIFTI_DIR")" --dseg "$(realpath "$DSEG_DIR")")
else echo "Set DICOM_DIR, or NIFTI_DIR and DSEG_DIR"; exit 1; fi
cd muscledecode
# shellcheck disable=SC2086
python -m muscledecode.cli diagnose "${SRC[@]}" --blind --table ${ARGS:-} --out "docs/tabla_a_${SLURM_JOB_ID}.txt" > /dev/null
