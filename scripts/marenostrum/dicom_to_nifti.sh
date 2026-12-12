#!/usr/bin/env bash
# DICOM (.dcm) -> NIfTI (.nii.gz) for MuscleMap, same folder structure.  Usage: dicom_to_nifti.sh DICOM_DIR NIFTI_DIR
set -euo pipefail
PATH="$(cd "$(dirname "$0")" && pwd)/venv/bin:$PATH"   # dcm2niix installed in the stage venv
find "$1" -type f -name '*.dcm' -printf '%h\n' | sort -u | while read -r d; do
  out="$2/${d#"$1"/}"; mkdir -p "$out"
  dcm2niix -z y -d 0 -f %s_%d -o "$out" "$d"
done
