#!/usr/bin/env bash
# Run once on an MN5 login node, inside the copied mm_stage folder.
set -euo pipefail
module load "${PY_MODULE:-python/3.11}"
python3 -m venv venv && source venv/bin/activate
pip install --no-index --find-links wheelhouse -r musclemap/requirements.txt dcm2niix
