#!/usr/bin/env bash
# Step 2, once, on an MN5 login node inside the copied mm_stage folder:  bash setup_env_mn5.sh
# Creates two environments (no internet needed, everything comes from the wheelhouses):
#   venv     MuscleMap's mm_segment + dcm2niix            venv_md  muscledecode (Table A, evaluate)
set -euo pipefail
module load "${PY_MODULE:-python/3.11}"
python3 -m venv venv
venv/bin/pip install --no-index --find-links wheelhouse setuptools -r musclemap/requirements.txt dcm2niix
venv/bin/pip install --no-index --no-deps --no-build-isolation -e musclemap      # the mm_segment command
python3 -m venv venv_md
venv_md/bin/pip install --no-index --find-links wheelhouse_md setuptools -r muscledecode/requirements-mn5.txt
venv_md/bin/pip install --no-index --no-deps --no-build-isolation -e muscledecode
mkdir -p muscledecode/docs
venv_md/bin/python -m muscledecode.cli weights
