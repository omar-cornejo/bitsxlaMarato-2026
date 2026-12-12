#!/usr/bin/env bash
# Run the pipeline in a sealed container: no network, read-only root
# filesystem, no tmpfs (so any write attempt fails loudly instead of hiding
# in /tmp), case folder mounted read-only. The report goes to stdout only.
#
#   scripts/run_sealed.sh SLICE.dcm SYNTHETIC_SEED [extra cli args]
set -euo pipefail
dcm=$(realpath "$1"); seed=$2; shift 2
docker run --rm \
  --network none \
  --read-only \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  -v "$(dirname "$dcm")":/case:ro \
  muscledecode run --dicom "/case/$(basename "$dcm")" --synthetic-seed "$seed" "$@"
