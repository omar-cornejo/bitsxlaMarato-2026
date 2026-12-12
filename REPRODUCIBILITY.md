# Reproducibility (draft, completed in F6)

## Environment
- Development: Ubuntu 22.04, Python 3.10.12, CPU only (12 cores, 14 GB RAM).
- Case runs: approved environment (MareNostrum 5, to be confirmed with the mentors).
- Dependencies: `requirements.txt` (pinned). Container: `Dockerfile` (python:3.10-slim, CPU).

## Models
- Segmentation: none yet (F1; candidate MuscleMap, MIT licence, weights must be pre-downloaded).
- Grading and pattern matching are rule-based, no trained weights.
- Knowledge base: `muscledecode/knowledge/patterns.yaml`, from the reference articles listed in it.

## External datasets
- None used yet. Candidates: MyoSegmenTUM (osf.io/svwa7), multi-ethnic thigh MRI
  (github.com/Hirriririir/Multimodal-Multiethnic-Thigh-Muscle-MRI-analysis).

## Commands
```bash
.venv/bin/python -m pytest
.venv/bin/python scripts/demo_synthetic.py
scripts/run_sealed.sh <slice.dcm> <seed> --text
```

## Compute
- Synthetic demo (53 slices): a few seconds on CPU.
