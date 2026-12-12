# MuscleDecode — bitsxlaMarató 2026

Prototype that helps specialists describe the pattern of muscle involvement
on thigh MRI in children with rare neuromuscular diseases.

![Synthetic demo](synthetic/demo_COL6.png)

*All images in this repository are synthetic phantoms. No patient data.*

## Inputs and outputs

| | |
|---|---|
| **Input** | One axial T1 DICOM slice of both thighs (read-only) + a muscle label map (from the segmentation model, or expert contours) |
| **Output** | Per muscle and side: Mercuri grade 0-4 or *unable to assess* with the reason; intramuscular distribution (peripheral rim vs central); list of relatively preserved muscles; ranked **pattern suggestions** (10 diseases) with the evidence for and against each; structured report (JSON + text) where every sentence cites the finding ids, label, slice and measured values behind it; overlay of contours coloured by grade |

13 muscles per side: RF, VL, VI, VM, SA, GR, AL, AB, AM, SM, ST, BL, BB
(`muscledecode/labels.py`; mapping from MuscleMap label ids included).

## From measurements to suggested patterns

`muscledecode/knowledge/patterns.yaml` encodes the thigh patterns reported in
the reference literature for **DMD, COL6, LAMA2, LMNA, SEPN1, RYR1, TPM3, TTN,
SMA and TK2**: involved, spared and early muscles, key contrasts (e.g. the
semitendinosus sign in TTN, sartorius vs gracilis in SEPN1, the trefoil with
single fruit in DMD) and intramuscular signs (outside-in rim of the vastus
lateralis and central shadow of the rectus femoris in COL6), each with its
references.

`muscledecode/knowledge/classifier.py` ranks the patterns with transparent,
relative checks (is A more affected than B on this patient?), so the result
does not depend on overall severity. Every check is linked to the findings
behind it. The output is a **suggestion for the specialist, never a
diagnosis**; slices with no muscle beyond Mercuri 1 get no suggestion.

## Status

| Phase | State |
|---|---|
| F0 skeleton, sealed run, synthetic phantoms, tests | done |
| F1 segmentation with a public model | next |
| F2 grading + unable-to-assess rules | first version (T1 pseudo fat fraction, rim/core) |
| F3 traceable report + viewer | report done, viewer pending |
| F4 evaluation on real cases (run by the team in the approved environment) | pending |
| F5 literature patterns -> suggested diagnoses | first version (10 diseases) |

Synthetic results (200 phantoms, 20 per disease pattern, contours given):
grading weighted kappa 0.991, exact 96.3 %, ±1 grade 100 %; pattern top-1
97 %, top-3 100 %; 0 omitted and 0 unsupported findings
(`synthetic/metrics_synthetic.json`). **The phantoms are generated from the
same knowledge base the matcher uses**, so this only checks the pipeline end
to end. Real paediatric MRI will be much harder.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
git config core.hooksPath scripts/hooks      # blocks DICOM/NIfTI/weights/images from commits
.venv/bin/python -m pytest                   # includes the no-write / no-network test
.venv/bin/python scripts/demo_synthetic.py   # figures + reports into synthetic/
```

Sealed run (no network, read-only filesystem):

```bash
docker build -t muscledecode .
scripts/run_sealed.sh path/to/slice.dcm <seed> --text
```

## Layout

```
muscledecode/
  dicomio/    read-only DICOM -> numpy in memory
  segment/    segmenter interface (F1 model goes here)
  grade/      fat infiltration per muscle -> Mercuri
  qc/         unable-to-assess rules, burned-in text check
  report/     deterministic traceable report
  eval/       Dice, identification rate, weighted kappa, omitted/unsupported
  synthetic/  procedural phantoms + synthetic DICOM
  security/   runtime guard: blocks disk writes and network
  app/        in-memory rendering (viewer in F3)
tests/        pytest suite
scripts/      demo, sealed run, git hooks
```

See [SECURITY.md](SECURITY.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
