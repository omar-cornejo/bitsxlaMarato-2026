# Reproducibility

Everything needed to repeat the runs: environment, models, external data,
commands, compute, and the results obtained on synthetic and public data.

## Environment
- Development: Ubuntu 22.04, Python 3.10.12, CPU only (12 cores, 14 GB RAM), no GPU.
- Case runs: done by the team on their own machine, offline; the approved environment
  (MareNostrum 5) is pending confirmation with the mentors.
- Dependencies: `requirements.txt` (pinned: numpy 1.26.4, scipy 1.15.3, scikit-image 0.25.2,
  pydicom 3.0.2 + pylibjpeg decoders for JPEG Lossless/JPEG 2000 DICOM, torch 2.4.1+cpu,
  monai 1.4.0, matplotlib 3.10.9, pyyaml 6.0.2, pytest 9.2.0; scikit-learn 1.5.2 and
  nibabel for the public-data experiments only).
- Container: `Dockerfile` (python:3.10-slim, CPU, model weights copied in, offline flags set).

## Models
- **Segmentation: MuscleMap** (MIT licence), https://github.com/MuscleMap/MuscleMap.
  Cite: *MuscleMap: An Open-Source, Community-Supported Consortium for Whole-Body
  Quantitative MRI of Muscle*, J Imaging 2024;10:262, doi:10.3390/jimaging10110262.
  - Whole-body contrast-agnostic model v1.4 (2D UNet, 113 structures), Zenodo record
    21929873, files `contrast_agnostic_wholebody_model.pth` (105 MB) and `.json`. Preferred.
  - Thigh model, Zenodo record 19633000, `contrast_agnostic_thigh_model.pth` (104 MB) and `.json`. Fallback.
  - Weights are downloaded once by hand into `models/musclemap/` (not in git) and loaded with
    `torch.load(weights_only=True)`; a file that is not a real checkpoint is refused.
  - MuscleMap's own CLI (`mm_segment`) reads and writes NIfTI files on disk. To keep case data
    in memory, `muscledecode/segment/musclemap.py` re-implements its preprocessing (RAS
    orientation, resampling to the model spacing, non-zero normalisation, foreground crop with
    a 20-voxel margin, padding to 256, 2D gaussian sliding window) on numpy arrays.
- **Fat grading**: rule-based, no trained weights. T1 pseudo fat fraction per pixel between a
  lean-muscle reference and the subcutaneous-fat reference of each thigh; median over the
  slices that best show each region; peripheral-rim vs core distribution.
- **Pattern matching**: rule-based (`muscledecode/knowledge/classifier.py`) on the knowledge
  base `muscledecode/knowledge/patterns.yaml` (10 diseases, thigh + pelvis + lower leg, every
  entry with its references). No weights; nothing trained on case data.

## External data (all public, none of it patient data from the hackathon)
| Data | Use |
|---|---|
| Synthetic phantoms (`muscledecode/synthetic/`) | tests, public demo, end-to-end checks |
| BMD thigh MRI, 4 stages (control, early, intermediate, end), IDEAL in-phase, github.com/LHuysmans/3d-muscle-segmentation (`data/BMD`) | orientation check, grading progression |
| Folkhälsan subset (27 T1 thigh MRI with manual labels of 11 muscles) of github.com/Hirriririir/Multimodal-Multiethnic-Thigh-Muscle-MRI-analysis, release 1.0 | segmentation Dice, robustness to image quality |
| pydicom test file `JPEG-LL.dcm` (github.com/pydicom/pydicom-data) | JPEG Lossless decoding |

## Results

### Synthetic (200 phantoms, 20 per disease pattern, contours given)
Grading: weighted kappa 0.994, exact 97.4 %, ±1 grade 100 %. Pattern top-1 99 %, top-3 100 %.
0 omitted and 0 unsupported report findings. **Circular**: the phantoms are generated from the
same knowledge base the matcher uses, so this only checks the pipeline end to end.

### Public data: segmentation (Folkhälsan, 27 cases x 4 mid-thigh slices, T1, adults)
Dice of the in-memory MuscleMap whole-body segmentation vs manual labels (median [p25-p75]):

| AM | BL | VL | ST | RF | VM | VI | GR | SA | SM | BB | All |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.88 | 0.88 | 0.88 | 0.86 | 0.84 | 0.83 | 0.83 | 0.81 | 0.80 | 0.78 | 0.75 | **0.83** |

Identification rate (Dice >= 0.5): 90 %. The label-to-muscle correspondence of the dataset was
derived by majority overlap, which may favour Dice slightly.

### Public data: robustness to image quality (10 slices, same dataset)
| Transformation | Dice | mean change of muscle fat fraction | muscle ranking kept (Spearman) |
|---|---|---|---|
| original | 0.79 | - | - |
| rotation ±10° | 0.79 | 0.007 | 0.95-0.97 |
| resolution x0.6 | 0.79 | 0.007 | 0.97 |
| intensity gamma 0.7 / 1.4 | 0.79 | 0.023-0.026 | 0.98-0.99 |
| bias field ±25 % | 0.79 | 0.012 | 0.89 |
| noise 5 % / 10 % | 0.79 | 0.026 / 0.079 | 0.94 / 0.92 |
| blur (thick slices, partial volume) | 0.76 | 0.026 | 0.87 |

Resolution and orientation barely matter; strong noise inflates the fat fraction and thick
slices mix neighbouring muscles.

### Public data: T1 fat estimate vs Dixon fat fraction (`scripts/calibrate_dixon.py`)
HuashanMyo: T1 and IDEAL fat/water images of the same patient on the same grid, with manual
labels (61 patients, 3 mid-thigh slices each). Reference = Dixon F/(F+W) per muscle.

| Masks | Muscles | R^2 calibrated line | R^2 uncalibrated (y = x) | R^2 within patient (calibrated / uncalibrated) | Calibration | Within-patient ranking |
|---|---|---|---|---|---|---|
| manual (grading method only) | 1340 | **0.73** | 0.65 | 0.58 / 0.44 (slope 0.67) | PDFF = 0.97 x ours + 0.07 (bias -0.06, MAE 0.095) | Spearman median 0.56 |
| our segmentation (whole pipeline) | 1340 | **0.76** | 0.60 | **0.62** / 0.48 (slope 0.68) | PDFF = 0.97 x ours + 0.095 (bias -0.09, MAE 0.107) | Spearman median 0.59 (p25 0.05) |

How R^2 is defined: one point per muscle, side and patient (median of 3 mid-thigh slices); Dixon
reference = mean F/(F+W) in the manual mask eroded by 1 pixel. *Calibrated line*: least-squares fit
y = a x + b, R^2 = 1 - SS_res/SS_tot (= Pearson r^2). *Uncalibrated*: residuals from y = x.
*Within patient*: each patient's mean removed from x and y, so only differences between muscles of
the same patient count (what the pattern rules use); it is the demanding figure. The 1340 points are
not independent (about 22 per patient), so the global R^2 is partly driven by between-patient
severity. Reading: R^2 0.76 between patients and 0.62 within patient vs Dixon; we compress
differences between muscles (slope ~0.68), which the rule thresholds (tuned on our own measurements)
already absorb. R^2 > 0.5 in every setting: Mercuri-like grades from T1 are reported.

### Public data: grading across Becker muscular dystrophy stages (thigh + pelvis)
| Stage | median muscle fat fraction | mean grade | suggestion |
|---|---|---|---|
| control | 0.04 | 0.7 | none (no muscle clearly affected) |
| early | 0.11 | 1.2 | ranked list |
| intermediate | 0.24 | 2.1 | TPM3 0.70 / DMD 0.67 (tie, nothing against either) |
| end | 0.55 | 3.0 | ranked list |

The grading increases monotonically with stage. Becker is not in the knowledge base; its
posterior-predominant pattern is shared by several entries.

### Public data: learning and tuning (88 subjects with known diagnosis, T1 thigh)
Subjects: MRI_metadata.csv of the multi-ethnic dataset (17 healthy controls with enough muscles,
LGMDR2 28, LGMDR1 14, TTN-related 12 = TMD + HMERF + LGMDR10, DM2 9, IBM 7). Features: fat
fraction of each thigh muscle (relative to the patient's median) and its relative area.
Leave-one-patient-out (`scripts/public_learning.py evaluate`):

| Classifier (6 classes) | fat fraction only | + relative areas |
|---|---|---|
| majority class | 32 % (balanced chance 17 %) | 32 % |
| nearest centroid | 56 % | 53 % |
| logistic regression | 54 % (top-2 79 %) | 60 % |
| random forest | 55 % (top-2 82 %) | **66 %** (17/17 controls correct) |

Learning works when there are ~10 cases per class. It cannot be applied to the hackathon
diseases (none of them is in the public data, and there is one hackathon case per disease), so
the hackathon cases are classified by the knowledge-based engine, whose generic parameters were
tuned **on public data only** (`scripts/public_learning.py tune`):

- minimum fat-fraction difference for "A more affected than B": 0.04 (was 0.08);
- with it, TTN is in the top-3 of 58-78 % of TTN-related patients vs 5-6 % of other patients;
- subtracting a healthy baseline per muscle did not help (kept off: negative result).

### Public data: healthy controls as reference
- Pattern gate: a selective pattern requires >= 2 thigh muscles above the healthy 95th
  percentile + 0.03 (controls left out of their own reference): **100 % of controls without a
  pattern, 79 % of patients with one** (Youden 0.79), vs 71 % / 79 % for a fixed threshold.
- Relative muscle size (share of the muscle area of the thigh, same slice): atrophy below 0.5x
  and enlargement above 1.8x of the healthy median (and beyond P10/P90) flag 1.8 % of muscles in
  controls vs 21 % in patients. Literature volume signs (SEPN1, SMA, LMNA, RYR1, TTN, LAMA2) were
  added to the knowledge base. Calf pseudohypertrophy cannot be assessed (no public leg normative).
- References: `muscledecode/knowledge/normative_t1.json`, `normative_area_t1.json` (aggregates only).
- The healthy references are **adults**; no public paediatric T1 muscle MRI was found.

### Public data: what did NOT work, and how much evidence the rules need
- **STIR instead of T1** (regions only acquired fat-suppressed): on 23 public patients with
  aligned T1 + STIR and manual labels, a STIR signal-drop index does not track T1 fat fraction
  (within-patient Spearman median -0.13; diseased muscle is often bright on STIR from oedema).
  Fat-suppressed series stay excluded.
- **Subtracting a healthy baseline per muscle**: no gain (removed).
- **Minimum evidence**: removing muscles at random from public patients, the rules are at chance
  with <= 8 different muscles (TTN top-3: 15 % of TTN patients vs 14 % of others), 35 % vs 10 %
  with 10, 58 % vs 5 % with all. A suggestion now requires >= 10 different muscles (sides merged);
  otherwise the system abstains ("evidence insufficient"). Results report coverage and accuracy
  on answered cases separately.

### Small children: image enlargement before segmentation
MuscleMap was trained on adults. Public T1 slice shrunk to simulate a small child: 22 muscles
found at normal size; at 0.45x size 0 muscles at scale 1 and 22 at scale 1.6 (scale 2.2 hurts at
adult size: 9). The pipeline retries at x1.6 then x2.2 only when fewer than 16 muscles are
assessed; simulated child, end to end: 34 muscles assessed (26/26 thigh).

### Expert example shared by the organisers
An expert description (dystrophinopathy) converted by hand to grades: the engine ranks DMD first;
the expert also ruled out COL6 and LAMA2 using calf pseudohypertrophy, which we cannot measure.

### Hackathon cases (run by the team, aggregate only)
9 patients, one per disease (SEPN1 folder empty). Successive runs, same 9 cases:

| Version | analysed / no suggestion | top-1 | top-3 |
|---|---|---|---|
| thigh only | 8 / 3 | 0 % | 25 % |
| + pelvis and leg, fat-suppressed series excluded | 7 / 2 (+2 without any region) | 14 % | 29 % |
| + parameters tuned on public data, volume | 7 / 2 (+2) | 0 % | 29 % |
| + enlargement for small children, healthy-range gate | 9 / 3 | 0 % | 33 % |
| + abstain below 10 different muscles | 9 / 4 abstentions | 0 % | 33 % (60 % on the 5 answered) |
| + Myo-Guide key signs, intramuscular gradient (final) | 9 / 4 abstentions | 11 % (**20 % on the 5 answered**) | 33 % (**60 % on the 5 answered**) |

Final version: the system gives a suggestion in 5/9 cases and abstains in 4 (2 with too few
gradable muscles, mostly because the region was only acquired fat-suppressed; 2 stopped by the
healthy-range gate: fewer than 2 thigh muscles beyond the healthy adult range). On the 5 answered
cases the true disease is first in 1 (20 %) and in the top-3 in 3 (60 %, approximate 95 % CI 15-95 %).
Chance: 10 % top-1, 30 % top-3. With 7 analysable cases one case is 14 points: none of these
differences is meaningful. Main limits seen on these cases: leg series fat-suppressed (STIR/TIRM)
in 4/7, 4/9 patients with too few muscles found (small children: addressed by the enlargement
retry, result pending), adult references, no expert grades to validate the grading.

### Healthy children
The no-pattern gate was validated on 17 healthy **adults** (leave-one-out: 17/17 without suggestion);
no public muscle MRI of healthy children could be found (largest cohort, 208 typically developing
children 0-15 y with lower-leg T1/Dixon, Chow et al. J Anat 2024 / Bolsterlee et al. PNAS 2025, is
available only on request). Published values: Dixon fat fraction of thigh muscles in 20 healthy boys
4-17 % (Neuromuscul Disord 2016, IDEAL-CPMG vs Dixon), soleus 4.9 % (IQR 4.1-6.2) in 19 healthy boys;
28/31 healthy boys show Mercuri grade 1 in gluteus maximus on T1 (AJR 2015, considered normal).
With our Dixon calibration (PDFF ~ 0.97 x ours + 0.095) a 17 % PDFF is ~0.08 on our scale: below
the gate threshold (adult P95 + 0.03) of 11/13 thigh muscles, at the limit for rectus femoris (0.07)
and sartorius (0.08). Expected behaviour on a healthy child: no suggestion (the gate is
conservative), at the cost of missing very mild involvement (2 of the 9 hackathon patients were
stopped by the gate). `evaluate` treats a folder named healthy/control/sanos as healthy controls,
where the right answer is no suggestion, and reports them apart from the confusion matrix.

**Result on the hackathon healthy children** (2 children aged 1 and 5, run by the team, aggregate
only): 3 studies, 1 without any thigh, pelvis or leg series; of the 2 analysed, **1 without
suggestion after a full assessment (correct) and 1 false positive**. The no-pattern gate, validated
on adults (17/17), does not fully transfer to young children: this is the domain shift expected
from adult references. Cause under review by the team in the approved environment.

## Commands
```bash
.venv/bin/python -m pytest                                    # 46 tests, incl. no-write / no-network
.venv/bin/python scripts/demo_synthetic.py                    # synthetic figures + metrics
.venv/bin/python scripts/validate_public_thigh.py <Folkhalsan dir> --cases 27 --slices 4 --robust-cases 10
.venv/bin/python scripts/calibrate_dixon.py <HuashanMyo dir> --seg --dseg <mm_segment OUT_DIR>   # OUT_DIR: segment_musclemap.slurm with IN_DIR=<HuashanMyo dir>/T1
.venv/bin/python scripts/public_learning.py extract --data <public dir> --meta MRI_metadata.csv --out feats.json
.venv/bin/python scripts/public_learning.py evaluate --feats feats.json --area
.venv/bin/python scripts/public_learning.py tune --feats feats.json
.venv/bin/python scripts/public_learning.py normative-area --feats feats.json --out muscledecode/knowledge/normative_area_t1.json
.venv/bin/python -m muscledecode.cli evaluate --dir <cases root> --summary-only   # team only, case data
scripts/run_sealed.sh <slice.dcm> <seed> --text               # sealed container run
```

## Compute (CPU, 12 cores)
- MuscleMap whole-body model: about 3 s per slice.
- One case (thigh + pelvis + lower leg, series choice included): about 3-5 min.
- Public validation (108 slices + robustness): about 10-15 min. Synthetic demo: about 1 min.
