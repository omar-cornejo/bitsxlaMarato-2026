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
| Same release, full set (88 T1 thigh MRI with phenotype; MRI_metadata.csv in the repo root) | learning experiments, tuning, healthy references, predictor validation |
| Myo-Guide, expert Mercuri grades of 976 patients with 10 MDs (Verdu-Diaz et al. Neurology 2020; Zenodo 4104578, `Dryad data.xlsx`, md5 3b3a337a4904046842a67c0f2a113917, CC0) | sign mining and validation (deterministic half/half split), predictor validation |
| Lin et al. Chin Med J 2018;131:1472, table 2 (25 paediatric LMNA profiles; PDF in `docs/Información/lmna/`) | paediatric LMNA key validation |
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

### Public data: implausible contours -> unable to assess (`muscledecode/qc/rules.py`)
Folkhälsan, 27 cases x 4 mid-thigh slices, 2319 MuscleMap contours compared with the manual labels
(`scripts/qc_contours_public.py`; precision = share of the contour on the right manual muscle; grade measured on our contour vs on
the manual contour, same image and method).

| Rule | Contours flagged (beyond the 20 mm² area rule) | Flagged: mostly on another muscle | Flagged: grade differs from manual contour | Rest: same two figures |
|---|---|---|---|---|
| interior after 1-px erosion < 40 % (thin, partial volume) | 27 / 2297 (1.2 %) | 44 % | 75 % (mean error 0.94 grades) | 4.4 % / 25 % (0.26) |
| largest piece < 60 % (fragmented) | 2 / 2319 | - | - | too rare to validate; safety net |

Only 16 of the thin contours had a manual reference: the effect is large but the sample is small.
Thigh only; the rules are geometric and apply unchanged to pelvis and lower leg (no public labels there).
The report and the overlay now keep the specific reason (e.g. `?2M` = the two segmentation models
disagree, `?PV` = thin contour); Table A status codes are unchanged (`low_conf`).

### Public data: second opinion in small children (`scripts/second_opinion_child_public.py`)
Folkhälsan, 10 mid-thigh slices; "child" = adult anatomy shrunk inside the same field of view.
Thigh muscles not graded because MuscleMap and the team UNet disagree (Dice < 0.5):

| | adult | child 0.5x | child 0.65x |
|---|---|---|---|
| UNet on the whole field of view (before) | 7 % | 84 % | 33 % |
| UNet with the same enlargement as MuscleMap (after) | 7 % | 10 % | 11 % |

Before, in small children the second opinion blocked most thigh muscles (seen on a real case: few
thigh muscles assessed although many were visible).

### Public data: what did NOT work, and how much evidence the rules need
- **STIR instead of T1** (regions only acquired fat-suppressed): on 23 public patients with
  aligned T1 + STIR and manual labels, a STIR signal-drop index does not track T1 fat fraction
  (within-patient Spearman median -0.13; diseased muscle is often bright on STIR from oedema).
  Fat-suppressed series stay excluded.
- **Subtracting a healthy baseline per muscle**: no gain (removed).
- **Empirical sign-rarity weights (Stage B)**: weighing each contrast by 1 - (its
  measured prevalence across the 975 public Myo-Guide patients, `scripts/mine_signs.py
  weights`) instead of by the profile count was tested in two forms. Applied to all
  contrasts: LMNA 1st-place overflow 15.6 -> 12.0 % and SEPN1 13.3 -> 12.4 % but LAMA2
  0.8 -> 2.6 % (its AL-anchored keys are the rarest signs in the corpus and became ~3x
  heavier than the other profiles' keys) and Lin 2018 top-3 64 -> 60 % (paediatric key
  BL>BB halved in weight). Applied to the affected-vs-spared grid only, keeping the
  profile count for the curated keys: LAMA2 0.8 -> 1.1 %, TK2 5.2 -> 5.6 %, COL6
  9.8 -> 11.0 %, TPM3 12.3 -> 13.3 %, SEPN1 13.3 -> 12.2 %, LMNA 15.6 -> 15.1 % - a
  reshuffle of first places (total 758 -> 759), no net gain. Dropped; the profile-count
  weights stay. The Stage A re-mining of the key signs is what removed the generic
  first places, so there was little left for frequency weighting to fix.
- **Minimum evidence**: removing muscles at random from public patients, the rules are at chance
  with <= 8 different muscles (TTN top-3: 15 % of TTN patients vs 14 % of others), 35 % vs 10 %
  with 10, 58 % vs 5 % with all. A suggestion now requires >= 10 different muscles (sides merged);
  otherwise the system abstains ("evidence insufficient"). Results report coverage and accuracy
  on answered cases separately.

### Public data: making the 10-disease predictor specific (2026-12)
The LAMA2, LMNA and TK2 profiles ranked first for 17-22 % of patients WITHOUT those diseases.
Diagnosis (`scripts/mine_signs.py why`, on the 975 Myo-Guide patients): their key signs were the
generic posterior-thigh contrasts shared by most dystrophies - e.g. AM>GR holds in 67-89 % of the
other public MDs, SOL>TA in 76-88 % (CAPN/FKRP/OPMD), ST>VI in 31-58 %, GMX>IL in 78 % of
dystrophinopathy. Fixes, each backed by the cited paper and by sign frequencies in the public data
(never on the hackathon cases):

- **LAMA2** (Tan 2021, 17 patients: AM/GMX/BB/BL/RF/VI/VL grade 4, VM/ST 3, SM/SA 2, GR 1,
  **AL 0**; central in VL/RF/BL): keys now the anterior-thigh-vs-adductor-longus contrasts
  VL/VI/VM/RF/AM > AL (2-52 % in the other public MDs), LGMDR23 early = AM + long head of biceps,
  core distribution VL/RF/BL; the generic SOL>TA and BL>BB keys were dropped.
- **TK2** (J Neurol 2022: SA + GR with GMX, quadriceps spared; CBN 2026: AM in childhood onset):
  keys now SA>AL (0-19 % elsewhere), GR>AL (0-18 %), GR>VI (0-16 %), SA>VM (0-17 %); the generic
  ST>VI and GMX>IL keys were dropped.
- **LMNA**: keys re-mined on Myo-Guide with a deterministic half/half split; every kept sign holds
  in BOTH halves (Lamina 19/19 per half vs <= 31 % of the 936 others). Dropped: SM>RF (53-55 % of
  others), AM>GR (67-89 %), BL>BB (35-74 %), GMN/GMD>GMX (57 % in Sarco), MG>LG (56 % in FKRP).

**Age-conditional keys.** The adult AL-anchored LMNA contrasts vote against LMNA in children, where
AL is infiltrated early (Lin 2018; Gomez-Andres 2016). `patterns.yaml` may now define
`pediatric_key_contrasts` (LMNA: SM>RF, BL>BB, VL>RF, VI>RF, AM>GR, validated on the 25 paediatric
Lin 2018 profiles: top-3 64 % vs 60 % with the adult keys); the engine reads the age from the DICOM
`PatientAge` (`rank(age=...)`, threshold 18 y).

Before/after on the same subjects (old = profile in git before this change):

| Public set | Metric | Before | After |
|---|---|---|---|
| Myo-Guide 975 (adults, grades) | LAMA2 / TK2 / LMNA 1st for patients without it | 19.1 / 13.3 / 17.8 % | **0.8 / 5.2 / 15.6 %** |
| Myo-Guide | LMNA top-1 / top-3 (answered) | 35 / 91 % | **97 / 100 %** |
| Myo-Guide | DMD top-1 / top-3 (answered) | 78 / 93 % | **85 / 96 %** |
| Lin 2018, 25 paediatric LMNA profiles | top-1 / top-3 | 44 / 60 % | 44 / **64 %** |
| 88 public T1 (fat fraction) | healthy controls without a suggestion | 17/17 | 17/17 |
| 88 public T1 | TTN top-1 (TTN patients) | 17 % | **50 %** |

`scripts/predictor_eval.py` reproduces all of it (`myoguide` / `lin` / `feats` / `all`); data are
the public sets listed above. Note: patients without any of the 10 diseases (LGMDR1/R2 in the 88)
always get some KB disease first once the gate passes; the generic limb-girdle profiles (TPM3,
COL6, SEPN1) pick up that overflow, as the generic LAMA2/LMNA profiles did before - the overflow
is unavoidable for non-KB diseases and the per-disease first-place shares above are the metric.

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
| + Myo-Guide key signs, intramuscular gradient | 9 / 4 abstentions | 11 % (**20 % on the 5 answered**) | 33 % (**60 % on the 5 answered**) |
| + key signs re-mined on public data, age-conditional keys (`predictor-hibrido`) | 9 / 4 abstentions | 11 % (25 % on the 4 answered) | 22 % (**50 % on the 4 answered**) |
| + fat suppression detected from body tissue (`integration-qc` merged, final) | 9 / 4 abstentions | 0 % (0 % on the 5 answered) | 22 % (**40 % on the 5 answered**) |

Final version: the system gives a suggestion in 5/9 cases and abstains in 4 (2 for image quality
or too few different muscles, 2 stopped by the healthy-range gate, i.e. mild involvement). On the
5 answered cases the true disease is in the top-3 in 2 (40 %, approximate 95 % CI 10-78 %).
Per-disease outcomes are not reported: with one patient per disease they would describe
individual patients. What was learned: the re-mined profiles, isolated on the same
segmentations, raised answered top-3 from 25 % to 50 %; the merged fat-suppression detection
added one answered case; a deep muscle (adductor longus) that is hard to segment in small children
carries several of the re-mined keys, so when it is missed those keys cannot fire. Healthy
children: 2/2 without suggestion. Chance: 10 % top-1, 30 % top-3; with 9 cases one case is 11
points: none of these differences is meaningful. Main limits: small children (deep muscles and
leg series hard to segment), adult references, no expert grades to validate the grading.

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

**Result on the hackathon healthy children** (2 children, run by the team, aggregate only): 3 studies, 1 without any thigh, pelvis or leg series; of the 2 analysed, **1 without
suggestion after a full assessment (correct) and 1 false positive**. The no-pattern gate, validated
on adults (17/17), does not fully transfer to young children: this is the domain shift expected
from adult references. Cause, reviewed by the team in the approved environment: the false positive combined image enlargement
(small child), thigh only at the edge of the field of view and fat barely
brighter than muscle on T1 (infant fat holds more water). Since pseudo FF = (I - muscle) /
(fat - muscle), a 10 % error in muscle signal becomes 0.1 / (contrast - 1) in fat fraction.
**Fix (principled, not tuned on the case):** a region whose fat/muscle contrast is below 1.8
(error > 0.125, about one Mercuri grade) is "unable to assess". Public check: contrast of all 88
public T1 subjects >= 1.81 (median 3.24, P5 2.60, 17 healthy adults >= 2.66): none is excluded;
hackathon disease cases (aggregate) >= 1.95.
**After the fix** (low-contrast rule + second opinion): healthy children **2/2 without suggestion, both after a full assessment**. This is the case that motivated the fix, not an independent test: it shows the error is understood and corrected, not that the false-positive rate in healthy children is 0.

### Enlargement retry driven by the thigh
The enlargement for small children was only retried when the TOTAL of assessed muscles was low.
Observed on the hackathon cases (technical output only): pelvis and leg can add up to enough
muscles while the thigh has failed at x1.0 and is recovered at x1.6. Fix: also retry when the thigh is found and gradable but
fewer than 7 muscles (half of ONE thigh: one-leg scans give 13) are assessed. Public test trees
(adult, adult in two blocks, simulated child) are unchanged; unit test added.

### Second opinion on the thigh (team UNet2D, public data only)
UNet2D trained from scratch by the team on HuashanMyo + Folkhälsan T1 (60 train / 14 val / 14 test
cases, 11 thigh muscles, no side; `muscledecode/segment/scratch_unet.py`, weights `models/unet2d_v1` or `runs/unet2d_v1`).
On its 14 held-out test cases (3 mid-thigh slices each), with our in-memory preprocessing:

| | Mean Dice vs manual (sides merged) |
|---|---|
| team UNet2D | 0.836 (in-domain: same datasets as its training) |
| MuscleMap | 0.816 (generic, never trained on these datasets) |

Label check: each manual label overlaps the UNet class with the same index, so the classes follow
the dataset ids (1 SA, 2 RF, 3 VL, 4 VI, 5 VM, 6 AM, 7 GR, 8 BL, 9 ST, 10 SM, 11 BB), not the
CLASS_NAMES order written in the notebook.

Disagreement as quality control (816 muscle-slices, Dixon available for 10 cases):

| Dice between the 2 models below | flagged | MuscleMap Dice vs manual (flagged / kept) | abs. FF error vs Dixon (flagged / kept) | MuscleMap failures (Dice < 0.5) caught |
|---|---|---|---|---|
| **0.5 (used)** | 6 % | 0.63 / 0.83 | 0.144 / 0.094 | 16 / 38 |
| 0.6 | 9 % | 0.63 / 0.83 | 0.120 / 0.094 | 21 / 38 |
| 0.7 | 14 % | 0.64 / 0.84 | 0.102 / 0.096 | 28 / 38 |

Where the two models disagree (Dice < 0.5) the muscle is not graded in that slice ("unable to
assess", status low_conf). The gain on average accuracy is small (it removes 6 % of measurements,
50 % worse than the rest); its value is to stop the worst segmentations from reaching the report.
Used automatically when the weights are present; `--no-second` disables it.

### Fat-suppression check: body tissue, not background

A region is excluded as fat-suppressed when the bright non-muscle tissue is not clearly brighter
than muscle. The former check counted every non-muscle pixel above the image median, background
included, and discarded valid T1 thighs. Now: 90th percentile of non-muscle tissue inside the body
over median muscle, threshold 1.25 (public mid-thigh slices, HuashanMyo):

| series | old check: flagged | new check: ratio | new check: flagged |
|---|---|---|---|
| T1, adults (27) | 19 % | min 1.33 | 0 % |
| T1, simulated small child (26) | 100 % | min 1.13 | 4 % (1) |
| STIR (20) | 100 % | max 1.22 | 100 % |

### Every case through the predictor: tentative ranking on abstention

When the pipeline abstains (fewer than 10 different muscles, or fewer than 2 thigh muscles beyond
the healthy range), the patterns are still scored without the gates and the ranking is kept apart
as **tentative (low evidence)**: shown with the note that explains the abstention, never counted
as a suggestion. `evaluate` reports both: coverage and accuracy of the suggestions, and accuracy
when every abstention is replaced by its tentative ranking.

How good is a tentative ranking? Myo-Guide expert grades, the 61 + 23 patients whose disease is in
the knowledge base (DMD, LMNA; adults; chance top-3 = 30 %):

| situation | tentative top-1 | tentative top-3 |
|---|---|---|
| stopped by the low-involvement gate (23) | 39 % | 61 % |
| answered cases (61), only 4 random muscles kept | 25 % | 44 % |
| only 6 random muscles | 33 % | 56 % |
| only 8 random muscles | 39 % | 72 % |
| only 13 random muscles | 49 % | 85 % |
| one region only: thigh / pelvis / leg | 38 / 51 / 64 % | 89 / 74 / 75 % |

Well above chance for these two distinctive patterns, but the earlier simulation on TTN was at
chance with 8 muscles or fewer: hence tentative, not a suggestion. A relative healthy-range gate
(each muscle against the patient's own median excess over healthy) did not beat the current gate
on the 88 public subjects: 0/17 controls either way, 48 vs 56 of 71 patients pass; with the fat
scale shifted down by 0.05 to mimic children 48 vs 45, shrunk x0.6 34 vs 41. No consistent gain, so
the gate is unchanged.

## Commands
```bash
.venv/bin/python -m pytest                                    # all tests, incl. no-write / no-network
.venv/bin/python scripts/demo_synthetic.py                    # synthetic figures + metrics
.venv/bin/python scripts/validate_public_thigh.py <Folkhalsan dir> --cases 27 --slices 4 --robust-cases 10
.venv/bin/python scripts/calibrate_dixon.py <HuashanMyo dir> --seg --dseg <mm_segment OUT_DIR>   # OUT_DIR: segment_musclemap.slurm with IN_DIR=<HuashanMyo dir>/T1
.venv/bin/python scripts/public_learning.py extract --data <public dir> --meta MRI_metadata.csv --out feats.json
.venv/bin/python scripts/public_learning.py evaluate --feats feats.json --area
.venv/bin/python scripts/predictor_eval.py all --xlsx myoguide_dryad_data.xlsx --txt lin2018.txt --feats feats.json --meta MRI_metadata.csv
.venv/bin/python scripts/mine_signs.py pairs --xlsx myoguide_dryad_data.xlsx --target Lamina
.venv/bin/python scripts/public_learning.py tune --feats feats.json
.venv/bin/python scripts/public_learning.py normative-area --feats feats.json --out muscledecode/knowledge/normative_area_t1.json
.venv/bin/python -m muscledecode.cli evaluate --dir <cases root> --summary-only   # team only, case data
scripts/run_sealed.sh <slice.dcm> <seed> --text               # sealed container run
```

## Compute (CPU, 12 cores)
- MuscleMap whole-body model: about 3 s per slice.
- One case (thigh + pelvis + lower leg, series choice included): about 3-5 min.
- Public validation (108 slices + robustness): about 10-15 min. Synthetic demo: about 1 min.
