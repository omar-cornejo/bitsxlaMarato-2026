# MuscleDecode — bitsxlaMarató 2026

Prototype that helps specialists describe the pattern of muscle involvement
on thigh, pelvis and lower-leg MRI in children with rare neuromuscular diseases.

![Synthetic demo](synthetic/demo_COL6.png)

*All images in this repository are synthetic phantoms. No patient data.*

## Inputs and outputs

| | |
|---|---|
| **Input** | An axial T1 DICOM study (one or more series, read-only). Each region (thigh, pelvis, lower leg) is taken from the series that shows it best and measured on the slices that show it (median). Also: one slice + expert contours, or `mm_segment` results (NIfTI) |
| **Output** | Per muscle and side: Mercuri grade 0-4 or *unable to assess* with the reason (also on the overlay: `?2M` models disagree, `?PV` contour too thin, `?FR` fragmented, `?FOV` out of view...); intramuscular distribution (peripheral rim vs central); list of relatively preserved muscles; ranked **pattern suggestions** (10 diseases) with the evidence for and against each; structured report (JSON + text) where every sentence cites the finding ids, label, slice and measured values behind it; overlay of contours coloured by grade |

27 muscles per side (`muscledecode/labels.py`, mapped from MuscleMap label ids):
thigh RF, VL, VI, VM, SA, GR, AL, AB, AM, SM, ST, BL, BB; pelvis GMX, GMD, GMN, TFL, IL;
lower leg TA, EDL, PER, SOL, MG, LG, TP, FDL, FHL.

## From measurements to suggested patterns

`muscledecode/knowledge/patterns.yaml` encodes the thigh, pelvis and lower-leg patterns reported in
the reference literature for **DMD, COL6, LAMA2, LMNA, SEPN1, RYR1, TPM3, TTN,
SMA and TK2**: involved, spared and early muscles, key contrasts (e.g. the
semitendinosus sign in TTN, sartorius vs gracilis in SEPN1, the trefoil with
single fruit in DMD) and intramuscular signs (outside-in rim of the vastus
lateralis and central shadow of the rectus femoris in COL6), each with its
references.

`muscledecode/knowledge/classifier.py` ranks the patterns with transparent,
relative checks (is A more affected than B on this patient, within the same
region?), weighted by how specific each sign is across diseases and shrunk when
few checks can be evaluated, so the result does not depend on overall severity. Every check is linked to the findings
behind it. The output is a **suggestion for the specialist, never a
diagnosis**. The system abstains when fewer than 10 different muscles can be assessed or when the
involvement stays in the healthy range; it then shows a ranking explicitly marked as *tentative
(low evidence)*.

## Status

| Phase | State |
|---|---|
| F0 skeleton, sealed run, synthetic phantoms, tests | done |
| F1 segmentation (MuscleMap whole-body model, in memory) | done: thigh, pelvis, lower leg; Dice 0.83 on public T1 |
| F2 grading + unable-to-assess rules | done: T1 pseudo fat fraction, rim/core, quality checks |
| F3 traceable report + viewer | done: report, on-screen viewer (`view`, `diagnose --show`) |
| F4 evaluation on real cases (run by the team, aggregate only) | done: 9 hackathon cases, see below |
| F5 literature patterns -> suggested diagnoses | done: 10 diseases, 3 regions, key signs re-mined and validated on public data |

Validation on synthetic and **public** data, with full tables, in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md):

- Segmentation vs manual labels (27 public T1 thigh MRI): Dice 0.83, 90 % of muscles identified.
- Robust to rotation, resolution and intensity changes; strong noise and thick slices are the
  main sources of error.
- Grading increases monotonically across 4 public Becker stages (median fat fraction 0.04 ->
  0.55); a healthy control gets no suggestion.
- Unable-to-assess rules: thin contours (mostly partial volume) are caught on public data with
  manual labels (flagged: 75 % graded differently from the manual contour vs 25 % of the rest).
  Small children: the image is enlarged for both segmentation models (second opinion blocking
  10 % of thigh muscles instead of 84 %).
- Pattern matching on public expert grades (Myo-Guide, 975 patients): DMD top-1 85 %, LMNA 97 %
  (answered cases). Synthetic phantoms: 99 % top-1, but **circular** (same knowledge base).
- Hackathon cases (9, one per disease, aggregate only): suggestion in 5/9, abstention in 4; the true
  disease is in the top-3 in 2 of the 5 answered (40 %, approximate 95 % CI 10-78 %).

Segmentation model: [MuscleMap](https://github.com/MuscleMap/MuscleMap) (MIT), J Imaging
2024;10:262.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
git config core.hooksPath scripts/hooks      # blocks DICOM/NIfTI/weights/images from commits
.venv/bin/python -m pytest                   # includes the no-write / no-network test
.venv/bin/python scripts/demo_synthetic.py   # figures + metrics into synthetic/
```

Sealed run (no network, read-only filesystem):

```bash
docker build -t muscledecode .
scripts/run_sealed.sh path/to/slice.dcm <seed> --text
```

## Tres modelos

| | Segmentación | Dónde | Cómo se ejecuta |
|---|---|---|---|
| 1. UNet del equipo, desde cero | UNet2D entrenado solo con datos públicos (11 músculos del muslo, sin lado) | `scratch/tableA` (`model.py`, `run_tableA.py`) | `cd scratch/tableA && python run_tableA.py --all` |
| 2. Preentrenado (MuscleMap) | MuscleMap whole-body, 27 músculos por lado (muslo, pelvis, pierna) | `scratch/tableA/pretrained_table_a.py`, `run_heldout.py` (informes HTML) | `cd scratch/tableA && python run_heldout.py --input <carpeta>` |
| 3. Pipeline `muscledecode` con control de calidad | MuscleMap + UNet del equipo como **segunda opinión** en el muslo | `muscledecode/` (CLI) | `.venv/bin/python -m muscledecode.cli diagnose --dir <carpeta>` |

El 3 añade, sobre el mismo MuscleMap: detección de series con supresión grasa a partir del tejido
del cuerpo; «unable to assess» por poco contraste grasa/músculo, contornos finos o fragmentados y
desacuerdo entre los dos modelos; reintento con la imagen ampliada en niños pequeños (también
cuando falta el muslo entre pelvis y pierna), con la misma ampliación para la segunda opinión; perfiles de patrón re-minados con datos públicos y
claves pediátricas (por defecto si la cabecera no trae la edad); y, cuando se abstiene, una
clasificación **provisional** marcada como tal. El 2 llama a `muscledecode.case.analyse_case`,
así que comparte estas mejoras de calidad. Validación de cada cambio: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Uso con los casos reales

Solo la persona del equipo autorizada, en su terminal, **nunca dentro de un asistente de IA en la nube**.
Pesos de los modelos en `models/` (git los ignora): ver [models/README.md](models/README.md).
MuscleMap es obligatorio; el UNet del equipo es opcional (segunda opinión en el muslo).

```bash
M=".venv/bin/python -m muscledecode.cli"
$M weights                                           # qué pesos encuentra
$M structure --dir docs/casos                        # cómo están organizados (solo recuentos)
$M diagnose  --dir docs/casos --blind --table --out docs/tabla_a.txt   # Tabla A a ciegas (TABLA_A.md)
$M diagnose  --nifti docs/mm_nifti --dseg docs/mm_dseg --blind --table # Tabla A desde mm_segment (MareNostrum)
$M evaluate  --dir docs/casos --summary-only         # resultado agregado (compartible)
$M diagnose  --dir docs/casos --only sma --show      # segmentación de un caso en ventana
$M diagnose  --dir docs/casos --blind --json --pca   # mismo contenido en JSON + espacio de patrones
$M view      --dir docs/casos/dmd                    # qué zona cubre cada serie
$M classify  --csv grados.csv --explain es           # patrones a partir de grados de un experto
```

Organización de las carpetas: `--dir <raíz>` toma cada carpeta de primer nivel como un grupo (la
enfermedad en `docs/casos`) y, dentro, cada estudio DICOM como un caso. **Todas las series de un mismo
paciente deben estar bajo la misma carpeta de primer nivel**; si no, salen como casos distintos. Sin
mover los originales: `mkdir -p docs/junto && cp -al docs/<carpeta> docs/junto/caso` (enlaces duros,
no copia datos).

`evaluate` y `diagnose` aceptan los casos como DICOM (`--dir`) o como resultados de `mm_segment`
(`--nifti` + `--dseg`), con el mismo análisis. Opciones útiles: `--only dmd,lmna`, `--explain ca|es|en`,
`--tta` (estabilidad), `--device cuda`, `--no-second`, `--out docs/<archivo>.txt`.
MareNostrum 5 (GPU): [scripts/marenostrum/README.md](scripts/marenostrum/README.md).

Reglas: lo que es por paciente (tablas, figuras, informes) nunca va a git; a disco solo dentro de
`docs/` con `--out`; fuera del entorno aprobado solo resultados agregados; texto incrustado en una
imagen → avisar a los mentores.

## Layout

```
muscledecode/
  dicomio/    read-only DICOM -> numpy in memory
  segment/    MuscleMap in memory + team UNet2D (second opinion)
  grade/      fat infiltration per muscle -> Mercuri
  qc/         unable-to-assess rules (area, field of view, thin or fragmented contour), burned-in text check
  report/     deterministic traceable report
  eval/       Dice, identification rate, weighted kappa, omitted/unsupported
  synthetic/  procedural phantoms + synthetic DICOM
  security/   runtime guard: blocks disk writes and network
  knowledge/  patterns.yaml (10 diseases, references), classifier, public normative values
  app/        in-memory rendering and viewer
  labels.py   muscle codes and label ids
  pipeline.py analysis of one slice (synthetic demo, expert contours)
  case.py     analysis of a case (shared by every source), evaluate, Table A
  structure.py, inspect_cases.py  how the case folders are organised (counts only)
  dseg.py     cases from mm_segment results (*_dseg.nii.gz)
  cli.py      command line
models/       model weights (not in git, see models/README.md)
tests/        pytest suite
scripts/      demo, sealed run, git hooks, public-data validation, MareNostrum (scripts/marenostrum/)
```

See [SECURITY.md](SECURITY.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
