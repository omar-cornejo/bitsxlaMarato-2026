# MuscleDecode en MareNostrum 5

MN5 no tiene internet: todo se prepara en un ordenador con internet y se copia.

| Paso | Dónde | Qué |
|---|---|---|
| 1 | tu ordenador, en la raíz del repo | `scripts/marenostrum/prepare_local.sh` → crea `../mm_stage/` (código, pesos de `models/`, librerías) |
| 2 | tu ordenador | `rsync -a ../mm_stage/ <usuario>@<login MN5>:mm_stage/` |
| 3 | MN5, dentro de `mm_stage/`, una vez | `bash setup_env_mn5.sh` → entornos `venv` (MuscleMap) y `venv_md` (MuscleDecode) |
| 4 | MN5, dentro de `mm_stage/` | Tabla A con `table_a.slurm` (ver abajo) |

Variables útiles: `PY_VER=3.11` en el paso 1 y `PY_MODULE=python/3.11` en MN5 (deben coincidir);
`--account=<cuenta>` en cada `sbatch`.

## Tabla A (paso 4)

Las carpetas de casos tienen la forma `<enfermedad>/<caso>/...`.

**Opción A, desde los DICOM** (lo más simple; segmenta en la GPU, todo en memoria):

```bash
DICOM_DIR=<carpeta casos> sbatch --account=<cuenta> table_a.slurm
```

**Opción B, con las segmentaciones de `mm_segment`:**

```bash
bash dicom_to_nifti.sh <carpeta casos> nifti                                         # DICOM -> NIfTI
IN_DIR=nifti OUT_DIR=dseg sbatch --account=<cuenta> segment_musclemap.slurm          # -> *_dseg.nii.gz
NIFTI_DIR=nifti DSEG_DIR=dseg sbatch --account=<cuenta> table_a.slurm                # Tabla A
```

Resultado: `muscledecode/docs/tabla_a_<job>.txt` (tabla a ciegas, la clave al final).
Más opciones: `ARGS="--json --only dmd,lmna" ... table_a.slurm`.

La opción B escribe NIfTI y máscaras en disco: con casos reales, solo en el entorno aprobado.

## Otras herramientas

- `musclemap_summary.py OUT_DIR MODEL_JSON`: qué músculos encontró `mm_segment` en cada serie.
- `view_segmentation.py IMAGEN.nii.gz IMAGEN_dseg.nii.gz [MODEL_JSON]`: ver una segmentación (`ssh -X`).
