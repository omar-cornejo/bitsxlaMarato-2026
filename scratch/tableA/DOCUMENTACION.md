# Documentación — resumen público

> Documento de alto nivel, sin datos patient-level. La documentación interna
> con IDs pseudonimizados está en `docs/`, que está en `.gitignore` por seguridad.

## Qué hay implementado

- **v1 from scratch**: U-Net 2D de 11 músculos del muslo.
  - Test Dice **0.813**, val Dice **0.840**.
  - Checkpoint: `../runs/unet2d_v1/best.pt`.
- **Table A v1**: FF proxy, grado 0–4, CSA, asimetría, distribución, volumen y gradiente.
  - AL/AB no disponibles en v1.
- **Table A pretrained**: MuscleMap whole-body, 27 músculos (13 muslo + 5 pelvis + 9 pierna).
- **Table B**: adaptador a `muscledecode/knowledge/classifier.py`.
  - Matching por contrastes, distribución, volumen y gradiente.
  - Reporta top-3, coverage, checks y falso 1.º.
- **Controles locales**: `Normal 5y` y `1 y definitive` (19 meses).

## Resultado actual

- Table B pretrained:
  - top-1 **1/6** evaluables;
  - top-3 **3/6**;
  - el único caso con cobertura ≥50 % falla.
- Table B **no está validada como clasificador**.
- La cobertura pretrained mejora respecto a v1, pero no es completa.
- DMD/TIRM no se puede graduar con el modelo T1.

## Documentación interna

En `docs/` (ignorada por git):

- `ESTADO_ACTUAL.md`
- `PIPELINE.md`
- `RESULTADOS.md`
- `LIMITACIONES.md`
- `REPRODUCIR.md`
- `BACKLOG.md`
- `DECISIONES.md`
- análisis pendientes: SMA, LMNA, FF vs grados, cobertura, revisión experta.

## Cómo ejecutar

```bash
cd scratch/tableA
source ../.venv/bin/activate

python run_tableA.py --all --stride 1
python pretrained_table_a.py --device cuda
```

Notebooks:

```text
table_b.ipynb
table_b_pretrained.ipynb
pca_local.ipynb
```

Kernel pretrained:

```text
Python (table pretrained)
```

## Seguridad

- DICOM read-only.
- Sin máscaras, Table A, informes ni cachés de pacientes en disco.
- Sin imágenes de pacientes en docs/slides.
- Pesos pretrained públicos (MIT) en `models/`, ignorados por git.
- Notebooks sin outputs.

## Próximos pasos

1. Corregir conteo de normales.
2. Analizar SMA.
3. Analizar LMNA.
4. Comparar FF vs grados.
5. Mejorar cobertura.
6. Revisión experta de Table B.
