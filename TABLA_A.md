# Tabla A: qué contiene

Una fila por **caso × músculo × lado**. Se genera **sin conocer el diagnóstico**.

## Identificación

| Columna | Qué es |
|---|---|
| `case_id` | Código del paciente (seudónimo, p. ej. `C001`). No revela quién es ni la enfermedad |
| `muscle` | Uno de los 13 músculos del muslo (ver abajo) |
| `side` | `R` derecho / `L` izquierdo |

## Infiltración (grasa)

| Columna | Qué es |
|---|---|
| `ff` | **Fracción grasa** estimada (*fat fraction*): 0 = sin grasa, 1 = todo grasa |
| `grade` | **Grado de Mercuri** 0–4: 0 normal · 1 trazas · 2 < 30 % · 3 30–60 % · 4 > 60 % |
| `distribution` | Dónde está la grasa: `rim` (en el borde), `core` (en el centro) o `diffuse` (repartida) |

## Tamaño

| Columna | Qué es |
|---|---|
| `csa_mm2` | **Área de la sección** del músculo (*cross-sectional area*), en mm² |
| `csa_rel` | Ese área dividida por el área de todos los músculos de la misma región **y el mismo lado** en el mismo corte (p. ej. VL derecho / total de músculos del muslo derecho). Permite comparar niños de distinto tamaño y es el mismo criterio que los valores normales de personas sanas |

## Asimetría

| Columna | Qué es |
|---|---|
| `asym_ff` | Grasa del lado derecho − grasa del lado izquierdo |
| `asym_csa` | Diferencia de tamaño entre el lado derecho y el izquierdo, en proporción |

## Afectación relativa

| Columna | Qué es |
|---|---|
| `ff_rel` | Grasa del músculo comparada con la grasa típica (mediana) de los músculos de ese mismo paciente **y región**. Positivo = más afectado que el resto |
| `rank` | Posición del músculo dentro del paciente y la región (los dos lados juntos): 1 = el más afectado |

## Fiabilidad

| Columna | Qué es |
|---|---|
| `status` | `ok`, o por qué no se puede valorar: `not_found` (no encontrado), `too_small` (demasiado pequeño), `out_of_fov` (cortado por el borde de la imagen), `low_conf` (poca confianza) o `fat_suppressed` (solo hay series con supresión grasa, STIR/TIRM) |
| `confidence` | De 0 a 1: cuánto nos fiamos de la segmentación de ese músculo |

## Los 13 músculos

| Grupo | Músculos |
|---|---|
| Anteriores | **RF** recto femoral · **VL** vasto lateral · **VI** vasto intermedio · **VM** vasto medial · **SA** sartorio |
| Mediales | **GR** grácil · **AM** aductor mayor · **AL** aductor largo · **AB** aductor corto |
| Posteriores | **SM** semimembranoso · **ST** semitendinoso · **BL** bíceps femoral, cabeza larga · **BB** bíceps femoral, cabeza corta |

## Ejemplo de fila

| case_id | muscle | side | ff | grade | distribution | csa_mm2 | csa_rel | asym_ff | asym_csa | ff_rel | rank | status | confidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C001 | VL | R | 0.42 | 3 | rim | 1850 | 0.14 | 0.03 | 0.05 | +0.25 | 2 | ok | 0.91 |

*Valores inventados, solo para ilustrar el formato.*

## Columnas adicionales (al final de la tabla)

| Columna | Qué es |
|---|---|
| `region` | `thigh`, `pelvis` o `leg` (el modelo MuscleMap de cuerpo entero también segmenta pelvis y pierna) |
| `volume` | `atrophy`, `normal`, `hypertrophy` o `unknown`: `csa_rel` comparado con personas sanas (solo muslo; referencias públicas de adultos) |
| `gradient` | `proximal`, `distal`, `uniform` o `unknown`: dónde predomina la grasa a lo largo del músculo (signo de TTN y SEPN1 en los artículos) |
| `ff_sd_tta` | Variación de `ff` al repetir la segmentación con la imagen girada ±5° (`diagnose --tta`): estabilidad de la medida |

## Cómo generarla

Son datos por paciente: **solo por pantalla, nunca a disco ni a git**.

```bash
.venv/bin/python -m muscledecode.cli diagnose --dir docs/casos --blind --table   # texto
.venv/bin/python -m muscledecode.cli diagnose --dir docs/casos --blind --json    # JSON, mismas columnas en "muscles"
```

### Desde las segmentaciones ya hechas en MareNostrum (`_dseg.nii.gz`)

Hacen falta **las dos cosas**: las imágenes NIfTI que se le dieron a `mm_segment` (para medir la grasa)
y sus resultados `<nombre>_dseg.nii.gz`, en dos carpetas con la misma estructura
(`<enfermedad>/<caso>/...`, la que crean `dicom_to_nifti.sh` y `segment_musclemap.slurm`).
Copiarlas dentro de `docs/` (no va a git).

```bash
# comando unificado (recomendado)
.venv/bin/python -m muscledecode.cli diagnose --nifti docs/mm_nifti --dseg docs/mm_dseg --blind --table
.venv/bin/python -m muscledecode.cli diagnose --nifti docs/mm_nifti --dseg docs/mm_dseg --blind --json

# compatibilidad: mismo resultado, comando obsoleto
.venv/bin/python -m muscledecode.cli diagnose-dseg --nifti docs/mm_nifti --dseg docs/mm_dseg --blind --json
```

Mismo análisis que `diagnose`, solo que la segmentación se lee en vez de calcularse. Diferencias:
`confidence` sale vacía (`mm_segment` no guarda probabilidades) y no se reintenta con la imagen ampliada
para niños pequeños. También vale para `evaluate --nifti ... --dseg ...`. Código: `muscledecode/dseg.py`.

Código: `muscledecode/case.py` (`TABLE_A_COLUMNS`, `table_a_rows`). Ejemplo con datos públicos:
[`docs_public/tabla_a_ejemplo.md`](docs_public/tabla_a_ejemplo.md).
