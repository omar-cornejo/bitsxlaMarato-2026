# Tabla A — features locales, normalidad y PCA

Pipeline para los bloques 1–7 del plan:

1. Leer DICOM locales en memoria.
2. Segmentar con la U-Net v1 + TTA.
3. Extraer features por músculo (FF proxy, grado, CSA, asimetría, confianza).
4. Generar Tabla A a ciegas (case_id pseudonimizado).
5. Calcular rangos de normalidad con controles públicos.
6. Heatmap 11×11 (9 enfermedades + 2 controles locales).
7. PCA públicos + locales y PCA solo con locales.

No se entrenan modelos con los casos locales.
No se guardan máscaras, Tablas A ni informes de pacientes.

---

## Seguridad

- Los DICOM se leen **read-only**.
- No se escriben máscaras, thumbnails, informes ni Tabla A en disco.
- La salida de Tabla A se imprime en pantalla.
- `artifacts/public_features.pkl` contiene features de casos **públicos** con ground-truth, no datos de Vall d’Hebron.
- `artifacts/normal_ranges.json`, si se genera, es agregado de controles públicos.
- Para slides/repo: no usar imágenes de pacientes. Usar el phantom sintético o datos públicos con licencia.

---

## Requisitos

El entorno está en `../.venv` (Python 3.12, PyTorch 2.5.1+cu121).

Paquetes usados:

```bash
pip install numpy pandas nibabel pydicom pylibjpeg pylibjpeg-libjpeg scipy scikit-learn matplotlib torch torchvision
```

PyTorch ya está instalado con CUDA en el venv del proyecto.

---

## Datos

- Casos locales: `~/Escritorio/bits-2026/casos`
- Públicos: `../data/muscle`
- Checkpoint v1: `../runs/unet2d_v1/best.pt`
- Metadatos públicos: `MRI_metadata.csv`

El `config.py` define la serie de muslo por caso (descripción + `z_max`).
Si una serie no se encuentra, el script avisa y usa la más cercana.

### Controles locales nuevos

- `Normal 5y`: 48 DICOM `.dcm`, `PatientAge=005Y`, una serie `TRAT1 TSE`.
- `1 y definitive`: 76 archivos **sin extensión** + `DICOMDIR`,
  `PatientAge=019M` (19 meses), dos series `TRAT1 TSE`.
  Se selecciona la serie de 402 rows (`z_max≈99`).

El loader escanea todos los archivos, no solo `*.dcm`, y salta `DICOMDIR`.

Estos controles se usan como **validación externa** de normalidad.
**No** se usan para calibrar los rangos normales ni para ajustar thresholds.

La Tabla B (patrones de enfermedad) todavía **no** está implementada.
Un control normal no debe forzarse a una enfermedad de la Tabla B:
primero se evalúa normalidad; si es anormal, se compara con patrones.

---

## Uso

Desde `scratch/tableA`:

```bash
source ../.venv/bin/activate
```

### Un caso, sin TTA, rápido

```bash
python run_tableA.py --case tk2 --no-tta --stride 8
```

### Un caso con TTA y overlay

```bash
python run_tableA.py --case tk2 --overlay
```

### Controles locales

```bash
python run_tableA.py --case normal_5y --overlay
python run_tableA.py --case normal_19m --overlay
```

### Todos los casos

```bash
python run_tableA.py --all --stride 1
```

### Todos + normalidad + heatmap + PCA

```bash
python run_tableA.py --all --public --plots
```

La primera vez calcula features públicas (~10 min) y las cachea en
`artifacts/public_features.pkl`. Después las carga.

**Para ver los plots:**

- En Jupyter, usa `tableA_demo.ipynb` (tiene `%matplotlib inline`).
- En terminal, necesitas un backend interactivo (`TkAgg`/`QtAgg`).
  Comprueba con:

```bash
python -c "import matplotlib; print(matplotlib.get_backend())"
```

Si sale `Agg`, los plots no se abrirán. Usa el notebook o instala/activa
un backend interactivo. No se guardan PNG de pacientes.

Para forzar recálculo:

```bash
python run_tableA.py --all --public --plots --refresh-public
```

### Guardar rangos agregados de controles públicos

```bash
python run_tableA.py --all --public --save-normal-ranges
```

### PCA solo con casos locales (sin GT público)

Abre `pca_local.ipynb`.

- Heatmap 11×11 (9 enfermedades + 2 controles; gris = no evaluable).
- PCA solo con T1 (DMD/TIRM fuera): 8 enfermedades + 2 controles.
- Imputación por mediana local + `missing_fraction`.
- Un punto por caso.
- Normales en **triángulo verde**; enfermedades en círculo.
- Segunda versión coloreada por enfermedad, solo visual.
- Matriz de distancias local T1.

El PCA local es **exploratorio**: con ~10 puntos no demuestra clusters.
Los controles locales son validación externa, no calibración.

### Table B

Abre `table_b.ipynb` para ejecutar el matching de patrones, el normal gate y la matriz de confusión.


---

## Preprocesado

Los NIfTI públicos tienen los muslos apilados en el eje 0.
Los DICOM locales tienen los muslos lado a lado.
Por eso, para inferencia local:

1. Se transpone el corte.
2. Se hace body crop de las dos piernas.
3. Se preserva el aspecto y se rellena a cuadrado con negro
   (el cuerpo ocupa ~96 % del lado mayor).
4. Se normaliza por percentiles y z-score.
5. Se aplica TTA: identity, hflip, vflip, hv, rot90, rot270.
6. Se invierten las transformaciones y se promedian probabilidades.
7. La máscara se transpone de vuelta a la geometría original.
8. Las features se calculan en la imagen original y spacing original.

TTA no crea pacientes nuevos; solo estabiliza la máscara y da confianza.

---

## Features

- **FF proxy**: GMM de 2 componentes dentro de la máscara.
- **Grado**: 0–4 con umbrales 0.05 / 0.30 / 0.60 / 0.90.
- **CSA**: mm² en el corte de máxima área y CSA media.
- **Asimetría**: `abs(L−R)/((L+R)/2)` en el corte de mayor CSA total.
- **Confianza**: softmax media × (1 − disagreement TTA).
- **Estado**: affected / preserved / indeterminate / unable_to_assess.

La tabla incluye siempre 22 filas (11 músculos × 2 lados).
Si falta un músculo, se marca `unable_to_assess`.

---

## Table A pretrained (27 músculos)

Para añadir AL/AB, pelvis y pierna se usa el pipeline pretrained de
`muscledecode` con MuscleMap whole-body (MIT).

### Pesos

Opción 1, Zenodo:

```bash
mkdir -p models/musclemap
# descargar contrast_agnostic_wholebody_model.pth y .json
# https://zenodo.org/records/21929873
```

Opción 2, Hugging Face (si Zenodo no está accesible):

```bash
mkdir -p models/musclemap
curl -L -o models/musclemap/model.safetensors \
  https://huggingface.co/MedMLX/musclemap-mlx/resolve/main/model.safetensors
curl -L -o models/musclemap/config_hf.json \
  https://huggingface.co/MedMLX/musclemap-mlx/resolve/main/config.json
python convert_musclemap_hf.py
```

Comprobar:

```bash
python -c "from muscledecode.segment.musclemap import weights_available; print(weights_available())"
```

### Ejecutar

```bash
python pretrained_table_a.py --case tk2 --device cuda
python pretrained_table_a.py --device cuda
```

O abrir `table_b_pretrained.ipynb`.

El pipeline segmenta 13 músculos de muslo (incluye AL/AB), 5 de pelvis y 9 de pierna.
La comparación con v1 se hace por `case_id`, cobertura y top-1/top-3.

---

### Resultado de cobertura pretrained (orientativo)

Ejecución sobre los 11 casos, contando lados musculares evaluables (máximo 54):

| caso | evaluables | muslo | pelvis | pierna |
|---|---:|---:|---:|---:|
| col6 | 25 | 8/13 | 4/5 | 9/9 |
| dmd (TIRM) | 0 | 0/13 | 0/5 | 0/9 |
| lama2 | 22 | 11/13 | 0/5 | 0/9 |
| lmna | 27 | 11/13 | 5/5 | 0/9 |
| ryr1 | 23 | 8/13 | 5/5 | 0/9 |
| sma | 54 | 13/13 | 5/5 | 9/9 |
| tk2 | 33 | 8/13 | 4/5 | 7/9 |
| tpm3 | 33 | 12/13 | 5/5 | 0/9 |
| ttn | 8 | 0/13 | 4/5 | 0/9 |
| Normal 5y | 41 | 13/13 | 0/5 | 8/9 |
| 1 y (19m) | 30 | 11/13 | 5/5 | 0/9 |

La cobertura de Table B sube mucho respecto a v1, pero no llega al 100 %:
faltan series/regiones, DMD es TIRM, y el niño de 19 meses puede tener bajo contraste.
El top-1 de Table B sigue siendo exploratorio; hay que revisar los checks y el falso 1.º.

## Table B (v1)

`table_b.py` adapta Table A al clasificador de patrones de `muscledecode`:

- mapea los 11 nombres a códigos (`RF`, `VL`, `VI`, `VM`, `SA`, `GR`, `AM`, `SM`, `ST`, `BL`, `BB`);
- usa **grados 0–4**, no FF proxy (el FF de v1 no está calibrado contra su `normative_t1.json`);
- aplica normal gate;
- llama `muscledecode.knowledge.classifier.rank`;
- devuelve top-3, score, cobertura, checks, refs y caveats;
- `coverage < 0.5` → `low_coverage` / no interpretable.

`table_b.ipynb` procesa los 11 casos, compara con la carpeta conocida y muestra matriz de confusión.

Limitaciones de v1:

- no tiene AL/AB, pelvis ni pierna; los checks que dependen de ellos se ignoran;
- la segmentación local tiene domain shift y muchas filas son `unable_to_assess`;
- con cobertura baja, el top-1 no es interpretable.

Resultado preliminar de v1 (solo orientativo): cobertura baja en todos los casos;
top-1 0/8 y top-3 2/8 en enfermedades evaluables; los dos controles locales
también salen `outside_normal_range` y reciben un patrón. Eso apunta a
**segmentación/domain shift**, no a que Table B sea inválida. Para una
validación justa hace falta el Table A pretrained o mejorar v1.

---

## Normalidad

Se usan **17 controles de Huashan** con labels de 11 músculos.

- 10 calibración / 7 validación.
- Percentiles 5–95 por músculo para FF, asimetría y CSA normalizada.
- Mahalanobis diagonal (n < 33) para el score global.
- No se usan los 15 controles de MyoSegmenTUM porque tienen 4 grupos, no 11.

Limitación: los controles son adultos; los casos locales son pediátricos.
Los rangos son una referencia aproximada, no normas pediátricas.

---

## PCA

- Un vector por caso: 11 músculos × (FF, asimetría, CSA normalizada).
- PCA ajustada con los 88 casos públicos ground-truth.
- Locales proyectados.
- Un punto por caso; no se usan copias TTA.
- Con 9 enfermedades + 2 controles locales es **exploratorio**;
  no demuestra clusters por enfermedad.

---

## Limitación importante de la v1

La U-Net v1 se entrenó con públicos de adultos (Huashan/Folkhälsan).
En los casos locales pediátricos hay **domain shift** y, en varias series,
la segmentación del muslo es incompleta. Por eso:

- muchas filas aparecen como `unable_to_assess`;
- `quality = low_coverage` si se detectan <8 músculos o <3 cortes;
- las features locales deben interpretarse como **exploratorias**;
- para la demo clínica, comparar con el pipeline pretrained y no afirmar
  diagnóstico.

Esto es información útil: el sistema sabe cuándo no es fiable.

---

## Archivos

| Archivo | Función |
|---|---|
| `config.py` | Rutas, clases, serie por caso |
| `model.py` | U-Net 2D compatible con v1 |
| `dicom_io.py` | DICOM, body crop, transposición, resize |
| `tta.py` | Test-time augmentation |
| `features.py` | FF, CSA, asimetría, distribution, volume, gradient, Tabla A |
| `public_features.py` | Features públicas ground-truth |
| `normality.py` | Rangos normales y Mahalanobis |
| `plots.py` | Heatmap, PCA, distancias |
| `table_b.py` | Adaptador Table A → classifier Table B |
| `table_b.ipynb` | Matching Table B, top-1/top-3, confusión |
| `pretrained_table_a.py` | Table A pretrained 27 músculos |
| `table_b_pretrained.ipynb` | Matching con Table A pretrained y cobertura |
| `convert_musclemap_hf.py` | Convierte safetensors HF a .pth |
| `run_tableA.py` | CLI principal |
| `run_heldout.py` | Procesa una carpeta por paciente y genera HTML |
| `heldout.py` | Lógica de held-out y vecindad local |
| `heldout_report.py` | Informe HTML en catalán |
| `run_local_regression.py` | Regresión de los 11 locales como held-out ciego |
| `simulate_public.py` | Convierte NIfTI públicos a DICOM sintético |
| `heldout.ipynb` | Demo del informe HTML |
| `visualizer/` | Frontend local: casos, Table A/B, PCA, normalidad, HTML |

---

## Documentación detallada

Ver [`DOCUMENTACION.md`](DOCUMENTACION.md) para el resumen público y `docs/` para la documentación interna.

> `docs/` está en `.gitignore` por seguridad: son documentos internos con IDs pseudonimizados y resultados caso a caso. No se publican ni se commitean sin revisión.
