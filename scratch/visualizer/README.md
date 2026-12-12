# MuscleDecode lightbox — interfaz del workflow scratch

Interfaz local (en inglés) para **ver lo que genera el workflow**: UNet v1 (modelo desde 0), MuscleMap
(pretrained) y la combinación de los dos, con su Tabla A, Tabla B y segmentación. Solo predicción: no
entrena nada.

```bash
.venv/bin/python scratch/visualizer/server.py               # abre http://127.0.0.1:8765
.venv/bin/python scratch/visualizer/server.py --device cuda # con GPU (mucho más rápido)

# datos actuales, en modo ciego (por defecto)
.venv/bin/python scratch/visualizer/server.py --data ~/Escritorio/bits-2026/casos --device cuda

# demo local con nombres y diagnósticos
.venv/bin/python scratch/visualizer/server.py --data ~/Escritorio/bits-2026/casos --device cuda --show-labels

# permitir una carpeta externa (fuera de --data)
.venv/bin/python scratch/visualizer/server.py \
  --data ~/Escritorio/bits-2026/casos \
  --allow-root ~/Escritorio/bits-2026 \
  --device cuda --show-labels
```

En la interfaz, **+ External** permite pegar una ruta absoluta dentro de un
`--allow-root` y analizarla como un caso único o como un root con subcarpetas.
También acepta un par NIfTI + DSEG externo.

## Qué se puede hacer

| Botón | Qué hace |
|---|---|
| **+ DICOM** | Elegir una carpeta dentro de `docs/` o de un `--allow-root`: *Analyse as one case* (la carpeta es un caso) o *Each subfolder is a case*. Ejecuta UNet v1 y MuscleMap. |
| **+ External** | Pegar una ruta absoluta permitida por `--allow-root` y analizarla como DICOM o como par NIfTI + DSEG. No copia nada. |
| **Hybrid / UNet v1 / MuscleMap** | Qué tabla se muestra. *Hybrid* = UNet v1 donde da un valor, MuscleMap donde no (y para AL/AB, pelvis, pierna); cada fila dice de qué modelo viene (U / M). |
| **Case** | Mesa de luz: esquema de músculos (R/L, color = grado), RM con la segmentación (deslizador de cortes, ← →), hipótesis de la Tabla B con signos a favor (✓) y en contra (✗), Tabla A abajo. Pasar el ratón por un músculo o un signo lo resalta en todas partes. |
| **Reveal diagnosis** | El análisis es ciego: el diagnóstico (sugerido por el nombre de la carpeta) se destapa al final y se puede corregir. |
| **Overview** | Aciertos top-1/top-3 y sanos (solo casos revelados), tabla de cobertura por caso (muslo/pelvis/pierna, filas UNet vs MuscleMap), matriz de confusión, heatmap de grados y PCA exploratorio. |
| **Report** | Abre el informe HTML del caso en un iframe (misma Table A/B y normalidad). |
| **mini-muscle** | Genera una explicación divulgativa opcional con Gemma 2B local (Ollama). Nunca sustituye al informe determinista. |
| **Save CSV to docs/** | Guarda la Tabla A del caso en `docs/visualizer_exports/` (no va a git). |

Teclado: ← → cortes, ↑ ↓ casos.

## Qué se muestra exactamente (nada nuevo)

- **UNet v1**: `scratch/tableA/run_tableA.process_case` / `process_volume` (11 músculos, TTA, grasa por GMM).
  Serie: la de `config.py` si la carpeta es un caso conocido; si no, la mejor T1 axial por su cabecera.
  Normalidad solo si existe `scratch/tableA/artifacts/public_features.pkl`.
- **MuscleMap**: `muscledecode.case.analyse_case` (DICOM) o `muscledecode.dseg.analyse_pairs` (MareNostrum).
- **Tabla B**: siempre `scratch/tableA/table_b.match_case`, como en los notebooks: UNet v1 con grados
  (+ normalidad), MuscleMap con fracción grasa (`use_ff=True`), Hybrid con grados. Por eso Hybrid y
  MuscleMap pueden dar distinto top-1 con los mismos músculos. Las filas de MuscleMap sin confianza
  (`mm_segment` no la guarda) cuentan como confianza 1 para el adaptador.

## Pesos

| Modelo | Dónde |
|---|---|
| UNet v1 | `scratch/runs/unet2d_v1/best.pt` (o `models/unet2d_v1/best.pt`, o `MUSCLEDECODE_UNET=ruta`) |
| MuscleMap | `models/musclemap/` (`models/README.md`) |

Si falta uno, la interfaz funciona con el otro y lo indica arriba a la derecha.

## Modo ciego y seguridad

- **Por defecto, modo ciego**: IDs `H_<hash>`, sin nombres de carpeta, sin diagnóstico y sin “Reveal diagnosis”.
- Para demos locales: `--show-labels` (muestra nombres y permite revelar).
- El selector de carpetas muestra `case_001`, `case_002`, etc. en modo ciego.
- Solo escucha en `127.0.0.1`: nadie más puede abrirla.
- El servidor no lee imágenes: lista nombres de carpetas dentro de `docs/` (o `--data`) y pasa rutas al
  proceso de análisis (`worker.py`), que se **sella** (sin red, sin escribir a disco, sin subprocesos)
  antes de tocar ningún caso.
- Todo queda en memoria hasta cerrar el servidor. Lo único que se escribe es el CSV de *Save CSV*, en `docs/`.
- Los casos de MareNostrum se muestran como `H_<hash>` en modo ciego (o `<enfermedad> · case N` con `--show-labels`): nunca el nombre de la carpeta del caso.

## Demo rápida

```bash
# cargar todo al arrancar (rutas dentro de docs/)
.venv/bin/python scratch/visualizer/server.py --device cuda \
    --add-dicom "docs/Muscle Decode/casos" \
    --add-marenostrum docs/casos-todos-sanos-niix docs/casos-todos-sanos-OUTPUT
```

Velocidad: desde MareNostrum, segundos por caso. Desde DICOM, MuscleMap en CPU tarda unos 6 min por caso
(GPU: mucho menos); UNet v1 sale antes y la tabla se completa al terminar MuscleMap.
Opciones para ir más rápido: `--stride 2` y `--no-tta` (UNet v1).

## Archivos

| Archivo | Qué es |
|---|---|
| `server.py` | Servidor local (biblioteca estándar de Python), cola de trabajos, resultados en memoria |
| `worker.py` | Proceso de análisis sellado |
| `analysis.py` | Ejecuta UNet v1 + MuscleMap, monta Hybrid, Tabla B y los cortes para el visor |
| `static/` | La página: HTML, CSS y JS sin librerías externas (funciona sin internet) |

## mini-muscle (opcional)

La explicación divulgativa usa **Gemma 2B** vía Ollama, en local y por CPU:

```bash
ollama pull gemma2:2b
ollama serve
MUSCLEDECODE_LLM=gemma2:2b python scratch/visualizer/server.py --device cuda
```

En el caso, pulsa **mini-muscle**. El texto:

- se genera solo a partir de un JSON cerrado de hechos;
- se valida contra músculos, cifras, enfermedades y coverage;
- si `coverage < 0.5`, no puede concluir;
- si falla la validación o Ollama no está, se descarta;
- se muestra como “no validado clínicamente”.

## PCA y normalidad

- El PCA usa grados medios por músculo, con filtrado de cobertura, imputación por mediana y z-score antes del SVD.
- La normalidad usa los 17 controles públicos de `scratch/tableA/artifacts/public_features.pkl`.
- El informe HTML incluye una sección de normalidad cuando la fuente es UNet v1.

Tests: `tests/test_visualizer.py` (datos sintéticos).
