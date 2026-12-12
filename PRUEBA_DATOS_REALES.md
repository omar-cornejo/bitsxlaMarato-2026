# Probar con los datos reales

Todo esto lo ejecuta **una persona del equipo**, en **su propia terminal**
(no dentro de un asistente de IA en la nube, porque entonces la salida
viajaría a la nube). Idealmente en el entorno aprobado por la organización.

Estado actual: la segmentación automática (fase 1) aún no existe. Con datos
reales se puede probar ya:

1. **`inspect`**: describe la carpeta de casos con datos agregados y busca texto incrustado.
2. **`classify`**: sugerencias de enfermedad a partir de los grados de Mercuri del experto.

## 0. Preparación (una vez)

```bash
cd bitsxlaMarato-2026
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
git config core.hooksPath scripts/hooks
.venv/bin/python -m pytest          # debe salir "45 passed"
docker build -t muscledecode .      # opcional, para la ejecución sellada
```

## 1. Describir los casos (seguro de compartir)

```bash
# sin Docker
.venv/bin/python -m muscledecode.cli inspect --dir /ruta/a/casos --check-pixels

# sellado: sin red, sistema de ficheros de solo lectura, casos montados :ro
docker run --rm --network none --read-only --cap-drop ALL \
  -v /ruta/a/casos:/casos:ro muscledecode inspect --dir /casos --check-pixels
```

La salida solo tiene recuentos y rangos (formatos, secuencias, tamaños, si hay
segmentaciones DICOM-SEG/RTSTRUCT, pistas de Dixon). No imprime nombres, IDs,
fechas, UIDs ni rutas, así que se puede pasar al resto del equipo.
Si aparece `images flagged for possible burned-in text: N` con N > 0, avisad a
los mentores (`--list-flagged` muestra qué ficheros, **solo para vosotros**).

## 2. Sugerencias a partir de los grados del experto

```bash
.venv/bin/python -m muscledecode.cli template > grades.csv
```

Rellenad una fila por caso: `case` (identificador local), `diagnosis` (si se
conoce: DMD, COL6, LAMA2, LMNA, SEPN1, RYR1, TPM3, TTN, SMA, TK2 u otro texto)
y un grado Mercuri **entero 0-4** por músculo y lado (`RF_R`, `RF_L`, ...).
Vacío o `NA` = no valorable. Si el experto usa 2a/2b o una escala 0-5, decidlo
antes de convertir.

```bash
# por caso (solo en vuestra pantalla)
.venv/bin/python -m muscledecode.cli classify --csv grades.csv

# solo el resumen agregado (top-1 / top-3)
.venv/bin/python -m muscledecode.cli classify --csv grades.csv --summary-only
```

Con Docker: `-v /ruta/carpeta_csv:/in:ro muscledecode classify --csv /in/grades.csv --summary-only`.

## 3. Clasificar las imágenes (segmentación + grados + patrón)

Necesita los pesos de MuscleMap (MIT), descargados desde el navegador en
`models/musclemap/` (git los ignora). Preferido: modelo de cuerpo entero v1.4,
https://zenodo.org/records/21929873 (`contrast_agnostic_wholebody_model.pth` y
`.json`). Alternativa: modelo de muslo, https://zenodo.org/records/19633000.
El programa comprueba que el `.pth` sea realmente un fichero de pesos.

Para ver qué cubre cada serie, o la segmentación de un caso, en una ventana y
sin guardar nada: `.venv/bin/python -m muscledecode.cli view --dir docs/casos/dmd`
y `.venv/bin/python -m muscledecode.cli diagnose --dir docs/casos/dmd --show`.

La carpeta de casos tiene una subcarpeta por enfermedad (`dmd`, `col6`, ...):
el nombre se usa como referencia. Cada estudio DICOM dentro de una subcarpeta
es un caso; se elige automáticamente la serie axial T1 que muestra el muslo
(se prueba cada bloque segmentando unos cortes). Estudios sin muslo se marcan
como `skipped: no thigh series found`.

```bash
.venv/bin/pip install -r requirements.txt     # añade torch (CPU) y monai
.venv/bin/python -m muscledecode.cli evaluate --dir docs/casos            # por caso, en pantalla
.venv/bin/python -m muscledecode.cli evaluate --dir docs/casos --summary-only
```

Sellado: `docker build -t muscledecode .` (con los pesos ya en `models/musclemap/`) y
`docker run --rm --network none --read-only --cap-drop ALL -v "$PWD/docs/casos":/data:ro muscledecode evaluate --dir /data --summary-only`.

Salida: por caso, cuántos cortes y músculos se han podido valorar y las 3
enfermedades sugeridas; al final, top-1, top-3 y matriz de confusión.

## Reglas

- El CSV con grados y diagnósticos es dato de paciente: se queda en el entorno
  aprobado. `.gitignore` y el hook de pre-commit bloquean `*.csv`.
- No redirijáis la salida por caso a ficheros (`> salida.txt`) ni hagáis capturas públicas.
- Fuera del entorno aprobado: solo la salida de `inspect` y la de `--summary-only`. Si una
  enfermedad tiene 1-2 casos, sus cifras por enfermedad identifican casi a un
  paciente: compartid solo el total.
- Si `--check-pixels` marca texto incrustado: parad y avisad a los mentores.
