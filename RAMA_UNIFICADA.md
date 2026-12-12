# Rama `tabla-a-unificada`: qué se ha hecho y qué falta

Rama que une `main` y `predictor-qc` y deja **una sola forma de obtener la Tabla A**.
No sustituye a `main`: está para revisarla y decidir si se fusiona.
El detalle del proyecto está en `ESTAT_PROJECTE.md` (sección 7: esta rama).

## Hecho

| Qué | Dónde |
|---|---|
| Merge de `predictor-qc` (segunda opinión UNet, regla de contraste < 1,8, controles sanos, Tabla B revisada). Su resultado se mantiene: en un caso real, las 54 filas de la Tabla A salen **idénticas** a las de su rama | `muscledecode/case.py`, `scratch_unet.py` |
| **Tabla A unificada**: `diagnose` acepta los casos como DICOM (`--dir`) o como resultados de `mm_segment` de MareNostrum (`--nifti` + `--dseg`), con el mismo análisis y los mismos controles de calidad | `case.analyse_regions`, `muscledecode/dseg.py` |
| `evaluate` también acepta las dos fuentes | `muscledecode/cli.py` |
| `--out docs/<archivo>.txt`: guarda la tabla, **solo dentro de `docs/`** (no va a git) | `cli.py` |
| `--blind`: un identificador por caso (C001…) y clave por caso al final | `case.diagnose_folder` |
| `--tta` arreglado (nunca había funcionado: faltaba la rotación) | `case._RotatedSegmenter` |
| Pesos en un solo sitio, `models/`, y la orden `weights` para comprobarlos; ya no hace falta `--models` | `models/README.md` |
| MareNostrum: flujo completo en 4 pasos, Tabla A en GPU (`table_a.slurm`); `setup_env_mn5.sh` ahora instala `mm_segment` | `scripts/marenostrum/README.md` |
| Limpieza: fuera `dcm2niix_lnx.zip` (no se usaba); documentación al día; hook de git activado en local | — |
| Tests: 55, todos pasan (incluye orientación de los `_dseg`, segunda opinión, `--out` solo en `docs/`) | `tests/test_dseg.py` |

Comprobado con datos reales: desde `_dseg` (21 casos) y desde DICOM (1 caso, ~6 min en CPU).

## Falta

1. **Pesos del UNet del compañero**: no están en esta máquina. Copiar `best.pt` a `models/unet2d_v1/`
   y comprobar con `python -m muscledecode.cli weights`. Sin ellos no hay segunda opinión (lo demás funciona).
2. **Probar en MareNostrum**: no se ha podido. Comprobado: las librerías existen para Python 3.11 con
   torch GPU, los scripts tienen sintaxis correcta y `table_a.slurm` funciona en una simulación local.
3. **Volver a segmentar en MareNostrum todas las series, también las T1**: en las segmentaciones actuales
   casi la mitad de los casos solo tiene una serie STIR o de pierna, y ahí no se puede medir la grasa.
4. **Revisar la regla de supresión grasa**: en un caso TTN, la serie `t1_tse_ax` del muslo salió como
   "fat-suppressed" (brillo grasa/músculo 0,51). Puede que esté descartando muslos T1 válidos.
5. **Pendientes de `ESTAT_PROJECTE.md`** (sección 5): repetir los 9 casos con las mejoras, preguntas a
   los mentores, revisión de la Tabla B por el ponente, demo.
6. **Normas de datos**: guardar la Tabla A con `--out` es una excepción a "solo por pantalla".
   Confirmarlo con el equipo y los mentores.
7. Decidir si esta rama se fusiona con `main`.

## Uso rápido

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
M=".venv/bin/python -m muscledecode.cli"
$M weights
$M diagnose --dir docs/casos --blind --table --out docs/tabla_a.txt                     # desde DICOM
$M diagnose --nifti <nifti> --dseg <dseg> --blind --table --out docs/tabla_a.txt         # desde MareNostrum
```
