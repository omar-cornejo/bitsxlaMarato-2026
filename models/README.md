# Pesos de los modelos (no van a git)

Copia aquí los pesos. El programa los busca en estas carpetas sin necesidad de opciones extra:

| Carpeta | Archivos | De dónde |
|---|---|---|
| `models/musclemap/` | `contrast_agnostic_wholebody_model.pth` + `.json` | MuscleMap cuerpo entero v1.4 (MIT), https://zenodo.org/records/21929873. Obligatorio para segmentar DICOM (`--dir`). |
| `models/unet2d_v1/` | `best.pt` (o la carpeta `best/` descomprimida) | UNet2D del equipo, entrenado solo con datos públicos (rama `scratch`, notebook `unet2d_v1`). Opcional: activa la segunda opinión en el muslo. |

Sin el UNet todo funciona igual, solo sin segunda opinión. `runs/unet2d_v1/best.pt` (donde lo deja el
notebook) también se acepta. Para otra ubicación: `--models DIR` (MuscleMap) o `MUSCLEDECODE_UNET=ruta` (UNet).

Comprobar qué pesos se encuentran:

```bash
.venv/bin/python -m muscledecode.cli weights
```
