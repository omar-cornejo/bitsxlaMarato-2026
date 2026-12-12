"""Convierte los pesos MLX/safetensors de MuscleMap a un .pth para el pipeline.

Fuente alternativa si Zenodo no está accesible:
https://huggingface.co/MedMLX/musclemap-mlx

Uso:
    python convert_musclemap_hf.py

Descarga (si faltan) model.safetensors y config.json, y genera:
    models/musclemap/contrast_agnostic_wholebody_model.pth
    models/musclemap/contrast_agnostic_wholebody_model.json
"""

from pathlib import Path
import shutil
import sys

import torch
from safetensors.torch import load_file

BASE = Path(__file__).resolve().parents[2] / "models" / "musclemap"
SAFE = BASE / "model.safetensors"
CONFIG = BASE / "config_hf.json"
OUT_PTH = BASE / "contrast_agnostic_wholebody_model.pth"
OUT_JSON = BASE / "contrast_agnostic_wholebody_model.json"


def main():
    if not SAFE.exists():
        print(f"Falta {SAFE}.")
        print("Descárgalo de https://huggingface.co/MedMLX/musclemap-mlx/resolve/main/model.safetensors")
        return 1
    if not CONFIG.exists():
        print(f"Falta {CONFIG}.")
        print("Descárgalo de https://huggingface.co/MedMLX/musclemap-mlx/resolve/main/config.json")
        return 1

    state = load_file(str(SAFE))
    torch.save(state, OUT_PTH)
    shutil.copyfile(CONFIG, OUT_JSON)
    print(f"escrito {OUT_PTH} ({OUT_PTH.stat().st_size} bytes)")
    print(f"escrito {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
