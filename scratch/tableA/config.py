"""Configuración del pipeline de features locales y Tabla A."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = BASE_DIR.parent

# Datos locales: solo lectura, nunca copiar ni escribir dentro
# MUSCLEDECODE_CASES cambia la ruta sin tocar el código (otra máquina).
CASES_ROOT = Path(os.environ.get("MUSCLEDECODE_CASES", Path.home() / "Escritorio" / "bits-2026" / "casos"))

# Datos públicos (entrenamiento/controles)
PUBLIC_ROOT = SCRATCH_DIR / "data" / "muscle"
# Checkpoint v1: MUSCLEDECODE_UNET, si no scratch/runs/unet2d_v1/best.pt, si no models/unet2d_v1/best.pt
_CKPT_PLACES = [SCRATCH_DIR / "runs" / "unet2d_v1" / "best.pt", SCRATCH_DIR.parent / "models" / "unet2d_v1" / "best.pt"]
CKPT_PATH = Path(os.environ.get("MUSCLEDECODE_UNET") or next((p for p in _CKPT_PLACES if p.exists()), _CKPT_PLACES[0]))
METADATA_PATH = BASE_DIR / "MRI_metadata.csv"

IMAGE_SIZE = 256
NUM_CLASSES = 12

CLASS_NAMES = [
    "background",
    "biceps_femoris_long_head",
    "biceps_femoris_short_head",
    "semitendinosus",
    "semimembranosus",
    "adductor_magnus",
    "vastus_intermedius",
    "vastus_lateralis",
    "vastus_medialis",
    "rectus_femoris",
    "gracilis",
    "sartorius",
]

# Serie de muslo seleccionada por descripción + z_max.
# El case_id es pseudonimizado: no se usa el nombre de la enfermedad en la tabla.
CASE_CONFIG = {
    "col6": {
        "case_id": "CASE_01",
        "series": "t1_tse_ax 2 blocs",
        "z_max": 200.0,
        "sequence": "T1",
        "assess_fat": True,
    },
    "dmd": {
        "case_id": "CASE_02",
        "series": "TIRM CAMES",
        "z_max": -371.0,
        "sequence": "TIRM",
        "assess_fat": False,
    },
    "lama2": {
        "case_id": "CASE_03",
        "series": "TRAT1 TSE",
        "z_max": -175.0,
        "sequence": "T1",
        "assess_fat": True,
    },
    "lmna": {
        "case_id": "CASE_04",
        "series": "t1_tse_TRA_448",
        "z_max": -133.0,
        "sequence": "T1",
        "assess_fat": True,
    },
    "ryr1": {
        "case_id": "CASE_05",
        "series": "t1_tse_TRA_448",
        "z_max": 60.0,
        "sequence": "T1",
        "assess_fat": True,
    },
    "sma": {
        "case_id": "CASE_06",
        "series": "t1_tse_ax 2 blocs",
        "z_max": 238.0,
        "sequence": "T1",
        "assess_fat": True,
    },
    "tk2": {
        "case_id": "CASE_07",
        "series": "TRAT1 TSE muslo",
        "z_max": -159.0,
        "sequence": "T1",
        "assess_fat": True,
    },
    "tpm3": {
        "case_id": "CASE_08",
        "series": "t1_tse_TRA_448",
        "z_max": -53.0,
        "sequence": "T1",
        "assess_fat": True,
    },
    "ttn": {
        "case_id": "CASE_09",
        "series": "t1_tse_ax 2 blocs",
        "z_max": 193.0,
        "sequence": "T1",
        "assess_fat": True,
    },
    # Controles locales aportados por el grupo.
    # Se usan como validación externa de normalidad, NO para calibrar rangos.
    "Normal 5y": {
        "case_id": "CASE_N05",
        "series": "TRAT1 TSE",
        "z_max": 222.8,
        "sequence": "T1",
        "assess_fat": True,
        "group": "normal",
    },
    "1 y definitive": {
        "case_id": "CASE_N19M",
        "series": "TRAT1 TSE",
        "z_max": 99.0,  # serie de 402 rows; 19 meses en el tag DICOM
        "sequence": "T1",
        "assess_fat": True,
        "group": "normal",
    },
}

# Alias cómodos para la CLI
CASE_ALIASES = {
    "normal_5y": "Normal 5y",
    "normal_19m": "1 y definitive",
}

# SEPN1 está vacía en la carpeta local
SKIP_CASES = {"sepn1"}
