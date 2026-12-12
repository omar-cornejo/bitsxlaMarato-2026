"""Label convention shared by every module.

13 thigh muscles: the 11 of the public multi-ethnic thigh MRI dataset
(Hirriririir/Multimodal-Multiethnic-Thigh-Muscle-MRI-analysis) plus adductor
longus and brevis, which MuscleMap also labels and which are key
discriminators between diseases (see knowledge/patterns.yaml).

Label ids: right side 1-13, left side 14-26 (same order). 0 = background.
Auxiliary tissue ids (only in synthetic ground truth): 100+.
"""
from __future__ import annotations

from dataclasses import dataclass

MUSCLES: list[tuple[str, str, str]] = [
    # (code, name, compartment)
    ("RF", "rectus femoris", "anterior"),
    ("VL", "vastus lateralis", "anterior"),
    ("VI", "vastus intermedius", "anterior"),
    ("VM", "vastus medialis", "anterior"),
    ("SA", "sartorius", "anterior"),
    ("GR", "gracilis", "medial"),
    ("AM", "adductor magnus", "medial"),
    ("SM", "semimembranosus", "posterior"),
    ("ST", "semitendinosus", "posterior"),
    ("BL", "biceps femoris long head", "posterior"),
    ("BB", "biceps femoris short head", "posterior"),
    ("AL", "adductor longus", "medial"),
    ("AB", "adductor brevis", "medial"),
]
CODES = [m[0] for m in MUSCLES]
NAMES = {m[0]: m[1] for m in MUSCLES}
COMPARTMENT = {m[0]: m[2] for m in MUSCLES}
SIDES = ("R", "L")
SIDE_NAME = {"R": "right", "L": "left"}

# auxiliary tissues (synthetic ground truth only)
SUBCUT_FAT = 100
BONE_CORTEX = 101
BONE_MARROW = 102
INTERMUSC_FAT = 103


@dataclass(frozen=True)
class MuscleId:
    code: str
    side: str

    @property
    def label(self) -> int:
        return label_of(self.code, self.side)

    @property
    def name(self) -> str:
        return f"{SIDE_NAME[self.side]} {NAMES[self.code]}"

    def __str__(self) -> str:
        return f"{self.code}-{self.side}"


def label_of(code: str, side: str) -> int:
    return CODES.index(code) + 1 + (0 if side == "R" else len(CODES))


def muscle_of(label: int) -> MuscleId:
    if not 1 <= label <= 2 * len(CODES):
        raise ValueError(f"not a muscle label: {label}")
    side = "R" if label <= len(CODES) else "L"
    return MuscleId(CODES[(label - 1) % len(CODES)], side)


ALL_MUSCLES = [MuscleId(c, s) for s in SIDES for c in CODES]

# Modified Mercuri scale (0-4) as fat-fraction bands used by the synthetic
# generator and as the starting point of the grader thresholds.
MERCURI_DESC = {
    0: "normal appearance",
    1: "mild, traces of increased signal",
    2: "moderate, <30% of the muscle volume",
    3: "severe, 30-60% of the muscle volume",
    4: "end-stage, >60% of the muscle volume",
}


# MuscleMap whole-body label ids (left ends in 1, right ends in 2).
MUSCLEMAP_IDS = {
    "VL": 710, "VI": 711, "VM": 712, "RF": 713, "SA": 714, "GR": 715, "SM": 716,
    "ST": 717, "BL": 718, "BB": 719, "AM": 720, "AL": 721, "AB": 722,
}


def from_musclemap(code_id: int) -> int:
    """Map a MuscleMap label id (e.g. 7182 = right BF long head) to ours."""
    base, last = divmod(code_id, 10)
    code = next((c for c, b in MUSCLEMAP_IDS.items() if b == base), None)
    if code is None or last not in (1, 2):
        return 0
    return label_of(code, "L" if last == 1 else "R")
