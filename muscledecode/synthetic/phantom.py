"""Procedural T1-like axial phantom of both thighs (synthetic, no patient data).

Each phantom comes with exact ground truth: a label map (muscles 1-26 plus
auxiliary tissues), a Mercuri grade and the realised fat fraction for every
muscle. Used for tests, the public demo and calibrating the grader.

Image convention (radiological): anterior is up, the patient's right thigh
is on the image left.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from muscledecode import labels as L

# (code, centre_u, centre_v, radius_u, radius_v, angle_deg) in thigh units:
# u = lateral(-) -> medial(+), v = anterior(-) -> posterior(+).
_LAYOUT = [
    ("RF", 0.00, -0.64, 0.21, 0.15, 0),
    ("VI", 0.00, -0.30, 0.31, 0.14, 0),
    ("VL", -0.56, -0.22, 0.22, 0.40, -20),
    ("VM", 0.42, -0.40, 0.22, 0.28, 35),
    ("SA", 0.70, -0.12, 0.12, 0.09, 0),
    ("GR", 0.82, 0.30, 0.08, 0.13, 0),
    ("AL", 0.62, 0.10, 0.12, 0.10, 30),
    ("AB", 0.42, 0.13, 0.10, 0.08, 20),
    ("AM", 0.36, 0.38, 0.27, 0.18, 20),
    ("SM", 0.26, 0.63, 0.17, 0.14, 0),
    ("ST", 0.00, 0.76, 0.16, 0.12, 0),
    ("BL", -0.29, 0.62, 0.18, 0.16, 0),
    ("BB", -0.47, 0.30, 0.13, 0.15, 0),
]

# Fat-fraction band sampled for each Mercuri grade.
GRADE_FF_BAND = {0: (0.0, 0.03), 1: (0.06, 0.12), 2: (0.16, 0.27), 3: (0.34, 0.56), 4: (0.65, 0.88)}

# T1 relative intensities.
_I = {"air": 0.02, "fat": 1.0, "muscle": 0.30, "cortex": 0.05, "marrow": 0.85}

PATTERNS = {
    "normal": {c: 0 for c in L.CODES},
    "posterior_predominant": {
        "RF": 0, "VL": 1, "VI": 1, "VM": 1, "SA": 0, "GR": 0, "AL": 0, "AB": 1,
        "AM": 4, "SM": 3, "ST": 1, "BL": 3, "BB": 2,
    },
    "anterior_predominant": {
        "RF": 1, "VL": 3, "VI": 4, "VM": 3, "SA": 0, "GR": 0, "AL": 0, "AB": 1,
        "AM": 1, "SM": 0, "ST": 0, "BL": 1, "BB": 0,
    },
}


@dataclass
class Phantom:
    image: np.ndarray  # float32, scaled to ~[0, 2000]
    labels: np.ndarray  # int16, muscles 1-26 + auxiliary ids >= 100
    grades: dict[L.MuscleId, int]
    fat_fraction: dict[L.MuscleId, float]
    spacing: tuple[float, float] = (0.6, 0.6)
    meta: dict = field(default_factory=dict)

    @property
    def muscle_labels(self) -> np.ndarray:
        """Label map with only the muscles (what an expert would annotate)."""
        return np.where(self.labels < 100, self.labels, 0).astype(np.int16)


def _ellipse_dist(uu, vv, cu, cv, ru, rv, ang):
    """Normalised elliptical distance (1.0 on the ellipse border)."""
    a = np.deg2rad(ang)
    du, dv = uu - cu, vv - cv
    x = du * np.cos(a) + dv * np.sin(a)
    y = -du * np.sin(a) + dv * np.cos(a)
    return np.sqrt((x / ru) ** 2 + (y / rv) ** 2)


def _ellipse(uu, vv, cu, cv, ru, rv, ang):
    return _ellipse_dist(uu, vv, cu, cv, ru, rv, ang) <= 1.0


def disease_profile(disease: str, rng: np.random.Generator, jitter: float = 0.25):
    """Grades and intramuscular modes that follow a literature pattern.

    early -> 4, involved -> 3, spared -> 0, unlisted -> 1, then each muscle
    moves one grade up or down with probability `jitter` (biological and
    reader variability), independently per side.
    """
    from muscledecode.knowledge.patterns import load_patterns

    d = load_patterns()[disease]
    base = {c: 1 for c in L.CODES}
    base.update({c: 3 for c in d["involved"] if c in base})
    base.update({c: 4 for c in d["early"] if c in base})
    base.update({c: 0 for c in d["spared"] if c in base})
    grades, modes = {}, {}
    for m in L.ALL_MUSCLES:
        g = base[m.code]
        if rng.random() < jitter:
            g += int(rng.choice([-1, 1]))
        grades[m] = int(np.clip(g, 0, 4))
        modes[m] = d.get("distribution", {}).get(m.code, "patchy")
    return grades, modes


def _grades_for(pattern: str, rng: np.random.Generator) -> dict[L.MuscleId, int]:
    grades = {}
    if pattern == "random":
        for m in L.ALL_MUSCLES:
            grades[m] = int(rng.integers(0, 5))
        return grades
    base = PATTERNS[pattern]
    for m in L.ALL_MUSCLES:
        g = base[m.code]
        if pattern != "normal" and rng.random() < 0.2:  # mild asymmetry
            g = int(np.clip(g + rng.choice([-1, 1]), 0, 4))
        grades[m] = g
    return grades


def make_phantom(
    seed: int = 0,
    pattern: str = "random",
    shape: tuple[int, int] = (288, 480),
    noise: float = 0.03,
    bias: float = 0.12,
    truncate_px: int = 0,
) -> Phantom:
    """Generate one synthetic axial slice of both thighs.

    truncate_px > 0 blanks that many columns on the image right (patient
    left), simulating an incomplete field of view for "unable to assess".
    """
    rng = np.random.default_rng(seed)
    H, W = shape
    image = np.full(shape, _I["air"], np.float32)
    lab = np.zeros(shape, np.int16)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    if pattern.startswith("disease:"):
        grades, modes = disease_profile(pattern.split(":", 1)[1], rng)
    else:
        grades, modes = _grades_for(pattern, rng), {}
    ff_map = np.zeros(shape, np.float32)
    fat_fraction: dict[L.MuscleId, float] = {}

    radius = min(H * 0.40, W * 0.19) * rng.uniform(0.9, 1.05)
    for side, cx in (("R", W * 0.26), ("L", W * 0.74)):
        cx += rng.normal(0, 3)
        cy = H * 0.5 + rng.normal(0, 3)
        r = radius * rng.uniform(0.96, 1.04)
        s = 1.0 if side == "R" else -1.0  # medial direction in image x
        uu = (xx - cx) / r * s
        vv = (yy - cy) / r
        rot = rng.normal(0, 4)

        skin = _ellipse(uu, vv, 0, 0, 1.12, 1.02, rot)
        compartment = _ellipse(uu, vv, 0, 0, 0.93, 0.92, rot)
        lab[skin] = L.SUBCUT_FAT
        lab[compartment] = L.INTERMUSC_FAT

        # each muscle grows from its ellipse until it meets its neighbours
        dists = []
        for code, cu, cv, ru, rv, ang in _LAYOUT:
            j = rng.normal(0, 0.025, 2)
            k = rng.uniform(0.92, 1.08)
            dists.append(_ellipse_dist(uu, vv, cu + j[0], cv + j[1], ru * k, rv * k, ang + rot))
        dists = np.stack(dists)
        nearest = dists.argmin(0)
        grown = (dists.min(0) <= 1.45) & compartment
        lut = np.array([L.label_of(code, side) for code, *_ in _LAYOUT], np.int16)
        side_lab = np.where(grown, lut[nearest], 0).astype(np.int16)
        # fascia: 1-px gap between neighbouring muscles
        side_lab[find_boundaries(side_lab, mode="inner")] = 0
        lab[side_lab > 0] = side_lab[side_lab > 0]

        femur_c = (rng.normal(0, 0.02), 0.02 + rng.normal(0, 0.02))
        cortex = _ellipse(uu, vv, *femur_c, 0.17, 0.17, 0)
        marrow = _ellipse(uu, vv, *femur_c, 0.10, 0.10, 0)
        lab[cortex] = L.BONE_CORTEX
        lab[marrow] = L.BONE_MARROW

    # base intensities
    image[lab == L.SUBCUT_FAT] = _I["fat"]
    image[lab == L.INTERMUSC_FAT] = _I["fat"] * 0.95
    image[lab == L.BONE_CORTEX] = _I["cortex"]
    image[lab == L.BONE_MARROW] = _I["marrow"]

    # fat infiltration: smooth random field, top-ff fraction of each muscle
    field_ = ndi.gaussian_filter(rng.normal(size=shape), 2.5)
    for m in L.ALL_MUSCLES:
        mask = lab == m.label
        n = int(mask.sum())
        if n == 0:
            continue
        lo, hi = GRADE_FF_BAND[grades[m]]
        target = rng.uniform(lo, hi)
        vals = field_[mask]
        mode = modes.get(m, "patchy")
        if mode in ("rim", "core"):
            dist = ndi.distance_transform_edt(mask)[mask]
            dist = dist / max(dist.max(), 1e-6)  # 0 at border, 1 at centre
            vals = 0.25 * vals / (vals.std() + 1e-6) + (2 * (1 - dist) if mode == "rim" else 2 * dist)
        thr = np.quantile(vals, 1 - target) if target > 0 else np.inf
        local = (vals >= thr).astype(np.float32)
        ff_map[mask] = local
    ff_map = ndi.gaussian_filter(ff_map, 0.8)
    muscle = (lab >= 1) & (lab <= 2 * len(L.CODES))
    for m in L.ALL_MUSCLES:
        mask = lab == m.label
        if mask.any():
            fat_fraction[m] = float(ff_map[mask].mean())
    image[muscle] = _I["muscle"] * (1 - ff_map[muscle]) + _I["fat"] * ff_map[muscle]

    # smooth multiplicative bias field (coil inhomogeneity)
    by, bx = rng.normal(0, bias, 2)
    bias_field = 1 + by * (yy / H - 0.5) + bx * (xx / W - 0.5)
    image *= bias_field

    # Rician noise
    n1, n2 = rng.normal(0, noise, (2, *shape))
    image = np.sqrt((image + n1) ** 2 + n2**2).astype(np.float32)

    if truncate_px > 0:
        image[:, W - truncate_px :] = 0.0
        lab[:, W - truncate_px :] = 0

    # muscles cut away entirely by truncation have no ground truth
    for m in list(fat_fraction):
        if not (lab == m.label).any():
            del fat_fraction[m]

    return Phantom(
        image=(image * 1500).astype(np.float32),
        labels=lab,
        grades=grades,
        fat_fraction=fat_fraction,
        meta={"seed": seed, "pattern": pattern, "truncate_px": truncate_px,
              "modes": {str(m): v for m, v in modes.items() if v != "patchy"}},
    )
