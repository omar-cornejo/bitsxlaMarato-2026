"""Features por músculo, grados y Tabla A."""

from collections import defaultdict

import numpy as np
from scipy import ndimage
from sklearn.mixture import GaussianMixture

from config import CLASS_NAMES


GRADE_THRESHOLDS = (0.05, 0.30, 0.60, 0.90)

MUSCLE_TO_CODE = {
    "rectus_femoris": "RF",
    "vastus_lateralis": "VL",
    "vastus_intermedius": "VI",
    "vastus_medialis": "VM",
    "sartorius": "SA",
    "gracilis": "GR",
    "adductor_magnus": "AM",
    "semimembranosus": "SM",
    "semitendinosus": "ST",
    "biceps_femoris_long_head": "BL",
    "biceps_femoris_short_head": "BB",
}

# Filas extra que Table B usa pero el modelo v1 no segmenta.
EXTRA_MUSCLES = [
    ("adductor_longus", "AL"),
    ("adductor_brevis", "AB"),
]

CODE_ORDER = ["RF", "VL", "VI", "VM", "SA", "GR", "AM", "SM", "ST", "BL", "BB", "AL", "AB"]


def ff_gmm(values):
    """FF proxy con GMM de 2 componentes. Devuelve None si no es fiable."""
    values = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    if values.shape[0] < 50:
        return None
    if float(values.std()) < 1e-3:
        return None

    try:
        gm = GaussianMixture(
            n_components=2,
            random_state=0,
            reg_covar=1e-3,
            max_iter=200,
        ).fit(values)
    except Exception:
        return None

    means = gm.means_.ravel()
    fat_idx = int(np.argmax(means))
    return float(gm.weights_[fat_idx])


def grade_from_ff(ff):
    if ff is None:
        return None
    if ff < GRADE_THRESHOLDS[0]:
        return 0
    if ff < GRADE_THRESHOLDS[1]:
        return 1
    if ff < GRADE_THRESHOLDS[2]:
        return 2
    if ff < GRADE_THRESHOLDS[3]:
        return 3
    return 4


def intensity_distribution(img, mask):
    """Rim/core/diffuse a partir de la intensidad media de borde vs centro.

    No usa GMM: solo mira si el borde es más brillante que el centro.
    """
    if mask.sum() < 100:
        return "unknown", None, None

    dist = ndimage.distance_transform_edt(mask)
    if dist.max() < 3:
        return "unknown", None, None

    core = mask & (dist >= 0.5 * dist.max())
    rim = mask & ~core

    if core.sum() < 30 or rim.sum() < 30:
        return "unknown", None, None

    rim_mean = float(img[rim].mean())
    core_mean = float(img[core].mean())

    p1, p99 = np.percentile(img[mask], [1, 99])
    threshold = 0.10 * (p99 - p1)
    if threshold <= 1e-6:
        return "unknown", rim_mean, core_mean

    if rim_mean - core_mean > threshold:
        return "rim", rim_mean, core_mean
    if core_mean - rim_mean > threshold:
        return "core", rim_mean, core_mean
    return "diffuse", rim_mean, core_mean


def _gradient_from_records(records):
    """Proximal/distal/uniform a partir de la FF en cortes proximales vs distales."""
    vals = [r for r in records if r.get("ff") is not None]
    if len(vals) < 4:
        return "unknown"

    z = np.array([r["z"] for r in vals], dtype=float)
    ff = np.array([r["ff"] for r in vals], dtype=float)
    med = float(np.median(z))

    prox = ff[z >= med]
    distal = ff[z < med]
    if len(prox) < 2 or len(distal) < 2:
        return "unknown"

    d = float(np.median(prox) - np.median(distal))
    if d > 0.10:
        return "proximal"
    if d < -0.10:
        return "distal"
    return "uniform"


def volume_ranges_from_cases(control_cases):
    """Percentiles p10/p90 de csa_norm por músculo en controles."""
    by_muscle = defaultdict(list)
    for case in control_cases:
        for row in case["rows"]:
            if row.get("csa_norm", 0.0) > 0:
                by_muscle[row["muscle"]].append(float(row["csa_norm"]))

    out = {}
    for muscle, values in by_muscle.items():
        if len(values) < 4:
            continue
        out[muscle] = {
            "p10": float(np.percentile(values, 10)),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
            "n": len(values),
        }
    return out


def add_volume_labels(rows, volume_ranges):
    """Añade atrophy/normal/hypertrophy usando percentiles de controles."""
    for row in rows:
        muscle = row.get("muscle")
        csa_norm = row.get("csa_norm", 0.0)
        norm = volume_ranges.get(muscle) if volume_ranges else None

        if not norm or csa_norm <= 0:
            row["volume"] = "unknown"
            continue

        if csa_norm < norm["p10"]:
            row["volume"] = "atrophy"
        elif csa_norm > norm["p90"]:
            row["volume"] = "hypertrophy"
        else:
            row["volume"] = "normal"

    return rows


def compute_slice_records(
    case_id,
    series,
    slice_index,
    z,
    img,
    mask,
    conf_map,
    spacing,
    midline,
    sequence,
    assess_fat,
    disagreement=0.0,
):
    """Una fila por músculo y lado para un corte."""
    records = []
    h, w = img.shape
    xx = np.arange(w)[None, :]
    right_mask = xx < midline
    left_mask = ~right_mask

    for c, name in enumerate(CLASS_NAMES[1:], start=1):
        m = mask == c
        n = int(m.sum())
        if n < 50:
            continue

        code = MUSCLE_TO_CODE.get(name, "?")
        ff_full = ff_gmm(img[m]) if assess_fat else None
        csa_full = float(n * spacing[0] * spacing[1])
        conf_full = float(conf_map[m].mean()) if conf_map is not None else 1.0
        conf_full *= max(0.0, 1.0 - float(disagreement))

        for side, side_mask in (("right", m & right_mask), ("left", m & left_mask)):
            ns = int(side_mask.sum())
            if ns < 50:
                records.append({
                    "case_id": case_id,
                    "series": series,
                    "slice_index": int(slice_index),
                    "z": float(z),
                    "muscle": name,
                    "code": code,
                    "region": "thigh",
                    "side": side,
                    "ff": None,
                    "distribution": "unknown",
                    "ff_rim": None,
                    "ff_core": None,
                    "csa_mm2": 0.0,
                    "csa_full_mm2": csa_full,
                    "confidence": 0.0,
                    "sequence": sequence,
                    "assess_fat": bool(assess_fat),
                    "n_voxels": ns,
                })
                continue

            if not assess_fat:
                ff_side = None
                distribution, ff_rim, ff_core = "unknown", None, None
            else:
                ff_side = ff_full if ns < 200 else ff_gmm(img[side_mask])
                distribution, ff_rim, ff_core = intensity_distribution(img, side_mask)

            conf_side = float(conf_map[side_mask].mean()) if conf_map is not None else 1.0
            conf_side *= max(0.0, 1.0 - float(disagreement))

            records.append({
                "case_id": case_id,
                "series": series,
                "slice_index": int(slice_index),
                "z": float(z),
                "muscle": name,
                "code": code,
                "region": "thigh",
                "side": side,
                "ff": ff_side,
                "distribution": distribution,
                "ff_rim": ff_rim,
                "ff_core": ff_core,
                "csa_mm2": float(ns * spacing[0] * spacing[1]),
                "csa_full_mm2": csa_full,
                "confidence": conf_side,
                "disagreement": float(disagreement),
                "sequence": sequence,
                "assess_fat": bool(assess_fat),
                "n_voxels": ns,
            })

    return records


def _status_from(ff, grade, asymmetry, confidence, assess_fat, csa):
    if not assess_fat:
        return "unable_to_assess", "Secuencia TIRM: no se evalúa grasa con modelo T1"
    if csa <= 0 or ff is None:
        return "unable_to_assess", "Músculo no segmentado o FF no fiable"
    if confidence is not None and confidence < 0.45:
        return "unable_to_assess", "Confianza de segmentación baja"
    if grade is not None and grade >= 2:
        return "affected", "Grado de grasa >= 2"
    if asymmetry is not None and asymmetry > 0.30:
        return "affected", "Asimetría > 0.30"
    if grade is not None and grade <= 1 and (asymmetry is None or asymmetry < 0.15):
        return "preserved", "Grado 0-1 y asimetría < 0.15"
    return "indeterminate", "Patrón intermedio o confianza limitada"


def aggregate_records(records, case_id, series, sequence, assess_fat, coverage, group="disease"):
    """Agrega los cortes en una fila por músculo y lado."""
    if not records:
        return []

    by_key = defaultdict(list)
    for r in records:
        by_key[(r["muscle"], r["side"])].append(r)

    csa_max_by_key = {}
    for key, rs in by_key.items():
        csa_max_by_key[key] = max((r["csa_mm2"] for r in rs), default=0.0)

    total_csa = sum(csa_max_by_key.values())
    if total_csa <= 0:
        total_csa = 1.0

    # Asimetría por músculo en el corte con mayor CSA total (L+R)
    by_muscle = defaultdict(lambda: {"right": {}, "left": {}})
    for r in records:
        by_muscle[r["muscle"]][r["side"]][r["slice_index"]] = r

    asymmetry_by_muscle = {}
    best_slice_by_muscle = {}
    for muscle, sides in by_muscle.items():
        all_slices = set(sides["right"].keys()) | set(sides["left"].keys())
        best_s = None
        best_total = -1.0
        for s in all_slices:
            rr = sides["right"].get(s)
            rl = sides["left"].get(s)
            total = (rr["csa_mm2"] if rr else 0.0) + (rl["csa_mm2"] if rl else 0.0)
            if total > best_total:
                best_total = total
                best_s = s

        best_slice_by_muscle[muscle] = best_s
        rr = sides["right"].get(best_s) if best_s is not None else None
        rl = sides["left"].get(best_s) if best_s is not None else None
        if rr and rl and rr["csa_mm2"] > 0 and rl["csa_mm2"] > 0:
            denom = (rr["csa_mm2"] + rl["csa_mm2"]) / 2.0
            asymmetry_by_muscle[muscle] = abs(rr["csa_mm2"] - rl["csa_mm2"]) / (denom + 1e-6)
        else:
            asymmetry_by_muscle[muscle] = None

    rows = []
    for (muscle, side), rs in sorted(by_key.items()):
        valid = [r for r in rs if r["csa_mm2"] > 0]
        if not valid:
            continue

        csa_max = max(r["csa_mm2"] for r in valid)
        csa_mean = float(np.mean([r["csa_mm2"] for r in valid]))
        conf = float(np.mean([r["confidence"] for r in valid]))

        ff_values = [r["ff"] for r in valid if r["ff"] is not None]
        ff_median = float(np.median(ff_values)) if ff_values else None
        grade = grade_from_ff(ff_median) if assess_fat else None

        asym = asymmetry_by_muscle.get(muscle)
        status, reason = _status_from(ff_median, grade, asym, conf, assess_fat, csa_max)

        best_slice = best_slice_by_muscle.get(muscle)
        best_record = next(
            (r for r in valid if r["slice_index"] == best_slice),
            valid[0],
        )

        rows.append({
            "case_id": case_id,
            "group": group,
            "muscle": muscle,
            "code": MUSCLE_TO_CODE.get(muscle, "?"),
            "region": "thigh",
            "side": side,
            "ff": ff_median,
            "grade": grade,
            "distribution": best_record.get("distribution", "unknown"),
            "volume": "unknown",
            "gradient": _gradient_from_records(valid),
            "ff_rim": best_record.get("ff_rim"),
            "ff_core": best_record.get("ff_core"),
            "csa_mm2": float(csa_max),
            "csa_mean_mm2": csa_mean,
            "csa_norm": float(csa_max / total_csa),
            "asymmetry": float(asym) if asym is not None else None,
            "status": status,
            "reason": reason,
            "confidence": conf,
            "evidence": {
                "series": series,
                "slice_index": int(best_slice) if best_slice is not None else None,
                "slices_used": len(valid),
            },
            "sequence": sequence,
            "coverage": coverage,
        })

    # Garantiza las filas de los 11 músculos segmentados.
    existing = {(r["muscle"], r["side"]) for r in rows}
    for muscle in CLASS_NAMES[1:]:
        for side in ("right", "left"):
            if (muscle, side) in existing:
                continue
            rows.append({
                "case_id": case_id,
                "group": group,
                "muscle": muscle,
                "code": MUSCLE_TO_CODE.get(muscle, "?"),
                "region": "thigh",
                "side": side,
                "ff": None,
                "grade": None,
                "distribution": "unknown",
                "volume": "unknown",
                "gradient": "unknown",
                "ff_rim": None,
                "ff_core": None,
                "csa_mm2": 0.0,
                "csa_mean_mm2": 0.0,
                "csa_norm": 0.0,
                "asymmetry": None,
                "status": "unable_to_assess",
                "reason": "Músculo no segmentado o sin cobertura",
                "confidence": 0.0,
                "evidence": {"series": series, "slice_index": None, "slices_used": 0},
                "sequence": sequence,
                "coverage": coverage,
            })

    # AL/AB no están en los labels públicos de v1: se añaden como no evaluables.
    for muscle, code in EXTRA_MUSCLES:
        for side in ("right", "left"):
            rows.append({
                "case_id": case_id,
                "group": group,
                "muscle": muscle,
                "code": code,
                "region": "thigh",
                "side": side,
                "ff": None,
                "grade": None,
                "distribution": "unknown",
                "volume": "unknown",
                "gradient": "unknown",
                "ff_rim": None,
                "ff_core": None,
                "csa_mm2": 0.0,
                "csa_mean_mm2": 0.0,
                "csa_norm": 0.0,
                "asymmetry": None,
                "status": "unable_to_assess",
                "reason": "AL/AB no segmentados por v1 (sin labels públicos)",
                "confidence": 0.0,
                "evidence": {"series": series, "slice_index": None, "slices_used": 0},
                "sequence": sequence,
                "coverage": coverage,
            })

    coverage["detected_muscles"] = len({
        r["muscle"] for r in rows if r["csa_mm2"] > 0
    })

    return rows


def build_table_a(rows):
    """Ordena las filas para presentación."""
    order = {code: i for i, code in enumerate(CODE_ORDER)}
    return sorted(rows, key=lambda r: (order.get(r.get("code"), 99), r["side"]))
