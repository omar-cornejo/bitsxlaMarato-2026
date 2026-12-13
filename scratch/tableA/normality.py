"""Rangos de normalidad a partir de controles públicos."""

import json
import random
from pathlib import Path

import warnings
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

from config import CLASS_NAMES

MUSCLES = CLASS_NAMES[1:]


def _case_values(case, muscle):
    rows = [r for r in case["rows"] if r["muscle"] == muscle]
    if not rows:
        return np.nan, np.nan, np.nan

    ff = [r["ff"] for r in rows if r["ff"] is not None]
    asym = [r["asymmetry"] for r in rows if r["asymmetry"] is not None]
    csa = [r["csa_norm"] for r in rows if r["csa_norm"] is not None]

    return (
        float(np.mean(ff)) if ff else np.nan,
        float(np.mean(asym)) if asym else np.nan,
        float(np.sum(csa)) if csa else np.nan,
    )


def feature_vector(case, muscles=MUSCLES):
    """Vector 11 x 3: FF, asimetría, CSA normalizada."""
    vals = []
    for m in muscles:
        vals.extend(_case_values(case, m))
    return np.array(vals, dtype=np.float64)


def feature_matrix(cases, muscles=MUSCLES):
    return np.stack([feature_vector(c, muscles) for c in cases], axis=0)


def split_controls(controls, cal_frac=10 / 17, seed=42):
    controls = list(controls)
    rng = random.Random(seed)
    rng.shuffle(controls)
    n_cal = max(1, min(len(controls) - 1, int(round(len(controls) * cal_frac))))
    return controls[:n_cal], controls[n_cal:]


def compute_normality(controls, seed=42):
    if len(controls) < 4:
        raise RuntimeError(f"Necesito al menos 4 controles; hay {len(controls)}")

    cal, val = split_controls(controls, seed=seed)
    X_cal = feature_matrix(cal)
    X_val = feature_matrix(val)

    # Imputación con media de calibración para el Mahalanobis
    with np.errstate(all="ignore"):
        mean = np.nanmean(X_cal, axis=0)
    mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)

    X_cal_i = np.where(np.isnan(X_cal), mean, X_cal)
    X_val_i = np.where(np.isnan(X_val), mean, X_val)

    # Con pocos controles (n < 33), la covarianza completa es inestable.
    # Usamos Mahalanobis diagonal, que es robusto con n pequeño.
    var = np.nanvar(X_cal_i, axis=0)
    var = np.where(np.isfinite(var) & (var > 1e-6), var, 1.0)
    inv_cov = np.diag(1.0 / var)

    def mahal(x):
        d = x - mean
        return np.sqrt(np.einsum("ij,jk,ik->i", d, inv_cov, d))

    d_cal = mahal(X_cal_i)
    threshold = float(np.percentile(d_cal, 95))
    d_val = mahal(X_val_i)

    def _pct(values, q, default):
        with np.errstate(all="ignore"):
            v = float(np.nanpercentile(values, q))
        return default if not np.isfinite(v) else v

    per_muscle = {}
    for i, m in enumerate(MUSCLES):
        ff = X_cal[:, i * 3]
        asym = X_cal[:, i * 3 + 1]
        csa = X_cal[:, i * 3 + 2]
        per_muscle[m] = {
            "ff_p5": _pct(ff, 5, 0.0),
            "ff_p95": _pct(ff, 95, 1.0),
            "asym_p5": _pct(asym, 5, 0.0),
            "asym_p95": _pct(asym, 95, 1.0),
            "csa_norm_p5": _pct(csa, 5, 0.0),
            "csa_norm_p95": _pct(csa, 95, 1.0),
        }

    return {
        "n_controls": len(controls),
        "calibration_ids": [c["case_id"] for c in cal],
        "validation_ids": [c["case_id"] for c in val],
        "per_muscle": per_muscle,
        "mahalanobis_threshold_p95": threshold,
        "validation_mahalanobis": [float(x) for x in d_val],
        "validation_outside": int(np.sum(d_val > threshold)),
    }


def evaluate_case_normality(case, ranges):
    """Devuelve flags por músculo y estado global."""
    flags = []
    for m in MUSCLES:
        ff, asym, csa = _case_values(case, m)
        r = ranges["per_muscle"][m]

        if not np.isnan(ff):
            if ff > r["ff_p95"]:
                flags.append({"muscle": m, "feature": "ff", "value": ff, "threshold": r["ff_p95"]})
        if not np.isnan(asym):
            if asym > r["asym_p95"]:
                flags.append({"muscle": m, "feature": "asymmetry", "value": asym, "threshold": r["asym_p95"]})
        if not np.isnan(csa):
            if csa < r["csa_norm_p5"] or csa > r["csa_norm_p95"]:
                flags.append({"muscle": m, "feature": "csa_norm", "value": csa, "threshold": (r["csa_norm_p5"], r["csa_norm_p95"])})

    if len(flags) == 0:
        status = "normal"
    elif len(flags) <= 2:
        status = "borderline"
    else:
        status = "outside_normal_range"

    return {"status": status, "n_flags": len(flags), "flags": flags}


def save_normality(ranges, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(ranges, f, indent=2)
    return path
