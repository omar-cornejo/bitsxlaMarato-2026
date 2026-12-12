"""Table B: adaptador entre Table A (v1) y el clasificador de patrones.

No reimplementa Table B: usa muscledecode.knowledge.classifier.rank.

- Por defecto usa grados 0-4 (fat_fraction=None): el FF proxy de v1 no está
  calibrado contra normative_t1.json. Con use_ff=True usa FF calibrado
  (pipeline pretrained).
- Ignora checks cuyos músculos no existen en Table A (AL/AB, pelvis, pierna).
- La cobertura de checks se reporta y condiciona la interpretación.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# repo root: .../bitsxlaMarato-2026
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from muscledecode import labels as L
from muscledecode.knowledge.classifier import rank
from muscledecode.qc.rules import QCResult

from normality import evaluate_case_normality


KNOWN_DISEASE = {
    "col6": "COL6",
    "dmd": "DMD",
    "lama2": "LAMA2",
    "lmna": "LMNA",
    "ryr1": "RYR1",
    "sma": "SMA",
    "tk2": "TK2",
    "tpm3": "TPM3",
    "ttn": "TTN",
}

# De docs_public/TABLA_B_revision.md
FALSE_FIRST = {
    "DMD": 0.06,
    "COL6": 0.05,
    "LAMA2": 0.22,
    "LMNA": 0.22,
    "SEPN1": 0.09,
    "RYR1": 0.01,
    "TPM3": 0.09,
    "TTN": 0.06,
    "SMA": 0.03,
    "TK2": 0.17,
}

SIDE_TO_L = {"right": "R", "left": "L", "R": "R", "L": "L"}


@dataclass
class TableAMeasure:
    grade: int
    distribution: str = "diffuse"
    fat_fraction: float | None = None
    n_pixels: int = 0
    area_mm2: float = 0.0
    mean_intensity: float = 0.0
    ff_rim: float = float("nan")
    ff_core: float = float("nan")
    volume: str = "unknown"
    gradient: str = "unknown"


def table_a_to_measures(result, min_confidence=0.35, use_ff=False):
    """Convierte las filas de Table A en measures/qc del classifier."""
    measures = {}
    qc = {}

    for row in result.get("rows", []):
        code = row.get("code") or row.get("muscle")
        if code not in L.CODES:
            continue

        side = SIDE_TO_L.get(row.get("side"))
        if side is None:
            continue

        m = L.MuscleId(code, side)
        grade = row.get("grade")
        confidence = row.get("confidence") or 0.0
        status = row.get("status")

        assessable = (
            status != "unable_to_assess"
            and grade is not None
            and float(confidence) >= min_confidence
        )

        if not assessable:
            qc[m] = QCResult(False, row.get("reason") or "not assessable")
            continue

        measures[m] = TableAMeasure(
            grade=int(grade),
            distribution=row.get("distribution") or "unknown",
            fat_fraction=float(row["ff"]) if (use_ff and row.get("ff") is not None) else None,
            n_pixels=0,
            area_mm2=float(row.get("csa_mm2") or 0.0),
            mean_intensity=0.0,
            ff_rim=float(row["ff_rim"]) if row.get("ff_rim") is not None else float("nan"),
            ff_core=float(row["ff_core"]) if row.get("ff_core") is not None else float("nan"),
            volume=row.get("volume") or "unknown",
            gradient=row.get("gradient") or "unknown",
        )
        qc[m] = QCResult(True)

    return measures, qc


def _candidate_to_dict(c):
    return {
        "disease": c.disease,
        "name": c.name,
        "score": float(c.score),
        "coverage": float(c.coverage),
        "false_first": FALSE_FIRST.get(c.disease),
        "supporting": [
            {"kind": chk.kind, "text": chk.text, "result": float(chk.result), "weight": float(chk.weight),
             "muscles": list(chk.muscles)}
            for chk in c.supporting
        ],
        "against": [
            {"kind": chk.kind, "text": chk.text, "result": float(chk.result), "weight": float(chk.weight),
             "muscles": list(chk.muscles)}
            for chk in c.against
        ],
        "refs": list(c.refs[:4]),
        "caveats": list(c.caveats[:4]),
    }


def match_case(result, normal_ranges=None, use_ff=False):
    """Devuelve top-3 y estado de matching para un caso de Table A."""
    case_id = result.get("case_id")
    group = result.get("group", "disease")
    known = KNOWN_DISEASE.get(result.get("case_key"))

    out = {
        "case_id": case_id,
        "case_key": result.get("case_key"),
        "group": group,
        "known": known,
        "sequence": result.get("sequence"),
        "normal_status": None,
        "match_status": None,
        "note": None,
        "top1": None,
        "top1_score": None,
        "top1_coverage": None,
        "top1_false_first": None,
        "top3": [],
        "measures": None,
    }

    if result.get("sequence") == "TIRM":
        out["match_status"] = "unable_tirm"
        out["note"] = "TIRM: no se evalúa grasa con el modelo T1"
        return out

    if normal_ranges is not None:
        ev = evaluate_case_normality(result, normal_ranges)
        out["normal_status"] = ev["status"]
        if ev["status"] == "normal":
            out["match_status"] = "normal"
            out["note"] = "Dentro de rangos normales: no se busca patrón de enfermedad"
            return out

    measures, qc = table_a_to_measures(result, use_ff=use_ff)
    out["measures"] = len(measures)
    if not measures:
        out["match_status"] = "unable_to_assess"
        out["note"] = "Sin músculos evaluables para Table B"
        return out

    cands, note = rank(measures, qc)
    out["note"] = note

    if note:
        if "No muscle clearly affected" in note:
            out["match_status"] = "normal_or_early"
        else:
            out["match_status"] = "not_matchable"
        return out

    if not cands:
        out["match_status"] = "not_matchable"
        return out

    top = cands[:3]
    out["top3"] = [_candidate_to_dict(c) for c in top]
    out["top1"] = top[0].disease
    out["top1_score"] = float(top[0].score)
    out["top1_coverage"] = float(top[0].coverage)
    out["top1_false_first"] = FALSE_FIRST.get(top[0].disease)

    margin = top[0].score - top[1].score if len(top) > 1 else 1.0

    if top[0].coverage < 0.50:
        out["match_status"] = "low_coverage"
    elif top[0].score < 0.15:
        out["match_status"] = "not_catalogued"
    elif margin < 0.05:
        out["match_status"] = "ambiguous"
    else:
        out["match_status"] = "known_pattern"

    out["margin"] = float(margin)
    return out


def evaluate_matches(matches):
    """DataFrame resumen + métricas top-1/top-3."""
    if not matches:
        cols = [
            "case_id", "group", "known", "normal_status", "match_status",
            "top1", "top1_score", "top1_coverage", "top1_false_first",
            "top2", "top3", "top1_correct", "top3_correct",
        ]
        return pd.DataFrame(columns=cols), {
            "n_cases": 0, "n_disease": 0, "n_disease_eval": 0, "n_normal": 0,
            "top1": None, "top3": None, "n_top1": 0, "n_top3": 0,
            "n_coverage_ge50": 0, "top1_coverage_ge50": None,
            "top3_coverage_ge50": None, "n_low_coverage": 0,
            "n_unable": 0, "normal_ok": 0, "normal_n": 0, "interpretable_n": 0,
        }

    rows = []
    for m in matches:
        top3 = [x["disease"] for x in m.get("top3", [])]
        known = m.get("known")
        rows.append({
            "case_id": m["case_id"],
            "group": m["group"],
            "known": known,
            "normal_status": m.get("normal_status"),
            "match_status": m.get("match_status"),
            "top1": m.get("top1"),
            "top1_score": m.get("top1_score"),
            "top1_coverage": m.get("top1_coverage"),
            "top1_false_first": m.get("top1_false_first"),
            "top2": top3[1] if len(top3) > 1 else None,
            "top3": ", ".join(top3),
            "top1_correct": int(bool(known and m.get("top1") == known)),
            "top3_correct": int(bool(known and known in top3)),
        })

    df = pd.DataFrame(rows)

    disease = df[df["known"].notna()]
    normal = df[df["group"] == "normal"]

    not_assessable = ["unable_tirm", "unable_to_assess", "not_matchable"]
    disease_eval = disease[~disease["match_status"].isin(not_assessable)]

    interpretable = disease_eval[
        disease_eval["match_status"].isin(["known_pattern", "ambiguous", "low_coverage", "not_catalogued"])
    ]
    coverage_ok = disease_eval[
        disease_eval["top1_coverage"].fillna(0.0) >= 0.50
    ]

    summary = {
        "n_cases": len(df),
        "n_disease": len(disease),
        "n_disease_eval": len(disease_eval),
        "n_normal": len(normal),
        "top1": float(disease_eval["top1_correct"].mean()) if len(disease_eval) else None,
        "top3": float(disease_eval["top3_correct"].mean()) if len(disease_eval) else None,
        "n_top1": int(disease_eval["top1_correct"].sum()),
        "n_top3": int(disease_eval["top3_correct"].sum()),
        "n_coverage_ge50": len(coverage_ok),
        "top1_coverage_ge50": float(coverage_ok["top1_correct"].mean()) if len(coverage_ok) else None,
        "top3_coverage_ge50": float(coverage_ok["top3_correct"].mean()) if len(coverage_ok) else None,
        "n_low_coverage": int((df["match_status"] == "low_coverage").sum()),
        "n_unable": int(df["match_status"].isin(not_assessable).sum()),
        "normal_ok": int(normal["match_status"].isin(["normal", "normal_or_early"]).sum()) if len(normal) else 0,
        "normal_n": len(normal),
        "interpretable_n": len(interpretable),
    }

    return df, summary


def print_match(m):
    print(f"\n--- {m['case_id']} | group={m['group']} | known={m['known']} | {m['match_status']}")
    if m.get("normal_status"):
        print(f"    normal_status: {m['normal_status']}")
    if m.get("note"):
        print(f"    note: {m['note']}")
    if not m.get("top3"):
        return
    for i, c in enumerate(m["top3"], 1):
        print(
            f"    #{i} {c['disease']:6} score={c['score']:+.2f} "
            f"coverage={c['coverage']:.0%} false_first={c['false_first']}"
        )
        for chk in c["supporting"][:3]:
            print(f"        + {chk['text']}")
        for chk in c["against"][:2]:
            print(f"        - {chk['text']}")
