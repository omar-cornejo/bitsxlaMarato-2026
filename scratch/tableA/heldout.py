"""Utilidades para procesar un caso held-out y compararlo con los locales.

No guarda DICOM, máscaras ni features de pacientes. El HTML se escribe en
`reports/`, que está en .gitignore, y solo con IDs ciegos.
"""

from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np

from config import CASE_CONFIG, CASES_ROOT
from pretrained_table_a import (
    pretrained_result_for_case,
    pretrained_results,
    result_from_dir,
)
from table_b import KNOWN_DISEASE, match_case


MIN_SHARED_MUSCLES = 8
REFERENCE_TARGET = 12


def blind_id(path: str | Path) -> str:
    """ID determinista y ciego a partir de la ruta, sin mostrar el nombre."""
    digest = hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:8]
    return f"H_{digest.upper()}"


def case_vector(res) -> dict:
    """FF y grado medios por código de músculo, solo lados evaluables."""
    if res is None:
        return {"ff": {}, "grade": {}}
    ff, grade = {}, {}
    for muscle, measure in res.measures.items():
        qc = res.qc.get(muscle)
        if qc is None or not qc.assessable:
            continue
        value = getattr(measure, "fat_fraction", None)
        if value is not None and np.isfinite(value):
            ff.setdefault(muscle.code, []).append(float(value))
        g = getattr(measure, "grade", None)
        if g is not None:
            grade.setdefault(muscle.code, []).append(float(g))
    return {
        "ff": {k: float(np.mean(v)) for k, v in ff.items()},
        "grade": {k: float(np.mean(v)) for k, v in grade.items()},
    }


def case_distance(a: dict, b: dict) -> dict | None:
    """Distancia media absoluta sobre músculos compartidos.

    Usa FF si hay suficientes músculos con FF en ambos casos; si no, grado/4.
    Penaliza que la comparación se apoye en pocos músculos.
    """
    shared_ff = sorted(set(a.get("ff", {})) & set(b.get("ff", {})))
    shared_grade = sorted(set(a.get("grade", {})) & set(b.get("grade", {})))

    if len(shared_ff) >= MIN_SHARED_MUSCLES:
        values = [abs(a["ff"][c] - b["ff"][c]) for c in shared_ff]
        metric = "ff"
        shared = shared_ff
    elif len(shared_grade) >= MIN_SHARED_MUSCLES:
        values = [abs(a["grade"][c] - b["grade"][c]) / 4.0 for c in shared_grade]
        metric = "grade"
        shared = shared_grade
    else:
        return None

    n = len(shared)
    distance = float(np.mean(values))
    distance *= 1.0 + max(0, REFERENCE_TARGET - n) / REFERENCE_TARGET
    return {"distance": distance, "n_shared": n, "metric": metric}


def label_for(case_key: str | None, group: str | None = None) -> str:
    if group == "normal":
        return "Normal"
    if not case_key:
        return "—"
    return KNOWN_DISEASE.get(case_key, "—")


def reference_from_result(result: dict) -> dict | None:
    case_key = result.get("case_key")
    res = result.get("_res")
    if not case_key or res is None:
        return None
    return {
        "case_id": result["case_id"],
        "case_key": case_key,
        "label": label_for(case_key, result.get("group")),
        "group": result.get("group"),
        "vector": case_vector(res),
        "n_assessed": result.get("n_assessed", 0),
        "sequence": result.get("sequence"),
    }


def build_local_references(segmenter, verbose=True, return_results=False):
    """Procesa los casos locales una vez y devuelve sus vectores de referencia."""
    if verbose:
        print("Procesando casos locales de referencia (pretrained 27)...")
    results = pretrained_results(segmenter=segmenter)
    refs = [ref for ref in (reference_from_result(r) for r in results) if ref]
    if verbose:
        print(f"  referencias locales: {len(refs)}")
    if return_results:
        return refs, results
    return refs


def nearest_cases(res, references, exclude_case_key=None, top=3) -> list[dict]:
    if res is None or not references:
        return []
    query = case_vector(res)
    rows = []
    for ref in references:
        if exclude_case_key and ref.get("case_key") == exclude_case_key:
            continue
        dist = case_distance(query, ref["vector"])
        if dist is None:
            continue
        rows.append(
            {
                "case_id": ref["case_id"],
                "case_key": ref.get("case_key"),
                "label": ref.get("label"),
                "group": ref.get("group"),
                "distance": dist["distance"],
                "n_shared": dist["n_shared"],
                "metric": dist["metric"],
            }
        )
    rows.sort(key=lambda r: (r["distance"], -r["n_shared"]))
    return rows[:top]


def process_result(result: dict, references=None, exclude_case_key=None) -> dict:
    """Añade Table B y vecindad local a un resultado ya calculado."""
    match = match_case(result, normal_ranges=None, use_ff=True)
    nearest = nearest_cases(
        result.get("_res"),
        references or [],
        exclude_case_key=exclude_case_key,
    )
    return {"result": result, "match": match, "nearest": nearest}


def process_folder(
    folder: str | Path,
    segmenter,
    case_id: str | None = None,
    group: str = "unknown",
    references: list[dict] | None = None,
    exclude_case_key: str | None = None,
) -> dict | None:
    """Procesa una carpeta y devuelve Table A, Table B y vecindad local."""
    folder = Path(folder)
    cid = case_id or blind_id(folder)
    result = result_from_dir(folder, segmenter, case_id=cid, group=group)
    if result is None:
        return None
    return process_result(result, references, exclude_case_key=exclude_case_key)


def process_local_case(
    case_key: str,
    segmenter,
    blind: bool = False,
    references: list[dict] | None = None,
) -> dict | None:
    """Procesa un caso local como si fuera held-out, opcionalmente con ID ciego."""
    cfg = CASE_CONFIG[case_key]
    case_dir = CASES_ROOT / case_key
    cid = blind_id(case_dir) if blind else cfg["case_id"]
    result = pretrained_result_for_case(
        case_key,
        segmenter,
        case_id=cid,
        group=cfg.get("group", "disease"),
    )
    if result is None:
        return None
    return process_result(
        result,
        references,
        exclude_case_key=case_key if blind else None,
    )
