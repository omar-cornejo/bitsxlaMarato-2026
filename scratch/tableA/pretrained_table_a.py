"""Table A con el pipeline pretrained (MuscleMap whole-body, 27 músculos).

Lee DICOM en memoria, usa `muscledecode.case.analyse_case` y exporta
las filas de Table A con AL/AB, pelvis y pierna.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from muscledecode import labels as L
from muscledecode.case import analyse_case, table_a_rows
from muscledecode.dicomio.series import scan
from muscledecode.segment.musclemap import (
    MuscleMapSegmenter,
    model_dir,
    weights_available,
)

from config import CASE_CONFIG, CASES_ROOT
from table_b import match_case, evaluate_matches


def load_pretrained_segmenter(device="cuda"):
    if not weights_available():
        raise RuntimeError(
            "Faltan los pesos pretrained. Descarga "
            "contrast_agnostic_wholebody_model.pth y .json desde "
            "https://zenodo.org/records/21929873 en "
            f"{model_dir()}"
        )
    return MuscleMapSegmenter(device=device)


def region_coverage(rows):
    """Músculos con al menos un lado evaluable por región."""
    out = {}
    for region, codes in L.REGIONS.items():
        present = {
            r.get("code") or r.get("muscle")
            for r in rows
            if r.get("status") == "ok" and (r.get("code") or r.get("muscle")) in codes
        }
        out[region] = {
            "assessed": len(present),
            "total": len(codes),
            "coverage": len(present) / max(len(codes), 1),
            "missing": sorted(set(codes) - present),
        }
    return out


def infer_sequence(regions_info):
    """Infiere T1/TIRM a partir de las series que el pipeline pudo usar."""
    descs = []
    for value in (regions_info or {}).values():
        if value and value.get("series"):
            descs.append(str(value["series"]).upper())
    text = " ".join(descs)
    if not text:
        return "unknown"
    fat_suppressed = any(w in text for w in ("TIRM", "STIR", "FATSAT", "SPAIR", "SPIR"))
    t1 = "T1" in text
    if t1:
        return "T1"
    if fat_suppressed:
        return "TIRM"
    return "unknown"


def empty_coverage():
    return {
        region: {
            "assessed": 0,
            "total": len(codes),
            "coverage": 0.0,
            "missing": sorted(codes),
        }
        for region, codes in L.REGIONS.items()
    }


def result_from_dir(case_dir, segmenter, case_id, group="unknown", case_key=None, sequence=None):
    """Procesa una carpeta arbitraria con DICOM de un paciente.

    No lee ni escribe nombres de paciente. El `case_id` lo decide quien llama.
    Devuelve el mismo dict que `pretrained_result_for_case`, con `_res` para
    el informe interno.
    """
    case_dir = Path(case_dir)
    if not case_dir.exists():
        return None

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    studies = scan(case_dir)
    if not studies:
        return None

    warnings = []
    if len(studies) > 1:
        warnings.append(
            f"Se encontraron {len(studies)} estudios en la carpeta; se usa el primero."
        )
    study_uid, series = sorted(studies.items())[0]
    try:
        res, info = analyse_case(series, segmenter)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
        res, info = analyse_case(series, segmenter)

    seq = sequence or infer_sequence(info)
    if res is None:
        rows = []
        cov = empty_coverage()
        n_ok = 0
        quality = "unable"
    else:
        rows = table_a_rows(res, case_id=case_id)
        n_ok = sum(1 for r in rows if r.get("status") == "ok")
        cov = region_coverage(rows)
        quality = "ok" if n_ok >= 10 else "low_coverage"

    if res is not None:
        warnings.extend(getattr(res, "warnings", []) or [])

    return {
        "case_id": case_id,
        "case_key": case_key,
        "group": group,
        "known": None,  # se rellena en table_b
        "sequence": seq,
        "rows": rows,
        "coverage": cov,
        "quality": quality,
        "source": "pretrained",
        "n_assessed": n_ok,
        "regions": info,
        "warnings": sorted(set(warnings)),
        "scale": getattr(res, "scale", 1.0) if res is not None else None,
        "_res": res,
    }


def pretrained_result_for_case(case_key, segmenter, case_id=None, group=None):
    cfg = CASE_CONFIG[case_key]
    case_dir = CASES_ROOT / case_key
    if not case_dir.exists():
        print(f"  SKIP {case_key}: no existe {case_dir}")
        return None

    result = result_from_dir(
        case_dir,
        segmenter,
        case_id=case_id or cfg["case_id"],
        group=group or cfg.get("group", "disease"),
        case_key=case_key,
        sequence=cfg.get("sequence"),
    )
    if result is None:
        print(f"  SKIP {case_key}: no hay DICOM o no se encontró muslo/pelvis/pierna")
    return result


def pretrained_results(case_keys=None, segmenter=None, device="cuda"):
    if segmenter is None:
        segmenter = load_pretrained_segmenter(device=device)

    keys = list(CASE_CONFIG.keys()) if case_keys is None else list(case_keys)
    results = []
    for key in keys:
        print(f"\n=== pretrained | {key} ===")
        try:
            r = pretrained_result_for_case(key, segmenter)
        except Exception as exc:
            print(f"  ERROR {key}: {type(exc).__name__}: {exc}")
            continue
        if r is None:
            continue
        results.append(r)
        c = r["coverage"]
        print(
            f"  {r['case_id']} | assessed={r['n_assessed']} | "
            f"thigh {c['thigh']['assessed']}/{c['thigh']['total']} | "
            f"pelvis {c['pelvis']['assessed']}/{c['pelvis']['total']} | "
            f"leg {c['leg']['assessed']}/{c['leg']['total']} | scale x{r['scale']}"
        )
    return results


def build_pretrained_validation(results):
    matches = []
    for r in results:
        m = match_case(r, normal_ranges=None, use_ff=True)
        m["source"] = "pretrained"
        matches.append(m)

    df, summary = evaluate_matches(matches)

    # Añadir cobertura por región y músculos que faltan
    by_case = {r["case_id"]: r for r in results}
    rows = []
    for _, row in df.iterrows():
        r = by_case.get(row["case_id"], {})
        c = r.get("coverage", {})
        rows.append({
            **row.to_dict(),
            "assessed_pretrained": r.get("n_assessed"),
            "thigh_cov": c.get("thigh", {}).get("coverage"),
            "pelvis_cov": c.get("pelvis", {}).get("coverage"),
            "leg_cov": c.get("leg", {}).get("coverage"),
            "missing_codes": ", ".join(
                sorted(
                    set(c.get("thigh", {}).get("missing", []))
                    | set(c.get("pelvis", {}).get("missing", []))
                    | set(c.get("leg", {}).get("missing", []))
                )
            ),
        })

    return pd.DataFrame(rows), summary, matches


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="*", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    results = pretrained_results(args.case, device=args.device)
    df, summary, matches = build_pretrained_validation(results)
    print("\n=== resumen pretrained ===")
    print(df[["case_id", "group", "known", "match_status", "top1", "top1_coverage",
              "assessed_pretrained", "thigh_cov", "pelvis_cov", "leg_cov",
              "top1_correct", "top3_correct"]].to_string(index=False))
    print("\n", summary)


if __name__ == "__main__":
    main()
