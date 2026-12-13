"""Runner de held-out: una carpeta por paciente, informe HTML por caso.

Uso:
    python run_heldout.py --input /ruta/heldout --out reports/heldout

No imprime nombres de paciente ni rutas completas. Los HTML van a `reports/`,
que está en .gitignore.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from heldout import blind_id, build_local_references, process_folder
from heldout_report import render_index, render_report
from pretrained_table_a import empty_coverage, load_pretrained_segmenter


def error_payload(folder: Path, message: str) -> dict:
    cid = blind_id(folder)
    result = {
        "case_id": cid,
        "case_key": None,
        "group": "unknown",
        "sequence": "unknown",
        "rows": [],
        "coverage": empty_coverage(),
        "quality": "unable",
        "n_assessed": 0,
        "regions": {},
        "warnings": [message],
        "scale": None,
        "_res": None,
    }
    match = {
        "match_status": "unable_to_assess",
        "note": message,
        "top3": [],
        "top1": None,
        "top1_score": None,
        "top1_coverage": None,
        "margin": None,
    }
    return {"result": result, "match": match, "nearest": []}


def patient_folders(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    children = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    if children:
        return children
    return [root]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="Carpeta raíz con una carpeta por paciente")
    ap.add_argument("--case", default=None, help="Procesar una única carpeta de paciente")
    ap.add_argument("--out", default="reports/heldout", help="Directorio de informes HTML")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lang", default="ca", choices=("ca",))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--public", action="store_true", help="Oculta la vecindad con casos locales")
    ap.add_argument("--no-local-reference", action="store_true")
    ap.add_argument("--no-write", action="store_true", help="Solo resumen por consola")
    args = ap.parse_args()

    if not args.input and not args.case:
        ap.error("indica --input o --case")
    root = Path(args.input).expanduser() if args.input else None
    if args.case:
        folders = [Path(args.case).expanduser()]
    else:
        folders = patient_folders(root)
    if args.limit:
        folders = folders[: args.limit]
    if not folders:
        raise SystemExit(f"No se encontraron carpetas de paciente en {root or args.case}")

    segmenter = load_pretrained_segmenter(device=args.device)
    references = []
    if not args.public and not args.no_local_reference:
        references = build_local_references(segmenter)

    out_dir = Path(args.out)
    if not args.no_write:
        out_dir.mkdir(parents=True, exist_ok=True)

    payloads = []
    for folder in folders:
        cid = blind_id(folder)
        try:
            payload = process_folder(
                folder,
                segmenter,
                case_id=cid,
                references=references,
            )
        except Exception as exc:  # un caso no debe tumbar el lote
            payload = error_payload(folder, f"Error al procesar: {type(exc).__name__}: {exc}")
        if payload is None:
            payload = error_payload(folder, "No se encontró un estudio DICOM procesable.")
        payload["filename"] = f"{payload['result']['case_id']}.html"
        payloads.append(payload)

        match = payload["match"]
        top = match.get("top1") or "—"
        cov = match.get("top1_coverage")
        cov_txt = f"{100*cov:.1f}%" if cov is not None else "—"
        nearest = payload.get("nearest") or []
        near_txt = f" | veí: {nearest[0]['case_id']} ({nearest[0]['distance']:.3f})" if nearest else ""
        print(
            f"{payload['result']['case_id']} | {top} | cov {cov_txt} | "
            f"{match.get('match_status')} | {payload['result'].get('n_assessed', 0)} músculs{near_txt}"
        )

        if not args.no_write:
            html = render_report(payload, public=args.public)
            (out_dir / payload["filename"]).write_text(html, encoding="utf-8")

    if not args.no_write:
        index = render_index(payloads, public=args.public)
        (out_dir / "index.html").write_text(index, encoding="utf-8")
        print(f"\nInformes: {out_dir}/index.html ({len(payloads)} casos)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
