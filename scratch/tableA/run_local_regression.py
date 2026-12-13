"""Regresión: procesa los casos locales como held-out ciego y compara con Table B.

No guarda features ni Table A; solo informes HTML en `reports/`, gitignored.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from config import CASES_ROOT, CASE_CONFIG
from heldout import blind_id, build_local_references, process_result
from heldout_report import render_index, render_report
from pretrained_table_a import load_pretrained_segmenter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/local_blind")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    segmenter = load_pretrained_segmenter(device=args.device)
    references, results = build_local_references(segmenter, return_results=True)
    if args.limit:
        results = results[: args.limit]

    out_dir = Path(args.out)
    if not args.no_write:
        out_dir.mkdir(parents=True, exist_ok=True)

    payloads = []
    print("\ncaso | conocido | ciego top1 | cov | estado | vecino | coincide")
    for original in results:
        case_key = original.get("case_key")
        if not case_key:
            continue
        blind = dict(original)
        blind["case_key"] = None  # no dejar que Table B use la etiqueta
        blind["case_id"] = blind_id(CASES_ROOT / case_key)
        payload = process_result(blind, references, exclude_case_key=case_key)

        before = process_result(original, references, exclude_case_key=case_key)
        same = before["match"].get("top1") == payload["match"].get("top1")
        nearest = payload.get("nearest") or []
        near = f"{nearest[0]['case_id']} ({nearest[0]['distance']:.3f})" if nearest else "—"
        print(
            f"{case_key} | {before['match'].get('known') or '—'} | "
            f"{payload['match'].get('top1') or '—'} | "
            f"{payload['match'].get('top1_coverage') or 0:.3f} | "
            f"{payload['match'].get('match_status')} | {near} | {'sí' if same else 'NO'}"
        )

        payload["filename"] = f"{payload['result']['case_id']}.html"
        payloads.append(payload)
        if not args.no_write:
            (out_dir / payload["filename"]).write_text(
                render_report(payload), encoding="utf-8"
            )

    if not args.no_write:
        (out_dir / "index.html").write_text(render_index(payloads), encoding="utf-8")
        print(f"\nInformes: {out_dir}/index.html ({len(payloads)} casos)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
