"""Analiza un caso pretrained: Table A, cobertura y checks de Table B."""

import argparse

import pandas as pd

from config import CASE_CONFIG
from pretrained_table_a import (
    load_pretrained_segmenter,
    pretrained_result_for_case,
)
from table_b import match_case, print_match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-ff", action="store_true")
    args = ap.parse_args()

    seg = load_pretrained_segmenter(device=args.device)
    r = pretrained_result_for_case(args.case, seg)
    if r is None:
        print("sin resultado")
        return 1

    print(f"\n=== {r['case_id']} | {args.case} | group={r['group']} | assessed={r['n_assessed']} | scale x{r['scale']}")
    for region, c in r["coverage"].items():
        print(f"  {region:7}: {c['assessed']}/{c['total']} | missing={','.join(c['missing'])}")

    rows = pd.DataFrame(r["rows"])
    cols = ["muscle", "side", "grade", "ff", "distribution", "volume", "gradient", "csa_mm2", "status", "confidence"]
    cols = [c for c in cols if c in rows.columns]
    print("\nTable A:")
    print(rows[cols].to_string(index=False))

    m = match_case(r, normal_ranges=None, use_ff=not args.no_ff)
    print_match(m)

    if m.get("top3"):
        top = m["top3"][0]
        print("\nTop1 involved:", ", ".join(top.get("involved", [])))
        print("Top1 spared:  ", ", ".join(top.get("spared", [])))
        print("Top1 early:   ", ", ".join(top.get("early", [])))
        print("Top1 keys:    ", top.get("key_contrasts", []))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
