"""Inspecciona la cobertura pretrained por región y las razones del QC."""

import argparse

from pretrained_table_a import (
    load_pretrained_segmenter,
    pretrained_result_for_case,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    seg = load_pretrained_segmenter(device=args.device)
    for key in args.case:
        r = pretrained_result_for_case(key, seg)
        print(f"\n=== {key} ===")
        if r is None:
            print("sin resultado")
            continue
        print(f"case_id={r['case_id']} assessed={r['n_assessed']} scale=x{r['scale']}")
        for region, c in r["coverage"].items():
            print(f"  {region}: {c['assessed']}/{c['total']} missing={','.join(c['missing'])}")
        print("  regions_info:")
        for region, info in (r.get("regions") or {}).items():
            if not info:
                print(f"    {region}: not found")
            else:
                print(f"    {region}: {info}")
        if r.get("warnings"):
            print("  warnings:")
            for w in r["warnings"]:
                print(f"    - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
