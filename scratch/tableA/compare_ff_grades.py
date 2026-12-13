"""Compara Table B con FF pretrained vs solo grados, en una sola pasada pretrained."""

import argparse
import pandas as pd

from pretrained_table_a import (
    load_pretrained_segmenter,
    pretrained_results,
)
from table_b import match_case, validation_label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    seg = load_pretrained_segmenter(device=args.device)
    results = pretrained_results(segmenter=seg)

    rows = []
    for r in results:
        m_ff = match_case(r, normal_ranges=None, use_ff=True)
        m_gr = match_case(r, normal_ranges=None, use_ff=False)
        m_ff["validation"] = validation_label(m_ff)
        m_gr["validation"] = validation_label(m_gr)
        rows.append({
            "case_id": r["case_id"],
            "known": m_ff.get("known"),
            "group": r["group"],
            "assessed": r["n_assessed"],
            "ff_top1": m_ff.get("top1"),
            "ff_cov": m_ff.get("top1_coverage"),
            "ff_status": m_ff.get("match_status"),
            "ff_top3": ", ".join(x["disease"] for x in m_ff.get("top3", [])),
            "ff_validation": m_ff.get("validation"),
            "gr_top1": m_gr.get("top1"),
            "gr_cov": m_gr.get("top1_coverage"),
            "gr_status": m_gr.get("match_status"),
            "gr_top3": ", ".join(x["disease"] for x in m_gr.get("top3", [])),
            "gr_validation": m_gr.get("validation"),
            "same_top1": int(m_ff.get("top1") == m_gr.get("top1")),
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    disease = df[df["known"].notna()].copy()
    for col in ("ff", "gr"):
        top1 = (disease[f"{col}_top1"] == disease["known"]).sum()
        print(f"{col}: top1 {top1}/{len(disease)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
