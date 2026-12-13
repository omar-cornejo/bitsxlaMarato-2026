"""Tests de la corrección de conteo de normales y validación."""

import unittest

from table_b import evaluate_matches, validation_label


def match(
    case_id="CASE_X",
    group="normal",
    known=None,
    status="not_matchable",
    top1=None,
    coverage=None,
    top3=None,
    note="",
):
    return {
        "case_id": case_id,
        "group": group,
        "known": known,
        "match_status": status,
        "normal_status": "outside_normal_range",
        "top1": top1,
        "top1_score": None,
        "top1_coverage": coverage,
        "top1_false_first": None,
        "top3": [{"disease": d} for d in (top3 or [])],
        "note": note,
    }


GATE_NOTE = "Fewer than 2 muscles beyond the healthy range: no selective pattern to match (normal or very early)."


class ValidationLabelTests(unittest.TestCase):
    def test_normal_gate_is_normal_ok(self):
        m = match(group="normal", status="not_matchable", note=GATE_NOTE)
        self.assertEqual(validation_label(m), "normal_ok")

    def test_disease_gate_is_insufficient(self):
        m = match(group="disease", known="TK2", status="not_matchable", note=GATE_NOTE)
        self.assertEqual(validation_label(m), "insufficient")

    def test_disease_normal_or_early_is_insufficient(self):
        m = match(group="disease", known="TPM3", status="normal_or_early", note=GATE_NOTE)
        self.assertEqual(validation_label(m), "insufficient")

    def test_normal_with_disease_is_false_positive(self):
        m = match(
            group="normal",
            status="low_coverage",
            top1="DMD",
            coverage=0.29,
            top3=["DMD", "COL6"],
        )
        self.assertEqual(validation_label(m), "normal_false_positive")

    def test_disease_correct(self):
        m = match(
            case_id="CASE_04",
            group="disease",
            known="LMNA",
            status="known_pattern",
            top1="LMNA",
            coverage=0.60,
            top3=["LMNA", "TPM3"],
        )
        self.assertEqual(validation_label(m), "correct")

    def test_disease_partial_top3(self):
        m = match(
            case_id="CASE_03",
            group="disease",
            known="LAMA2",
            status="low_coverage",
            top1="COL6",
            coverage=0.375,
            top3=["COL6", "LAMA2"],
        )
        # low coverage has priority over partial top3
        self.assertEqual(validation_label(m), "insufficient")

    def test_disease_partial_with_coverage(self):
        m = match(
            case_id="CASE_03",
            group="disease",
            known="LAMA2",
            status="ambiguous",
            top1="COL6",
            coverage=0.60,
            top3=["COL6", "LAMA2"],
        )
        self.assertEqual(validation_label(m), "partial_top3")


class SummaryTests(unittest.TestCase):
    def test_n05_counts_as_normal_ok(self):
        matches = [
            match(
                case_id="CASE_N05",
                group="normal",
                status="not_matchable",
                note=GATE_NOTE,
            ),
            match(
                case_id="CASE_N19M",
                group="normal",
                status="low_coverage",
                top1="DMD",
                coverage=0.295,
                top3=["DMD", "COL6"],
            ),
        ]
        df, summary = evaluate_matches(matches)
        self.assertEqual(summary["normal_ok"], 1)
        self.assertEqual(summary["normal_false_positive"], 1)
        self.assertIn("validation", df.columns)
        self.assertEqual(df.loc[df["case_id"] == "CASE_N05", "validation"].iloc[0], "normal_ok")
        self.assertEqual(
            df.loc[df["case_id"] == "CASE_N19M", "validation"].iloc[0],
            "normal_false_positive",
        )


if __name__ == "__main__":
    unittest.main()
