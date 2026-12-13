"""Tests de la capa determinista de explicación (Opción A)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "scratch" / "tableA"), str(ROOT / "scratch" / "visualizer")):
    if p not in sys.path:
        sys.path.insert(0, p)

from narrative_rules import explanation_from_payload
from heldout_report import render_report


def payload(coverage=0.6):
    rows = [
        {"code": "GMX", "side": "R", "region": "pelvis", "grade": 2, "ff": 0.3,
         "assessable": True, "status": "ok"},
        {"code": "AM", "side": "R", "region": "thigh", "grade": 3, "ff": 0.4,
         "assessable": True, "status": "ok"},
        {"code": "SA", "side": "R", "region": "thigh", "grade": 0, "ff": 0.05,
         "assessable": True, "status": "ok"},
    ]
    return {
        "result": {
            "rows": rows, "case_id": "H_TEST", "sequence": "T1",
            "quality": "ok", "coverage": {
                "pelvis": {"assessed": 1, "total": 10},
                "thigh": {"assessed": 2, "total": 26},
                "leg": {"assessed": 0, "total": 18},
            }, "regions": {}, "warnings": [], "_res": None,
        },
        "match": {
            "top3": [{
                "disease": "DMD", "name": "Duchenne", "score": 0.5,
                "coverage": coverage,
                "supporting": [{"text": "AM more affected than SA"}],
                "against": [],
            }],
            "match_status": "known_pattern" if coverage >= 0.5 else "low_coverage",
            "top1_coverage": coverage, "margin": 0.1,
        },
        "nearest": [],
    }


class NarrativeRuleTests(unittest.TestCase):
    def test_languages(self):
        p = payload(0.6)
        for lang, word in (("ca", "Troballes"), ("es", "Hallazgos"), ("en", "Findings")):
            text = explanation_from_payload(p, lang)
            self.assertIn(word, text)
            self.assertIn("Duchenne" if lang == "en" else "DMD", text)

    def test_low_coverage_does_not_conclude(self):
        p = payload(0.2)
        for lang in ("ca", "es", "en"):
            text = explanation_from_payload(p, lang).lower()
            self.assertNotIn("suggestiu", text)
            self.assertNotIn("suggestive", text)
            self.assertIn("no interpretable" if lang == "ca" else
                          "no interpretable" if lang == "es" else "not interpretable", text)

    def test_report_includes_explanation(self):
        html = render_report(payload(0.6), public=True, lang="es")
        self.assertIn("Explicación (reglas)", html)
        self.assertIn("Hallazgos", html)
        self.assertNotIn("mini-muscle", html)


if __name__ == "__main__":
    unittest.main()
