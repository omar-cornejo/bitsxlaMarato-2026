"""Tests de la capa mini-muscle, sin red ni modelo real."""

from __future__ import annotations

import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "scratch" / "tableA"), str(ROOT / "scratch" / "visualizer")):
    if p not in sys.path:
        sys.path.insert(0, p)

import explain  # noqa: E402


def entry():
    rows = [
        {"code": "GMX", "side": "R", "region": "pelvis", "grade": 2, "ff": 0.3,
         "status": "ok", "assessable": True},
        {"code": "AM", "side": "R", "region": "thigh", "grade": 3, "ff": 0.4,
         "status": "ok", "assessable": True},
        {"code": "SA", "side": "R", "region": "thigh", "grade": 0, "ff": 0.05,
         "status": "ok", "assessable": True},
        {"code": "MG", "side": "R", "region": "leg", "grade": 2, "ff": 0.3,
         "status": "ok", "assessable": True},
    ]
    part = {
        "rows": rows,
        "coverage": {"pelvis": {"assessed": 1, "total": 10},
                     "thigh": {"assessed": 2, "total": 26},
                     "leg": {"assessed": 1, "total": 18}},
        "table_b": {
            "match_status": "low_coverage", "top1": "DMD",
            "top1_coverage": 0.2, "margin": 0.1,
            "top3": [{
                "disease": "DMD", "name": "Duchenne", "score": 0.5,
                "coverage": 0.2,
                "supporting": [{"text": "AM more affected than SA"}],
                "against": [{"text": "BL more affected than ST"}],
            }],
        },
        "sequence": "T1", "quality": "low_coverage",
    }
    return {"id": "01", "key": "K1",
            "case": {"label": "H_TEST", "sources": {"hybrid": part}, "notes": []}}


class FactsTests(unittest.TestCase):
    def test_facts_are_closed(self):
        f = explain.facts_from_entry(entry(), "hybrid")
        self.assertEqual(f["case"], "H_TEST")
        self.assertEqual(f["top3"][0]["disease"], "DMD")
        self.assertIn("AM", f["allowed_muscles"])
        self.assertNotIn("VL", f["allowed_muscles"])
        self.assertLess(f["top1_coverage"], 0.5)

    def test_low_coverage_conclusion_is_rejected(self):
        f = explain.facts_from_entry(entry(), "hybrid")
        text = ("Troballes: pelvis i cuixes. Patró: proximal. "
                "Conclusió: patró suggestiu de DMD. Limitacions: coverage baixa.")
        self.assertTrue(any("coverage" in e for e in explain.validate(text, f)))

    def test_hallucinated_muscle_is_rejected(self):
        f = explain.facts_from_entry(entry(), "hybrid")
        text = ("Troballes: el vast lateral està afectat. Patró: proximal. "
                "Conclusió: no interpretable per cobertura insuficient. Limitacions: coverage baixa.")
        self.assertTrue(any("vast lateral" in e or "VL" in e for e in explain.validate(text, f)))

    def test_hallucinated_number_is_rejected(self):
        f = explain.facts_from_entry(entry(), "hybrid")
        text = ("Troballes: pelvis i cuixes. Patró: proximal. "
                "Conclusió: no interpretable per cobertura insuficient. "
                "Limitacions: coverage 77%.")
        self.assertTrue(any("xifra" in e for e in explain.validate(text, f)))

    def test_valid_text(self):
        f = explain.facts_from_entry(entry(), "hybrid")
        text = ("Troballes: pelvis i cuixes. Patró: proximal. "
                "Conclusió: no interpretable per cobertura insuficient. "
                "Limitacions: coverage inferior al 50%.")
        self.assertEqual(explain.validate(text, f), [])


class LLMTests(unittest.TestCase):
    def test_valid_llm_output(self):
        f = explain.facts_from_entry(entry(), "hybrid")
        text = ("Troballes: pelvis i cuixes. Patró: proximal. "
                "Conclusió: no interpretable per cobertura insuficient. "
                "Limitacions: coverage inferior al 50%.")
        with patch.object(explain, "_call_ollama", return_value=text):
            out = explain.explain_entry(entry(), "hybrid")
        self.assertTrue(out["ok"])
        self.assertEqual(out["model"], explain.MODEL)

    def test_invalid_llm_output_falls_back(self):
        text = ("Troballes: el vast lateral està afectat. Patró: proximal. "
                "Conclusió: patró suggestiu de DMD. Limitacions: coverage baixa.")
        with patch.object(explain, "_call_ollama", return_value=text):
            out = explain.explain_entry(entry(), "hybrid")
        self.assertFalse(out["ok"])
        self.assertIn("validació", out["error"])

    def test_ollama_down(self):
        with patch.object(explain, "_call_ollama", side_effect=urllib.error.URLError("down")):
            out = explain.explain_entry(entry(), "hybrid")
        self.assertFalse(out["ok"])
        self.assertIn("no disponible", out["error"])


if __name__ == "__main__":
    unittest.main()
