"""Tests del runner held-out, sin DICOM ni datos de pacientes."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from heldout import blind_id, case_distance, nearest_cases
from heldout_report import render_index, render_report
from pretrained_table_a import infer_sequence
from run_heldout import error_payload, patient_folders


def vector(ff=None, grade=None):
    return {"ff": ff or {}, "grade": grade or {}}


class BlindIdTests(unittest.TestCase):
    def test_deterministic_and_blind(self):
        a = blind_id("/tmp/opencode/paciente_uno")
        b = blind_id("/tmp/opencode/paciente_uno")
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("H_"))
        self.assertNotIn("paciente", a)


class SequenceTests(unittest.TestCase):
    def test_t1(self):
        info = {"thigh": {"series": "t1_tse_ax 2 blocs"}}
        self.assertEqual(infer_sequence(info), "T1")

    def test_tirm(self):
        info = {"thigh": {"series": "TIRM CAMES"}}
        self.assertEqual(infer_sequence(info), "TIRM")

    def test_unknown(self):
        self.assertEqual(infer_sequence({}), "unknown")


class DistanceTests(unittest.TestCase):
    def test_ff_distance(self):
        a = vector({c: 0.10 for c in "RF VL VI VM SA GR AM SM ST BL BB AL"})
        b = vector({c: 0.20 for c in "RF VL VI VM SA GR AM SM ST BL BB AL"})
        d = case_distance(a, b)
        self.assertIsNotNone(d)
        self.assertAlmostEqual(d["distance"], 0.10, places=6)
        self.assertEqual(d["metric"], "ff")

    def test_grade_fallback(self):
        a = vector(grade={c: 0 for c in "RF VL VI VM SA GR AM SM ST BL BB AL"})
        b = vector(grade={c: 2 for c in "RF VL VI VM SA GR AM SM ST BL BB AL"})
        d = case_distance(a, b)
        self.assertIsNotNone(d)
        self.assertEqual(d["metric"], "grade")
        self.assertAlmostEqual(d["distance"], 0.5, places=6)

    def test_insufficient_overlap(self):
        a = vector({c: 0.1 for c in "RF VL"})
        b = vector({c: 0.2 for c in "RF VL"})
        self.assertIsNone(case_distance(a, b))

    def test_nearest_excludes_self(self):
        codes = "RF VL VI VM SA GR AM SM ST BL BB AL"
        refs = [
            {"case_id": "CASE_04", "case_key": "lmna", "label": "LMNA", "group": "disease", "vector": vector({c: 0.1 for c in codes})},
            {"case_id": "CASE_06", "case_key": "sma", "label": "SMA", "group": "disease", "vector": vector({c: 0.3 for c in codes})},
        ]
        class Key:
            def __init__(self, code):
                self.code = code

            def __hash__(self):
                return hash(self.code)

        measures, qc = {}, {}
        for code in codes:
            key = Key(code)
            measures[key] = SimpleNamespace(fat_fraction=0.1, grade=1)
            qc[key] = SimpleNamespace(assessable=True)
        res = SimpleNamespace(measures=measures, qc=qc)
        out = nearest_cases(res, refs, exclude_case_key="lmna")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["case_id"], "CASE_06")


class FoldersTests(unittest.TestCase):
    def test_patient_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "p1").mkdir()
            (root / "p2").mkdir()
            (root / "nota.txt").write_text("x")
            found = patient_folders(root)
            self.assertEqual([p.name for p in found], ["p1", "p2"])

    def test_error_payload_has_blind_id(self):
        payload = error_payload(Path("/tmp/opencode/paciente_x"), "sin DICOM")
        self.assertTrue(payload["result"]["case_id"].startswith("H_"))
        self.assertEqual(payload["match"]["match_status"], "unable_to_assess")


class ReportTests(unittest.TestCase):
    def payload(self):
        result = {
            "case_id": "H_TEST",
            "sequence": "T1",
            "quality": "low_coverage",
            "n_assessed": 10,
            "coverage": {
                "thigh": {"assessed": 10, "total": 13, "missing": ["AL", "AB", "SM"]},
                "pelvis": {"assessed": 0, "total": 5, "missing": ["GMX", "GMD", "GMN", "TFL", "IL"]},
                "leg": {"assessed": 0, "total": 9, "missing": ["TA", "EDL", "PER", "SOL", "MG", "LG", "TP", "FDL", "FHL"]},
            },
            "regions": {},
            "rows": [
                {"muscle": "RF", "side": "R", "region": "thigh", "status": "ok", "grade": 2, "ff": 0.3},
                {"muscle": "VL", "side": "R", "region": "thigh", "status": "ok", "grade": 0, "ff": 0.05},
                {"muscle": "AL", "side": "R", "region": "thigh", "status": "not_found", "grade": None, "ff": None},
            ],
            "warnings": ["coverage baja"],
            "_res": None,
        }
        match = {
            "match_status": "low_coverage",
            "note": "Cobertura insuficiente",
            "top1_coverage": 0.4,
            "margin": 0.02,
            "top3": [
                {
                    "disease": "LMNA",
                    "name": "LMNA-related",
                    "score": 0.49,
                    "coverage": 0.36,
                    "false_first": 0.22,
                    "supporting": [{"text": "SM more affected than GR"}],
                    "against": [{"text": "VL more affected than RF"}],
                }
            ],
        }
        nearest = [{"case_id": "CASE_04", "label": "LMNA", "distance": 0.12, "n_shared": 20, "metric": "ff"}]
        return {"result": result, "match": match, "nearest": nearest, "filename": "H_TEST.html"}

    def test_report_contains_disclaimer_and_escapes(self):
        html = render_report(self.payload())
        self.assertIn("no un diagnòstic", html)
        self.assertIn("H_TEST", html)
        self.assertIn("CASE_04", html)
        self.assertIn("Cobertura &lt; 50%", html)
        self.assertNotIn("<script>", html)

    def test_public_hides_local_reference(self):
        html = render_report(self.payload(), public=True)
        self.assertNotIn("CASE_04", html)
        self.assertNotIn("Veïnatge amb casos locals", html)

    def test_index(self):
        html = render_index([self.payload()])
        self.assertIn("H_TEST.html", html)
        self.assertIn("LMNA", html)


if __name__ == "__main__":
    unittest.main()
