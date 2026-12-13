"""Compatibilidad visualizer ↔ Table A/B actual (sin DICOM ni pacientes)."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for p in (str(ROOT), str(ROOT / "scratch" / "tableA"), str(ROOT / "scratch" / "visualizer")):
    if p not in sys.path:
        sys.path.insert(0, p)

import analysis  # noqa: E402
import report  # noqa: E402
import server  # noqa: E402


def v1_result():
    rows = []
    for code in ["RF", "VL", "VI", "VM", "SA", "GR", "AM", "SM", "ST", "BL", "BB"]:
        for side in ("R", "L"):
            rows.append({
                "muscle": code, "code": code, "side": side, "region": "thigh",
                "ff": 0.1, "grade": 1, "distribution": "diffuse", "volume": "normal",
                "gradient": "uniform", "csa_mm2": 100.0, "csa_norm": 0.1,
                "asymmetry": 0.0, "status": "ok", "confidence": 0.9,
            })
    return {"rows": rows, "case_id": "C1", "case_key": None, "group": "disease", "sequence": "T1"}


class VisualizerCompatTests(unittest.TestCase):
    def test_v1_rows_accepts_muscle_and_code(self):
        rows = analysis._v1_rows(v1_result())
        self.assertEqual(len(rows), 22)
        self.assertEqual(rows[0]["code"], "RF")
        self.assertTrue(rows[0]["assessable"])

    def test_table_b_uses_current_matcher(self):
        result = v1_result()
        rows = analysis._v1_rows(result)
        match = analysis._table_b(rows, "C1", "T1", False, None, v1_result=result)
        self.assertIn("match_status", match)
        self.assertIn("top3", match)

    def test_report_payload_and_html(self):
        part = {
            "rows": [{"code": "RF", "side": "R", "region": "thigh", "grade": 2,
                      "ff": 0.3, "status": "ok", "assessable": True}],
            "coverage": {"thigh": {"assessed": 1, "total": 26}},
            "table_b": {"match_status": "low_coverage", "top1": "LMNA",
                        "top1_coverage": 0.3,
                        "top3": [{"disease": "LMNA", "name": "LMNA", "score": 0.5,
                                  "coverage": 0.3, "supporting": [], "against": []}]},
            "sequence": "T1", "quality": "low_coverage",
        }
        entry = {"id": "01", "key": "K1", "case": {"label": "H_TEST", "sources": {"hybrid": part}, "notes": []}}
        html = report.render_case_report(entry, "hybrid")
        self.assertIn("H_TEST", html)
        self.assertIn("no un diagnòstic", html)
        self.assertNotIn("CASE_", html)

    def test_external_allowed_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = base / "data"; data.mkdir()
            ext = base / "external" / "case"; ext.mkdir(parents=True)
            state = server.State(data, [], blind=True, allow_roots=[base / "external"])
            self.assertEqual(state.inside(str(ext)), ext.resolve())
            with self.assertRaises(PermissionError):
                state.inside(str(base / "not_allowed"))

    def test_blind_display_does_not_show_folder_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PACIENTE_SECRETO" / "SERIE").mkdir(parents=True)
            state = server.State(root, [], blind=True)
            rel = state.display_rel(root / "PACIENTE_SECRETO" / "SERIE")
            self.assertNotIn("PACIENTE", rel)
            self.assertIn("case_", rel)
            crumbs = state.crumbs(root / "PACIENTE_SECRETO" / "SERIE")
            self.assertNotIn("PACIENTE", str([c["name"] for c in crumbs]))

    def test_pca_three_cases(self):
        state = server.State(Path("/tmp"), [], blind=True)
        state.order = ["a", "b", "c"]
        for i, key in enumerate(state.order):
            rows = [{"code": c, "side": "R", "grade": i, "assessable": True}
                    for c in ("RF", "VL", "VI", "VM")]
            state.cases[key] = {"case": {"sources": {"unet": {"rows": rows}}}}
        out = server.pca(state, "unet")
        self.assertEqual(len(out["points"]), 3)
        self.assertEqual(len(out["explained"]), 2)
        self.assertEqual(out["n"], 3)


if __name__ == "__main__":
    unittest.main()
