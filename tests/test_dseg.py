"""Table A from mm_segment results (*_dseg.nii.gz), tested on synthetic phantoms only."""
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from muscledecode import labels as L
from muscledecode.case import _RotatedSegmenter, table_a_rows
from muscledecode.dseg import analyse_pairs, dseg_cases, find_pairs
from muscledecode.segment.scratch_unet import CLASS_CODES
from muscledecode.synthetic.phantom import make_phantom

N_SLICES = 10
CLI = [sys.executable, "-m", "muscledecode.cli"]


def _to_musclemap(ours: np.ndarray) -> np.ndarray:
    """Our label ids -> MuscleMap whole-body ids (e.g. right BL -> 7182)."""
    out = np.zeros(ours.shape, np.int32)
    for m in L.ALL_MUSCLES:
        out[ours == m.label] = L.MUSCLEMAP_IDS[m.code] * 10 + (2 if m.side == "R" else 1)
    return out


def _to_ras(a2d: np.ndarray) -> np.ndarray:
    """DICOM-like slice (rows posterior-wards, columns towards the patient's left) -> RAS (x, y)."""
    return a2d.T[::-1, ::-1]


def _write_case(nifti_dir, dseg_dir, rel, seed, disease="TTN"):
    ph = make_phantom(seed, "disease:" + disease)
    labels = np.where(ph.labels < 100, ph.labels, 0)
    img = np.repeat(_to_ras(ph.image)[:, :, None], N_SLICES, axis=2).astype(np.float32)
    seg = np.repeat(_to_ras(_to_musclemap(labels))[:, :, None], N_SLICES, axis=2)
    aff = np.diag([ph.spacing[1], ph.spacing[0], 5.0, 1.0])  # RAS axes
    (nifti_dir / rel).mkdir(parents=True, exist_ok=True)
    (dseg_dir / rel).mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(img, aff), str(nifti_dir / rel / "3_T1_AX.nii.gz"))
    nib.save(nib.Nifti1Image(seg.astype(np.int16), aff), str(dseg_dir / rel / "3_T1_AX_dseg.nii.gz"))
    nib.save(nib.Nifti1Image(img, aff), str(nifti_dir / rel / "4_no_segmentation.nii.gz"))  # skipped
    return ph, labels


class _FakeSecond:
    """Second opinion that answers with the phantom's true thigh labels, in DICOM orientation."""

    def __init__(self, labels):
        self.cls = np.zeros(labels.shape, np.int16)
        for m in L.ALL_MUSCLES:
            if m.code in CLASS_CODES:
                self.cls[labels == m.label] = CLASS_CODES.index(m.code)

    def predict_codes(self, image, scale=1.0):
        assert image.shape == self.cls.shape
        return self.cls


class _BlindSecond(_FakeSecond):
    def predict_codes(self, image, scale=1.0):
        return np.zeros_like(self.cls)  # finds no muscle: disagrees everywhere


def test_table_a_from_dseg_matches_phantom(tmp_path):
    ph, _ = _write_case(tmp_path / "nii", tmp_path / "out", "ttn/case_a", seed=1)
    cases = find_pairs(tmp_path / "nii", tmp_path / "out")
    assert list(cases) == [Path("ttn/case_a")] and len(cases[Path("ttn/case_a")]) == 1
    res, info = analyse_pairs(cases[Path("ttn/case_a")])
    assert info["thigh"]["slices"] == N_SLICES and info["pelvis"] is None and info["leg"] is None
    rows = {(r["muscle"], r["side"]): r for r in table_a_rows(res, "C001")}
    thigh = [r for r in rows.values() if r["region"] == "thigh"]
    assert len(thigh) == 26 and all(r["status"] == "ok" for r in thigh)  # incl. AL and AB
    assert all(r["status"] == "not_found" for r in rows.values() if r["region"] != "thigh")
    err = [abs(rows[(m.code, m.side)]["grade"] - ph.grades[m]) for m in L.ALL_MUSCLES if m.code in L.THIGH_CODES]
    assert np.mean(err) < 0.6 and max(err) <= 1  # fat measured on the image agrees with the truth
    assert all(r["gradient"] == "uniform" for r in thigh)  # identical slices along z
    assert all(r["confidence"] is None for r in thigh)  # mm_segment saves no probabilities
    assert res.candidates and res.candidates[0].disease == "TTN"


def test_dseg_slices_are_dicom_oriented_and_second_opinion_applies(tmp_path):
    _, labels = _write_case(tmp_path / "nii", tmp_path / "out", "ttn/case_a", seed=1)
    pairs = find_pairs(tmp_path / "nii", tmp_path / "out")[Path("ttn/case_a")]
    res, _ = analyse_pairs(pairs, second=_FakeSecond(labels))  # agrees only if orientations match
    assert sum(1 for m, q in res.qc.items() if q.assessable and L.REGION[m.code] == "thigh") == 26
    res, _ = analyse_pairs(pairs, second=_BlindSecond(labels))
    graded = {m.code for m, q in res.qc.items() if q.assessable}
    assert graded == {"AL", "AB"}  # the 11 muscles the UNet knows are not graded where it disagrees


def test_rotated_segmenter_maps_labels_back():
    img = np.zeros((120, 160), np.float32)
    img[30:90, 40:120] = 1.0

    class Thr:
        scale = 1.0

        def predict(self, image, spacing, iop=None):
            return (image > 0.5).astype(np.int16), {}

    inner = Thr()
    rot = _RotatedSegmenter(inner, 5.0)
    lab, _ = rot.predict(img, (1.0, 1.0))
    truth = img > 0.5
    assert (lab.astype(bool) & truth).sum() / (lab.astype(bool) | truth).sum() > 0.95
    rot.scale = 1.6
    assert inner.scale == 1.6  # image enlargement reaches the wrapped segmenter


def test_cli_diagnose_dseg_blind(tmp_path):
    _write_case(tmp_path / "nii", tmp_path / "out", "ttn/PAT_SECRET_1", seed=1)
    _write_case(tmp_path / "nii", tmp_path / "out", "dmd/PAT_SECRET_2", seed=2, disease="DMD")
    before = sorted(tmp_path.rglob("*"))
    r = subprocess.run(CLI + ["diagnose", "--nifti", str(tmp_path / "nii"), "--dseg", str(tmp_path / "out"),
                              "--blind", "--table", "--json", "--tta"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert out.count("case_id | muscle | side") == 2 and "C001 | AL | R" in out
    assert "TTA not available" in out
    assert '"pipeline": "musclemap_mm_segment_dseg"' in out
    assert "PAT_SECRET" not in out and str(tmp_path) not in out  # folder names may identify the patient
    key = out.split("KEY")[1]
    assert "TTN case 1" in key and "DMD case 1" in key
    headers = [ln for ln in out.split("KEY")[0].splitlines() if ln.startswith("[")]
    assert len(headers) == 2 and not any(d in h for h in headers for d in ("TTN", "DMD"))  # only in the key
    assert sorted(tmp_path.rglob("*")) == before  # nothing written


def test_cli_diagnose_dseg_alias(tmp_path):
    """The old `diagnose-dseg` command keeps working after the unified --nifti/--dseg refactor."""
    _write_case(tmp_path / "nii", tmp_path / "out", "ttn/PAT_SECRET_1", seed=1)
    r = subprocess.run(CLI + ["diagnose-dseg", "--nifti", str(tmp_path / "nii"), "--dseg", str(tmp_path / "out"),
                              "--blind", "--json"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert out.count("case_id | muscle | side") == 1 and "C001 | AL | R" in out
    assert '"pipeline": "musclemap_mm_segment_dseg"' in out
    assert "PAT_SECRET" not in out and str(tmp_path) not in out
    assert "TTN case 1" in out.split("KEY")[1]


def test_cli_evaluate_dseg_and_source_check(tmp_path):
    _write_case(tmp_path / "nii", tmp_path / "out", "ttn/case_a", seed=1)
    r = subprocess.run(CLI + ["evaluate", "--nifti", str(tmp_path / "nii"), "--dseg", str(tmp_path / "out"),
                              "--summary-only"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "Aggregate results" in r.stdout and "[TTN case" not in r.stdout
    r = subprocess.run(CLI + ["diagnose", "--nifti", str(tmp_path / "nii")], capture_output=True, text=True)
    assert r.returncode == 2 and "--dseg" in r.stderr  # a source must be complete


def test_dseg_cases_only_filter(tmp_path):
    _write_case(tmp_path / "nii", tmp_path / "out", "ttn/a", seed=1)
    _write_case(tmp_path / "nii", tmp_path / "out", "dmd/b", seed=2, disease="DMD")
    folders, cases = dseg_cases(tmp_path / "nii", tmp_path / "out", only="dmd")
    assert folders == ["DMD"] and [(c.disease, c.k) for c in cases] == [("DMD", 1)]


def test_cli_out_only_inside_docs(tmp_path):
    from muscledecode.cli import DOCS_DIR

    _write_case(tmp_path / "nii", tmp_path / "out", "ttn/case_a", seed=1)
    base = ["diagnose", "--nifti", str(tmp_path / "nii"), "--dseg", str(tmp_path / "out"), "--table"]
    r = subprocess.run(CLI + base + ["--out", str(tmp_path / "tabla.txt")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and not (tmp_path / "tabla.txt").exists()  # outside docs/: refused
    target = DOCS_DIR / f"pytest_tabla_a_{uuid.uuid4().hex}.txt"
    try:
        r = subprocess.run(CLI + base + ["--out", str(target)], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr
        saved = target.read_text()
        assert "C001 | AL | R" in saved and saved == r.stdout  # file = what is printed
    finally:
        target.unlink(missing_ok=True)
