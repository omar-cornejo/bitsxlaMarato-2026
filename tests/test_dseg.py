"""Table A from mm_segment results (*_dseg.nii.gz), tested on synthetic phantoms only."""
import subprocess
import sys

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from muscledecode import labels as L
from muscledecode.case import table_a_rows
from muscledecode.dseg import analyse_pairs, find_pairs
from muscledecode.synthetic.phantom import make_phantom

N_SLICES = 10


def _to_musclemap(ours: np.ndarray) -> np.ndarray:
    """Our label ids -> MuscleMap whole-body ids (e.g. right BL -> 7182)."""
    out = np.zeros(ours.shape, np.int32)
    for m in L.ALL_MUSCLES:
        out[ours == m.label] = L.MUSCLEMAP_IDS[m.code] * 10 + (2 if m.side == "R" else 1)
    return out


def _write_case(nifti_dir, dseg_dir, rel, seed, disease="TTN"):
    ph = make_phantom(seed, "disease:" + disease)
    labels = np.where(ph.labels < 100, ph.labels, 0)
    # NIfTI axes (x, y, z); the reader transposes each axial slice back to (rows, cols)
    img = np.repeat(ph.image.T[:, :, None], N_SLICES, axis=2).astype(np.float32)
    seg = np.repeat(_to_musclemap(labels).T[:, :, None], N_SLICES, axis=2)
    aff = np.diag([ph.spacing[1], ph.spacing[0], 5.0, 1.0])
    (nifti_dir / rel).mkdir(parents=True, exist_ok=True)
    (dseg_dir / rel).mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(img, aff), str(nifti_dir / rel / "3_T1_AX.nii.gz"))
    nib.save(nib.Nifti1Image(seg.astype(np.int16), aff), str(dseg_dir / rel / "3_T1_AX_dseg.nii.gz"))
    nib.save(nib.Nifti1Image(img, aff), str(nifti_dir / rel / "4_no_segmentation.nii.gz"))  # skipped
    return ph


def test_table_a_from_dseg_matches_phantom(tmp_path):
    ph = _write_case(tmp_path / "nii", tmp_path / "out", "ttn/case_a", seed=1)
    cases = find_pairs(tmp_path / "nii", tmp_path / "out")
    assert list(cases) == [__import__("pathlib").Path("ttn/case_a")] and len(cases[next(iter(cases))]) == 1
    res, info = analyse_pairs(next(iter(cases.values())))
    assert info["thigh"]["slices"] == N_SLICES and info["pelvis"] is None and info["leg"] is None
    rows = {(r["muscle"], r["side"]): r for r in table_a_rows(res, "C001")}
    thigh = [r for r in rows.values() if r["region"] == "thigh"]
    assert len(thigh) == 26 and all(r["status"] == "ok" for r in thigh)  # incl. AL and AB
    assert all(r["status"] == "not_found" for r in rows.values() if r["region"] != "thigh")
    # fat measured on the image agrees with the phantom's truth
    err = [abs(rows[(m.code, m.side)]["grade"] - ph.grades[m]) for m in L.ALL_MUSCLES if m.code in L.THIGH_CODES]
    assert np.mean(err) < 0.6 and max(err) <= 1
    assert all(r["gradient"] == "uniform" for r in thigh)  # identical slices along z
    assert all(r["confidence"] is None for r in thigh)  # mm_segment saves no probabilities


def test_cli_diagnose_dseg_blind(tmp_path):
    _write_case(tmp_path / "nii", tmp_path / "out", "ttn/PAT_SECRET_1", seed=1)
    _write_case(tmp_path / "nii", tmp_path / "out", "dmd/PAT_SECRET_2", seed=2, disease="DMD")
    before = sorted(p for p in tmp_path.rglob("*"))
    r = subprocess.run([sys.executable, "-m", "muscledecode.cli", "diagnose-dseg", "--nifti", str(tmp_path / "nii"),
                        "--dseg", str(tmp_path / "out"), "--blind", "--json"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert out.count("case_id | muscle | side") == 2 and "C001 | AL | R" in out
    assert "PAT_SECRET" not in out and str(tmp_path) not in out  # folder names may identify the patient
    key = out.split("KEY")[1]
    assert "TTN" in key and "DMD" in key
    headers = [ln for ln in out.split("KEY")[0].splitlines() if ln.startswith("[")]
    assert headers and not any(d in h for h in headers for d in ("TTN", "DMD"))  # diagnosis only in the key
    assert sorted(p for p in tmp_path.rglob("*")) == before  # nothing written


def test_cli_out_only_inside_docs(tmp_path):
    import uuid
    from pathlib import Path

    from muscledecode.cli import DOCS_DIR

    _write_case(tmp_path / "nii", tmp_path / "out", "ttn/case_a", seed=1)
    base = ["diagnose-dseg", "--nifti", str(tmp_path / "nii"), "--dseg", str(tmp_path / "out")]
    cmd = [sys.executable, "-m", "muscledecode.cli"]
    r = subprocess.run(cmd + base + ["--out", str(tmp_path / "tabla.txt")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and not (tmp_path / "tabla.txt").exists()  # outside docs/: refused
    target = DOCS_DIR / f"pytest_tabla_a_{uuid.uuid4().hex}.txt"
    try:
        r = subprocess.run(cmd + base + ["--out", str(target)], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr
        saved = Path(target).read_text()
        assert "C001 | AL | R" in saved and saved == r.stdout  # file = what is printed
    finally:
        target.unlink(missing_ok=True)
