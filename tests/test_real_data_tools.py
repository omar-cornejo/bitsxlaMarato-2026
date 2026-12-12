"""Tools the team runs on real data, tested here on synthetic data only."""
import csv
import subprocess
import sys

from muscledecode import labels as L
from muscledecode.knowledge.from_grades import classify_csv, columns
from muscledecode.synthetic.dicom import phantom_to_dicom_bytes
from muscledecode.synthetic.phantom import make_phantom


def _cli(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "muscledecode.cli", *args],
                          capture_output=True, text=True, timeout=120, cwd=cwd)


def test_inspect_prints_no_identifiers(tmp_path):
    for i in range(3):
        (tmp_path / f"case{i}").mkdir()
        (tmp_path / f"case{i}" / "IM0001.dcm").write_bytes(phantom_to_dicom_bytes(make_phantom(i)))
    (tmp_path / "notes.txt").write_text("x")
    r = _cli("inspect", "--dir", str(tmp_path), "--check-pixels")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "DICOM readable: 3" in out and "flagged for possible burned-in text: 0" in out
    for forbidden in ("SYN0000", "SYNTHETIC^PHANTOM", "case0", "IM0001", str(tmp_path)):
        assert forbidden not in out, forbidden


def test_classify_csv_and_aggregate(tmp_path):
    rows = []
    for d, seed in [("TTN", 1), ("DMD", 2), ("SEPN1", 3), ("TK2", 4)]:
        ph = make_phantom(seed, "disease:" + d)
        row = {"case": f"c{seed}", "diagnosis": d}
        row.update({f"{m.code}_{m.side}": ph.grades[m] for m in L.ALL_MUSCLES})
        rows.append(row)
    rows[0]["AB_L"] = "NA"
    f = tmp_path / "grades.csv"
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["case", "diagnosis"] + columns()); w.writeheader(); w.writerows(rows)
    out = classify_csv(str(f))
    assert "top-3: 100%" in out
    r = _cli("classify", "--csv", str(f), "--summary-only")
    assert r.returncode == 0, r.stderr
    assert "c1" not in r.stdout and "top-1" in r.stdout


def test_template_header():
    r = _cli("template")
    assert r.stdout.strip().split(",")[:4] == ["case", "diagnosis", "RF_R", "RF_L"]
    assert len(r.stdout.strip().split(",")) == 2 + 2 * len(L.CODES)
