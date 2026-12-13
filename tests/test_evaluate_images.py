"""End-to-end `evaluate` on a synthetic case tree with a dummy (random) model.

Checks plumbing only: DICOM discovery, series choice, in-memory MuscleMap
inference, aggregation, classification, sealing. The random model segments
nothing meaningful.
"""
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from pydicom.uid import generate_uid  # noqa: E402

from muscledecode import labels as L  # noqa: E402
from muscledecode.synthetic.dicom import phantom_to_dicom_bytes  # noqa: E402
from muscledecode.synthetic.phantom import make_phantom  # noqa: E402


def _dummy_model(d):
    from monai.networks.layers import Norm
    from monai.networks.nets import UNet

    ids = sorted(b * 10 + s for b in L.MUSCLEMAP_IDS.values() for s in (1, 2))
    cfg = {"model": {"spatial_dims": 2, "in_channels": 1, "out_channels": len(ids) + 1, "channels": [8, 16],
                     "strides": [2], "num_res_units": 1, "act": "PRELU", "norm": "instance"},
           "parameters": {"roi_size": [64, 64], "spatial_window_batch_size": 4, "pix_dim": [1.2, 1.2, 1.0]},
           "labels": [{"value": v, "name": str(v)} for v in ids]}
    torch.manual_seed(0)
    net = UNet(spatial_dims=2, in_channels=1, out_channels=len(ids) + 1, channels=[8, 16], strides=[2],
               num_res_units=1, act="PRELU", norm=Norm.INSTANCE)
    (d / "contrast_agnostic_thigh_model.json").write_text(json.dumps(cfg))
    torch.save(net.state_dict(), d / "contrast_agnostic_thigh_model.pth")


def test_musclemap_label_mapping():
    assert L.from_musclemap(7182) == L.label_of("BL", "R")
    assert L.from_musclemap(7211) == L.label_of("AL", "L")
    assert L.from_musclemap(6171) == 0


def test_ras_orientation_roundtrip():
    import numpy as np

    from muscledecode.segment.musclemap import to_ras

    a = np.arange(12, dtype=float).reshape(3, 4)
    ras, back = to_ras(a, (1, 0, 0, 0, 1, 0))
    assert ras.shape == (4, 3)
    # pixel (row 0, col 0) is patient right-anterior in LPS terms -> RAS index (max x, max y)
    assert ras[-1, -1] == a[0, 0]
    assert (back(ras) == a).all()


def test_evaluate_command_end_to_end_sealed(tmp_path):
    models = tmp_path / "models"; models.mkdir()
    _dummy_model(models)
    root = tmp_path / "cases"
    for d, seeds in {"dmd": [1, 2], "ttn": [3]}.items():
        for seed in seeds:
            case = root / d / f"p{seed}"; case.mkdir(parents=True)
            st, se = generate_uid(), generate_uid()
            for k in range(3):
                ph = make_phantom(seed * 10 + k, f"disease:{d.upper()}", shape=(160, 256))
                (case / f"IM{k}.dcm").write_bytes(phantom_to_dicom_bytes(ph, st, se, z=5.0 * k))
    (root / "Descargas.lnk").write_bytes(b"not dicom")
    for dirpath, dirs, files in os.walk(root):
        for f in files:
            os.chmod(os.path.join(dirpath, f), 0o444)
    home, tmp, cwd = (tmp_path / x for x in ("home", "tmp", "cwd"))
    for x in (home, tmp, cwd):
        x.mkdir()
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "LANG"}}
    env.update(HOME=str(home), TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "muscledecode.cli", "evaluate", "--dir", str(root),
                        "--models", str(models)], cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "cases analysed: 3" in r.stdout
    assert "[DMD case 1]" in r.stdout

    def leftovers(root):
        # torch >= 2.5 writes this temporary module while importing; it is not our pipeline.
        return [p for p in root.rglob("*")
                if p.is_file() and p.name != "_remote_module_non_scriptable.py"]

    for x in (home, tmp, cwd):
        assert leftovers(x) == [], leftovers(x)


def test_evaluate_without_weights_explains(tmp_path):
    r = subprocess.run([sys.executable, "-m", "muscledecode.cli", "evaluate", "--dir", str(tmp_path),
                        "--models", str(tmp_path)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and "zenodo.org/records/21929873" in r.stderr
