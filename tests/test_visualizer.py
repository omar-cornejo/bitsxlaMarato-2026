"""Visualizer (scratch/visualizer): tested on synthetic data only."""
import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nibabel")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scratch" / "visualizer"))

from muscledecode import labels as L  # noqa: E402


def test_hybrid_prefers_unet_and_falls_back_to_musclemap():
    from analysis import hybrid_rows

    v1 = [{"code": "VL", "side": "R", "grade": 2, "assessable": True, "source": "unet"},
          {"code": "VM", "side": "R", "grade": None, "assessable": False, "source": None, "status": "unable_to_assess"}]
    mm = [{"code": "VL", "side": "R", "grade": 4, "assessable": True, "source": "musclemap"},
          {"code": "VM", "side": "R", "grade": 1, "assessable": True, "source": "musclemap"},
          {"code": "GMX", "side": "L", "grade": 3, "assessable": True, "source": "musclemap", "region": "pelvis"}]
    rows = {(r["code"], r["side"]): r for r in hybrid_rows(v1, mm)}
    assert len(rows) == 2 * len(L.CODES)
    assert rows[("VL", "R")]["source"] == "unet" and rows[("VL", "R")]["grade"] == 2  # UNet first
    assert rows[("VM", "R")]["source"] == "musclemap" and rows[("VM", "R")]["grade"] == 1  # fallback
    assert rows[("GMX", "L")]["source"] == "musclemap"  # regions UNet v1 does not segment
    assert rows[("SA", "L")]["assessable"] is False and rows[("SA", "L")]["source"] is None


def test_v1_mask_to_our_labels_uses_class_names_and_midline():
    from analysis import _v1_labels_to_ours
    import config

    img = np.zeros((60, 100), np.float32)
    img[10:50, 5:45] = 1.0  # right thigh (image left)
    img[10:50, 55:95] = 1.0  # left thigh
    mask = np.zeros(img.shape, np.uint8)
    c = config.CLASS_NAMES.index("vastus_lateralis")
    mask[20:30, 10:20] = c
    mask[20:30, 70:80] = c
    out = _v1_labels_to_ours(mask, img)
    assert set(np.unique(out[20:30, 10:20])) == {L.label_of("VL", "R")}
    assert set(np.unique(out[20:30, 70:80])) == {L.label_of("VL", "L")}


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def test_server_end_to_end_marenostrum(tmp_path):
    import torch

    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(ROOT / "scratch" / "tableA"))
    from model import UNet2D
    from test_dseg import _write_case

    data = tmp_path / "data"
    _write_case(data / "run-niix", data / "run-OUTPUT", "ttn/PAT_SECRET", seed=1)
    ckpt = tmp_path / "best.pt"  # random weights: tests the plumbing, not the model
    torch.manual_seed(0)
    torch.save({"model": UNet2D(out_ch=12).state_dict(), "epoch": 0, "best_dice": 0.0}, ckpt)
    port = _free_port()
    env = dict(os.environ, MUSCLEDECODE_UNET=str(ckpt))
    proc = subprocess.Popen([sys.executable, str(ROOT / "scratch" / "visualizer" / "server.py"), "--data", str(data),
                             "--port", str(port), "--no-browser", "--stride", "3", "--no-tta"],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    base = f"http://127.0.0.1:{port}"
    exported = None
    try:
        for _ in range(120):
            try:
                st = _get(base + "/api/status")
                if st["worker"] in ("idle", "stopped"):
                    break
            except (urllib.error.URLError, ConnectionError):
                pass
            time.sleep(1)
        assert st["worker"] == "idle", st
        assert st["info"]["unet"] and st["info"]["musclemap"] is not None

        # folder browser: blind mode hides the real folder names, never goes outside the data folder
        b = _get(base + "/api/browse?path=")
        assert {d["name"]: d["kind"] for d in b["dirs"]} == {"case_001": "segmentations", "case_002": "nifti"}
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(base + "/api/browse?path=../..")
        assert e.value.code == 403
        assert _get(base + "/api/suggest?path=run-OUTPUT&want=nifti")["path"] == "run-niix"

        _post(base + "/api/jobs", {"kind": "marenostrum", "nifti": "run-niix", "dseg": "run-OUTPUT"})
        for _ in range(180):
            jobs = _get(base + "/api/status")["jobs"]
            if jobs and jobs[0]["state"] == "done":
                break
            time.sleep(1)
        assert jobs[0]["state"] == "done" and not jobs[0]["errors"], jobs
        cases = _get(base + "/api/cases")
        assert len(cases) == 1 and cases[0]["final"]
        c = cases[0]
        assert c["case"]["label"].startswith("H_") and "PAT_SECRET" not in json.dumps(c)  # folder names never shown
        assert c["known"] is None and c["revealed"] is False  # blind mode: ground truth is not exposed
        assert set(c["case"]["sources"]) == {"unet", "musclemap", "hybrid"}
        mm = c["case"]["sources"]["musclemap"]
        assert mm["coverage"]["thigh"]["assessed"] == 26 and mm["table_b"]["top1"] == "TTN"
        hy = c["case"]["sources"]["hybrid"]
        assert hy["coverage"]["thigh"]["assessed"] >= 26 - hy["coverage"]["thigh"]["unet"]

        sl = _get(base + f"/api/cases/{c['key']}/slices?source=musclemap&region=thigh")
        assert len(sl) == 10 and sl[0]["img"].startswith("data:image/png;base64,")
        mask = np.frombuffer(zlib.decompress(base64.b64decode(sl[0]["mask"])), np.uint8)
        assert mask.size == sl[0]["w"] * sl[0]["h"] and mask.max() <= 2 * len(L.CODES) and mask.max() > 0
        assert _get(base + f"/api/cases/{c['key']}/slices?source=unet&region=thigh")  # v1 masks too

        with pytest.raises(urllib.error.HTTPError) as e:
            _post(base + f"/api/cases/{c['key']}/known", {"known": "ttn", "revealed": True})
        assert e.value.code == 403  # blind mode: diagnosis is disabled
        r = _post(base + f"/api/cases/{c['key']}/export", {"source": "hybrid"})
        exported = ROOT / r["saved"]
        assert exported.parent == ROOT / "docs" / "visualizer_exports" and "TTN" not in exported.read_text()
    finally:
        proc.terminate()
        proc.wait(30)
        if exported is not None:
            exported.unlink(missing_ok=True)
    assert "SealedViolation" not in proc.stderr.read()
