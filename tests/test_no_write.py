"""The sealed pipeline must not write anything to disk nor touch the network.

Runs the real CLI in a subprocess with an empty HOME, TMPDIR and working
directory, on a read-only synthetic DICOM, then checks that:
- the run succeeds and prints a report,
- HOME, TMPDIR and cwd are still empty (no caches, temp files, logs),
- the repository tree is unchanged,
- the in-process guard actually blocks writes and sockets.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from muscledecode.synthetic.dicom import phantom_to_dicom_bytes
from muscledecode.synthetic.phantom import make_phantom

REPO = Path(__file__).resolve().parents[1]


def _snapshot(root: Path) -> dict:
    out = {}
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {".git", ".venv"}]
        for f in files:
            p = Path(dirpath) / f
            st = p.stat()
            out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out


def _sealed_env(home, tmp):
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "LANG", "LC_ALL"}}
    env.update(HOME=str(home), TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1",
               XDG_CACHE_HOME=str(home / ".cache"), MPLCONFIGDIR=str(home / "mpl"))
    return env


def test_cli_writes_nothing(tmp_path):
    case = tmp_path / "case"; case.mkdir()
    dcm = case / "slice.dcm"
    dcm.write_bytes(phantom_to_dicom_bytes(make_phantom(13, "posterior_predominant")))
    dcm.chmod(0o444); case.chmod(0o555)
    home, tmp, cwd = tmp_path / "home", tmp_path / "tmp", tmp_path / "cwd"
    for d in (home, tmp, cwd):
        d.mkdir()

    before = _snapshot(REPO)
    r = subprocess.run(
        [sys.executable, "-m", "muscledecode.cli", "run", "--dicom", str(dcm),
         "--synthetic-seed", "13", "--synthetic-pattern", "posterior_predominant", "--text"],
        cwd=cwd, env=_sealed_env(home, tmp), capture_output=True, text=True, timeout=120,
    )
    case.chmod(0o755)
    assert r.returncode == 0, r.stderr
    assert "Mercuri" in r.stdout
    for d in (home, tmp, cwd):
        assert list(d.rglob("*")) == [], f"files written under {d.name}: {list(d.rglob('*'))}"
    assert _snapshot(REPO) == before, "repository tree changed during the sealed run"


GUARD_PROBE = r"""
import socket, sys, tempfile
from muscledecode.security import guard
guard.install()
results = []
for name, fn in [
    ("open_w", lambda: open(sys.argv[1], "w")),
    ("tempfile", lambda: tempfile.mkstemp()),
    ("socket", lambda: socket.create_connection(("127.0.0.1", 9), timeout=1)),
    ("dns", lambda: socket.getaddrinfo("example.com", 80)),
]:
    try:
        fn(); results.append(name + ":ALLOWED")
    except guard.SealedViolation:
        results.append(name + ":blocked")
    except Exception as e:
        results.append(name + ":" + type(e).__name__)
open(sys.argv[2], "rb").read()  # reads still work
print(" ".join(results))
"""


def test_guard_blocks_writes_and_network(tmp_path):
    target = tmp_path / "should_not_exist.txt"
    r = subprocess.run([sys.executable, "-c", GUARD_PROBE, str(target), __file__],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    res = dict(x.split(":") for x in r.stdout.split())
    assert set(res) == {"open_w", "tempfile", "socket", "dns"}
    assert "ALLOWED" not in res.values(), res
    # tempfile finds no writable directory at all -> FileNotFoundError
    assert res["open_w"] == res["socket"] == res["dns"] == "blocked"
    assert not target.exists()
