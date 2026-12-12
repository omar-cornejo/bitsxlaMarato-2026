"""Runtime guard: forbid disk writes and network access for this process.

Installed at the start of any run that touches case data. It uses Python
audit hooks (PEP 578), so it blocks every write or connection made through
Python, including from third-party libraries. It cannot see writes done by
native code that bypasses Python (e.g. C++ libraries writing files
themselves): for those, run inside `docker run --read-only --network none`
(scripts/run_sealed.sh).

Audit hooks cannot be removed once installed: the guard lasts for the whole
process.
"""
from __future__ import annotations

import os
import sys

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_BLOCKED_EVENTS = {
    "os.mkdir", "os.rename", "os.replace", "os.remove", "os.rmdir",
    "os.symlink", "os.link", "os.truncate", "os.chmod", "os.chown",
    "shutil.copyfile", "shutil.copytree", "shutil.move", "shutil.rmtree",
    "tempfile.mkstemp", "tempfile.mkdtemp",
    "socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo",
    "urllib.Request", "http.client.connect",
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork",
}

_installed = False


class SealedViolation(PermissionError):
    """Raised when sealed code tries to write to disk or reach the network."""


def _is_write_open(args) -> bool:
    path, mode, flags = (list(args) + [None, None, None])[:3]
    if isinstance(path, int):  # already-open descriptors (stdout, pipes)
        return False
    if isinstance(mode, str) and any(c in mode for c in "wax+"):
        return True
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


def _hook(event: str, args) -> None:
    if event == "open" and _is_write_open(args):
        raise SealedViolation(f"sealed mode: write blocked ({args[0]!r})")
    if event in _BLOCKED_EVENTS:
        raise SealedViolation(f"sealed mode: {event} blocked")


def install() -> None:
    """Seal this process. Idempotent."""
    global _installed
    if _installed:
        return
    sys.dont_write_bytecode = True
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[var] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.addaudithook(_hook)
    _installed = True
