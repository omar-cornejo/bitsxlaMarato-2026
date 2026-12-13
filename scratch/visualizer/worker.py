"""Sealed analysis process of the visualizer.

Started by server.py. Loads the models, then seals itself (muscledecode.security.guard: no disk
writes, no network, no subprocesses) and answers jobs read from stdin, one JSON per line.
Messages go to the server on the original stdout, one JSON per line; anything the pipelines
print is forwarded as log messages. Patient data only ever lives in this process's memory and
in the pipe to the server.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback

os.environ.setdefault("MPLBACKEND", "Agg")  # the pipelines import matplotlib; never a window here

_proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
_lock = threading.Lock()


def send(msg: dict) -> None:
    with _lock:
        _proto.write(json.dumps(msg, separators=(",", ":")) + "\n")
        _proto.flush()


class _LogForward:
    """print() of the pipelines -> log messages (stdout is reserved for the protocol)."""

    def __init__(self):
        self.buf, self.key = "", None

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                send({"type": "log", "key": self.key, "text": line.rstrip()[:300]})
        return len(s)

    def flush(self):
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride", type=int, default=1, help="UNet v1: every n-th thigh slice")
    ap.add_argument("--no-tta", action="store_true", help="UNet v1 without test-time augmentation (faster)")
    ap.add_argument("--show-labels", action="store_true", help="show folder names and diagnosis (local demo)")
    args = ap.parse_args()

    log = _LogForward()
    sys.stdout = log
    import torch  # noqa: F401  (before sealing: torch probes the system at import)

    if args.device == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)
    elif torch.cuda.is_available():
        torch.zeros(1, device=args.device)  # initialise CUDA before sealing
    else:
        send({"type": "fatal", "text": "CUDA requested but not available."})
        return 2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from analysis import Engine

    engine = Engine(device=args.device, stride=args.stride, tta=not args.no_tta, blind=not args.show_labels)
    try:  # joblib counts CPU cores with a subprocess the first time (sklearn's GMM): do it before sealing
        from joblib.externals.loky.backend.context import cpu_count

        cpu_count(only_physical_cores=True)
    except Exception:
        pass

    from muscledecode.security import guard

    guard.install()
    send({"type": "ready", "info": engine.info})

    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)

        def emit(msg, jid=job["id"]):
            if msg.get("type") == "start":
                log.key = msg["key"]
            msg["job"] = jid
            send(msg)

        try:
            engine.run(job, emit)
        except Exception as e:  # report and keep serving
            send({"type": "error", "job": job["id"], "text": f"{type(e).__name__}: {e}",
                  "trace": traceback.format_exc()[-2000:]})
        log.key = None
        send({"type": "done", "job": job["id"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
