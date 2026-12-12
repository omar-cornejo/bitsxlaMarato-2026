"""MuscleDecode visualizer: a local web interface over the scratch workflow.

    .venv/bin/python scratch/visualizer/server.py [--device cuda] [--port 8765]

Opens http://127.0.0.1:8765 . Only this computer can reach it (bound to 127.0.0.1).
This process never reads patient images: it lists folder names under the data folder (docs/ by
default) and hands paths to the sealed worker (worker.py), which analyses them in memory. Results
stay in memory until the server stops; "Save Table A" writes a CSV under docs/ only.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATIC = HERE / "static"
DOCS = ROOT / "docs"  # ignored by git: the only place the visualizer writes (Table A exports)
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}

from explain import explain_entry
from report import render_case_report
REGION_CODES = {
    "thigh": ["RF", "VL", "VI", "VM", "SA", "GR", "AM", "SM", "ST", "BL", "BB", "AL", "AB"],
    "pelvis": ["GMX", "GMD", "GMN", "TFL", "IL"],
    "leg": ["TA", "EDL", "PER", "SOL", "MG", "LG", "TP", "FDL", "FHL"],
}


class State:
    def __init__(self, data_root: Path, worker_args: list[str], blind: bool = True, allow_roots=None):
        self.data_root = data_root.resolve()
        self.allow_roots = [self.data_root] + [Path(x).expanduser().resolve() for x in (allow_roots or [])]
        self.worker_args = worker_args
        self.blind = blind
        self.lock = threading.RLock()
        self.cases: dict[str, dict] = {}  # key -> {"id", "case", "final", "known", "revealed"}
        self.slices: dict[str, dict] = {}
        self.explanations: dict[str, dict] = {}
        self.jobs: dict[str, dict] = {}
        self.order: list[str] = []
        self.worker_info: dict | None = None
        self.worker_state = "starting"
        self.worker_error: str | None = None
        self.queue: queue.Queue = queue.Queue()
        self.job_done = threading.Event()
        self.ready = threading.Event()
        self.n_jobs = 0
        self.proc = None

    # ---- worker
    def start_worker(self):
        cmd = [sys.executable, str(HERE / "worker.py"), *self.worker_args]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, bufsize=1, cwd=str(ROOT))
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        threading.Thread(target=self._dispatch, daemon=True).start()

    def _read_stderr(self):
        for line in self.proc.stderr:
            sys.stderr.write("[worker] " + line)

    def _read_stdout(self):
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            self._handle(msg)
        with self.lock:
            self.worker_state = "stopped"
            self.worker_error = self.worker_error or "The analysis process stopped (see the server terminal)."
        self.ready.set()
        self.job_done.set()

    def _handle(self, msg: dict):
        t = msg.get("type")
        with self.lock:
            job = self.jobs.get(msg.get("job"))
            if t == "ready":
                self.worker_info, self.worker_state = msg["info"], "idle"
                self.blind = bool(self.worker_info.get("blind", self.blind))
                self.ready.set()
            elif t == "fatal":
                self.worker_state, self.worker_error = "stopped", msg.get("text")
                self.ready.set()
            elif t in ("progress", "log") and job is not None:
                job["log"].append({"key": msg.get("key"), "text": msg["text"], "t": time.time()})
                del job["log"][:-60]
                if t == "progress":
                    job["step"] = msg["text"]
            elif t == "start" and job is not None:
                job["current"] = {"key": msg["key"], "label": msg["label"], "n": msg["n"], "of": msg["of"]}
                job["step"] = f"Case {msg['n']} of {msg['of']}"
            elif t == "case":
                c = msg["case"]
                key = c["key"]
                if key not in self.cases:
                    self.order.append(key)
                    self.cases[key] = {"id": f"{len(self.order):02d}", "known": c.get("known_guess"),
                                       "revealed": False}
                self.cases[key].update(case=c, final=msg["final"])
                self.slices[key] = msg["slices"]
                if job is not None and msg["final"]:
                    job["finished"] += 1
            elif t == "error" and job is not None:
                job["errors"].append(msg["text"])
                sys.stderr.write(msg.get("trace", "") + "\n")
            elif t == "done" and job is not None:
                job["state"] = "done"
                job["current"] = None
                self.worker_state = "idle"
                self.job_done.set()

    def _dispatch(self):
        while True:
            jid = self.queue.get()
            self.ready.wait()
            with self.lock:
                if self.worker_state == "stopped":
                    self.jobs[jid]["state"] = "failed"
                    self.jobs[jid]["errors"].append(self.worker_error or "analysis process not running")
                    continue
                job = self.jobs[jid]
                job["state"], self.worker_state = "running", "busy"
                self.job_done.clear()
            self.proc.stdin.write(json.dumps(job["spec"]) + "\n")
            self.proc.stdin.flush()
            self.job_done.wait()

    def submit(self, spec: dict, title: str) -> str:
        with self.lock:
            self.n_jobs += 1
            jid = f"J{self.n_jobs}"
            spec = dict(spec, id=jid)
            self.jobs[jid] = {"id": jid, "title": title, "spec": spec, "state": "queued", "step": "Waiting",
                              "log": [], "errors": [], "finished": 0, "current": None, "created": time.time()}
        self.queue.put(jid)
        return jid

    # ---- folders (names only)
    def inside(self, rel: str) -> Path:
        raw = Path(unquote(str(rel or ""))).expanduser()
        p = raw.resolve() if raw.is_absolute() else (self.data_root / raw).resolve()
        if not any(p == root or root in p.parents for root in self.allow_roots):
            raise PermissionError("outside the allowed roots")
        return p

    def rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.data_root)) if p != self.data_root else ""
        except ValueError:
            return str(p)

    def display_rel(self, p: Path) -> str:
        """Human path; in blind mode each segment is replaced by case_NNN."""
        try:
            p.relative_to(self.data_root)
        except ValueError:
            return "external" if self.blind else str(p)
        if not self.blind:
            return self.rel(p)
        cur, names = self.data_root, []
        for part in p.relative_to(self.data_root).parts:
            try:
                siblings = sorted(x.name for x in cur.iterdir() if x.is_dir() and not x.name.startswith("."))
                idx = siblings.index(part) + 1
                names.append(f"case_{idx:03d}")
            except Exception:
                names.append("case")
            cur = cur / part
        return " / ".join(names)

    def crumbs(self, p: Path) -> list[dict]:
        out = [{"name": "input" if self.blind else self.data_root.name, "path": ""}]
        try:
            p.relative_to(self.data_root)
        except ValueError:
            return out + [{"name": self.display_rel(p), "path": str(p)}]
        acc = []
        for part in p.relative_to(self.data_root).parts:
            acc.append(part)
            out.append({"name": self.display_rel(self.data_root.joinpath(*acc)).split(" / ")[-1],
                        "path": "/".join(acc)})
        return out


def folder_hint(p: Path, limit: int = 4000) -> dict:
    """What a folder seems to hold, from file names only (headers are read by the worker)."""
    n, dicom, nifti, dseg = 0, 0, 0, 0
    for dirpath, dirs, files in os.walk(p):
        dirs.sort()
        for f in files:
            n += 1
            low = f.lower()
            if low.endswith("_dseg.nii.gz"):
                dseg += 1
            elif low.endswith((".nii", ".nii.gz")):
                nifti += 1
            elif low.endswith(".dcm") or ("." not in f and f.upper() != "DICOMDIR"):
                dicom += 1
            if n >= limit:
                break
        if n >= limit:
            break
    kind = "segmentations" if dseg else "nifti" if nifti else "dicom" if dicom else "empty" if not n else "other"
    return {"files": n, "dicom": dicom, "nifti": nifti, "dseg": dseg, "kind": kind, "capped": n >= limit}


def suggest_pair(state: State, p: Path, want: str) -> str | None:
    """MareNostrum: the sibling folder holding the other half (images <-> _dseg), by name likeness."""
    best, best_score = None, 0
    for up in (p.parent, p.parent.parent):
        if not up.exists() or (up != state.data_root and state.data_root not in up.parents):
            continue
        for d in sorted(x for x in up.iterdir() if x.is_dir() and x != p and p not in x.parents):
            score = difflib.SequenceMatcher(None, d.name.lower(), p.name.lower()).ratio()
            if score <= best_score or score < 0.3:
                continue
            h = folder_hint(d, 1500)
            if (want == "nifti" and h["nifti"]) or (want == "dseg" and h["dseg"]):
                best, best_score = d, score
    return state.rel(best) if best else None


def pca(state: State, source: str) -> dict:
    """Exploratory PCA of the loaded cases: mean grade per muscle (both sides), median imputation."""
    import numpy as np

    codes = [c for cs in REGION_CODES.values() for c in cs]
    keys, X = [], []
    with state.lock:
        for key in state.order:
            c = state.cases[key]
            rows = ((c["case"].get("sources") or {}).get(source) or {}).get("rows") or []
            v = []
            for code in codes:
                g = [r["grade"] for r in rows
                     if (r.get("code") or r.get("muscle")) == code and r.get("assessable") and r.get("grade") is not None]
                v.append(float(np.mean(g)) if g else np.nan)
            if np.isfinite(v).sum() >= 4:
                keys.append(key)
                X.append(v)
    if len(keys) < 3:
        return {"points": [], "note": "At least 3 cases with 4 or more graded muscles are needed."}
    X = np.array(X)
    keep = np.isfinite(X).sum(0) >= max(2, len(keys) // 2)
    X = X[:, keep]
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, med)
    # z-score each muscle: a high-grade muscle must not dominate only because of its scale
    mean = X.mean(0)
    std = X.std(0)
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    Xs = (X - mean) / std
    u, s, vt = np.linalg.svd(Xs, full_matrices=False)
    var = (s ** 2) / max((s ** 2).sum(), 1e-12)
    pcs = Xs @ vt[:2].T if vt.shape[0] >= 2 else np.c_[Xs @ vt[:1].T, np.zeros(len(keys))]
    return {"points": [{"key": k, "x": float(p[0]), "y": float(p[1])} for k, p in zip(keys, pcs)],
            "explained": [float(v) for v in var[:2]], "muscles": [c for c, k in zip(codes, keep) if k],
            "n": len(keys),
            "note": "Exploratory: one point per case, z-scored grades of the selected source."}


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MuscleDecodeVisualizer"

        def log_message(self, fmt, *args):  # quiet: paths could contain folder names
            pass

        def _json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _html(self, body: str, status=HTTPStatus.OK):
            payload = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            parts = [p for p in u.path.split("/") if p]
            try:
                if not parts or parts[0] == "static":
                    name = "index.html" if not parts else "/".join(parts[1:])
                    f = (STATIC / name).resolve()
                    if STATIC not in f.parents or not f.is_file():
                        return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                    body = f.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", MIME.get(f.suffix, "application/octet-stream"))
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return self.wfile.write(body)
                if parts == ["api", "status"]:
                    with state.lock:
                        return self._json({"worker": state.worker_state, "error": state.worker_error,
                                           "blind": state.blind, "info": state.worker_info, "data_root": state.data_root.name,
                                           "jobs": [{k: j[k] for k in ("id", "title", "state", "step", "finished",
                                                                        "current", "errors")} | {"log": j["log"][-8:]}
                                                    for j in state.jobs.values()]})
                if parts == ["api", "open"]:
                    p = state.inside(q.get("path", ""))
                    if not p.is_dir():
                        return self._json({"error": "not a folder"}, HTTPStatus.BAD_REQUEST)
                    return self._json({"path": str(p), "name": p.name,
                                       "display": state.display_rel(p),
                                       "hint": folder_hint(p)})
                if parts == ["api", "browse"]:
                    p = state.inside(q.get("path", ""))
                    dirs = []
                    children = sorted(x for x in p.iterdir() if x.is_dir() and not x.name.startswith("."))
                    for i, d in enumerate(children, 1):
                        dirs.append({"name": f"case_{i:03d}" if state.blind else d.name,
                                     "path": state.rel(d), **folder_hint(d)})
                    return self._json({"path": state.rel(p), "display": state.display_rel(p),
                                       "name": ("input" if state.blind else p.name) if p != state.data_root else "",
                                       "parent": None if p == state.data_root else state.rel(p.parent),
                                       "crumbs": state.crumbs(p),
                                       "hint": folder_hint(p), "dirs": dirs})
                if parts == ["api", "suggest"]:
                    p = state.inside(q.get("path", ""))
                    return self._json({"path": suggest_pair(state, p, q.get("want", "nifti"))})
                if parts == ["api", "cases"]:
                    with state.lock:
                        return self._json([{"key": k, "id": state.cases[k]["id"], "final": state.cases[k]["final"],
                                            "known": state.cases[k]["known"], "revealed": state.cases[k]["revealed"],
                                            "case": state.cases[k]["case"]} for k in state.order])
                if len(parts) == 4 and parts[:2] == ["api", "cases"] and parts[3] == "explain":
                    with state.lock:
                        entry = state.cases.get(parts[2])
                    if entry is None:
                        return self._json({"error": "no such case"}, HTTPStatus.NOT_FOUND)
                    source = q.get("source", "hybrid")
                    cache_key = parts[2] + "|" + source
                    with state.lock:
                        cached = state.explanations.get(cache_key)
                    if cached is None:
                        cached = explain_entry(entry, source)
                        with state.lock:
                            state.explanations[cache_key] = cached
                    return self._json(cached)
                if len(parts) == 4 and parts[:2] == ["api", "cases"] and parts[3] == "report":
                    with state.lock:
                        entry = state.cases.get(parts[2])
                    if entry is None:
                        return self._json({"error": "no such case"}, HTTPStatus.NOT_FOUND)
                    return self._html(render_case_report(entry, q.get("source", "hybrid")))
                if len(parts) == 4 and parts[:2] == ["api", "cases"] and parts[3] == "slices":
                    with state.lock:
                        sl = (state.slices.get(parts[2]) or {}).get(q.get("source", "unet"), {})
                        return self._json(sl.get(q.get("region", "thigh"), []))
                if parts == ["api", "pca"]:
                    return self._json(pca(state, q.get("source", "hybrid")))
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except PermissionError as e:
                return self._json({"error": str(e)}, HTTPStatus.FORBIDDEN)
            except ValueError as e:
                return self._json({"error": f"bad request: {e}"}, HTTPStatus.BAD_REQUEST)
            except FileNotFoundError:
                return self._json({"error": "folder not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            try:
                b = self._body()
                if parts == ["api", "jobs"]:
                    if b.get("kind") == "dicom":
                        p = state.inside(b["path"])
                        mode = "each" if b.get("mode") == "each" else "single"
                        title = "DICOM · " + ("input" if state.blind else p.name) + (" (each subfolder)" if mode == "each" else "")
                        return self._json({"id": state.submit({"kind": "dicom", "path": str(p), "mode": mode}, title)})
                    if b.get("kind") == "marenostrum":
                        n, d = state.inside(b["nifti"]), state.inside(b["dseg"])
                        return self._json({"id": state.submit({"kind": "marenostrum", "nifti": str(n), "dseg": str(d)},
                                                              f"MareNostrum · {d.name}")})
                    return self._json({"error": "unknown kind"}, HTTPStatus.BAD_REQUEST)
                if len(parts) == 4 and parts[:2] == ["api", "cases"]:
                    key = parts[2]
                    with state.lock:
                        c = state.cases.get(key)
                        if c is None:
                            return self._json({"error": "no such case"}, HTTPStatus.NOT_FOUND)
                        if parts[3] == "known":
                            if state.blind:
                                return self._json({"error": "blind mode: diagnosis is disabled"}, HTTPStatus.FORBIDDEN)
                            c["known"] = (b.get("known") or None)
                            c["known"] = c["known"].upper() if c["known"] else None
                            if "revealed" in b:
                                c["revealed"] = bool(b["revealed"])
                            return self._json({"ok": True})
                        if parts[3] == "export":
                            source = b.get("source", "hybrid")
                            rows = ((c["case"].get("sources") or {}).get(source) or {}).get("rows") or []
                            cols = ["code", "side", "region", "grade", "ff", "distribution", "volume", "gradient",
                                    "csa_mm2", "asymmetry", "status", "confidence", "source"]
                            buf = io.StringIO()
                            w = csv.DictWriter(buf, fieldnames=["case"] + cols, extrasaction="ignore")
                            w.writeheader()
                            for r in rows:
                                w.writerow({"case": f"C{c['id']}", **r})
                            out = DOCS / "visualizer_exports" / f"table_a_C{c['id']}_{source}.csv"
                            out.parent.mkdir(parents=True, exist_ok=True)
                            out.write_text(buf.getvalue())
                            return self._json({"saved": str(out.relative_to(ROOT))})
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except PermissionError as e:
                return self._json({"error": str(e)}, HTTPStatus.FORBIDDEN)
            except (KeyError, ValueError) as e:
                return self._json({"error": f"bad request: {e}"}, HTTPStatus.BAD_REQUEST)

        def do_DELETE(self):
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            if len(parts) == 3 and parts[:2] == ["api", "cases"]:
                with state.lock:
                    if parts[2] in state.cases:
                        state.order.remove(parts[2])
                        state.cases.pop(parts[2])
                        state.slices.pop(parts[2], None)
                return self._json({"ok": True})
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data", default=str(DOCS), help="folder the interface can browse (default docs/)")
    ap.add_argument("--allow-root", action="append", default=[], metavar="FOLDER",
                    help="extra folder allowed for external DICOM/NIfTI jobs (repeatable)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--stride", type=int, default=1, help="UNet v1: every n-th thigh slice (2-4 = faster)")
    ap.add_argument("--no-tta", action="store_true", help="UNet v1 without test-time augmentation (faster)")
    ap.add_argument("--show-labels", action="store_true", help="show folder names and diagnosis (local demo)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--add-dicom", action="append", default=[], metavar="FOLDER",
                    help="load at start: each subfolder of FOLDER (inside --data or --allow-root) is a case")
    ap.add_argument("--add-marenostrum", nargs=2, action="append", default=[], metavar=("NIFTI", "DSEG"),
                    help="load at start: images given to mm_segment and its results (inside --data or --allow-root)")
    args = ap.parse_args(argv)

    wargs = ["--device", args.device, "--stride", str(args.stride)] + (["--no-tta"] if args.no_tta else [])
    if args.show_labels:
        wargs.append("--show-labels")
    state = State(Path(args.data), wargs, blind=not args.show_labels, allow_roots=args.allow_root)
    state.start_worker()
    for f in args.add_dicom:
        p = state.inside(f)
        state.submit({"kind": "dicom", "path": str(p), "mode": "each"},
                     "DICOM · " + ("input" if state.blind else p.name) + " (each subfolder)")
    for n, d in args.add_marenostrum:
        pn = state.inside(n)
        pd = state.inside(d)
        state.submit({"kind": "marenostrum", "nifti": str(pn), "dseg": str(pd)},
                     "MareNostrum · " + ("input" if state.blind else pd.name))
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    print(f"MuscleDecode visualizer: {url}   (Ctrl+C to stop; results are kept in memory only)", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if state.proc and state.proc.poll() is None:
            state.proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
