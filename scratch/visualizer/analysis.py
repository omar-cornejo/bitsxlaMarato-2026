"""What the visualizer shows, computed with the existing pipelines (nothing new is invented here).

Runs inside the sealed worker process (worker.py): reads cases read-only, keeps everything in memory.

For each case:
  - UNet v1 (scratch/tableA, Omar's from-scratch model): Table A of the 11 thigh muscles + Table B.
  - MuscleMap (muscledecode, pretrained whole-body): Table A of 27 muscles + Table B
    (segmented here from DICOM, or read from MareNostrum mm_segment results, *_dseg.nii.gz).
  - Hybrid: UNet v1 where it gives a value, MuscleMap where it does not (the source is kept per row).
  - The segmented slices (image + labels) for the viewer.
Table B is always scratch/tableA/table_b.match_case, as in Omar's notebooks.
"""
from __future__ import annotations

import base64
import hashlib
import io
import re
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TABLEA = ROOT / "scratch" / "tableA"
for p in (str(ROOT), str(TABLEA)):
    if p not in sys.path:
        sys.path.insert(0, p)

from muscledecode import labels as L  # noqa: E402
from muscledecode.case import analyse_case, table_a_rows  # noqa: E402
from muscledecode.dicomio.series import candidate_series, is_fat_suppressed, scan  # noqa: E402
from muscledecode.dseg import analyse_pairs, find_pairs  # noqa: E402

import config as v1_config  # noqa: E402  (scratch/tableA)
from dicom_io import body_crop  # noqa: E402
from features import MUSCLE_TO_CODE  # noqa: E402
from table_b import match_case  # noqa: E402
from tta import DEFAULT_VARIANTS  # noqa: E402

DISEASES = {"COL6", "DMD", "LAMA2", "LMNA", "RYR1", "SEPN1", "SMA", "TK2", "TPM3", "TTN"}
HEALTHY_WORDS = ("sano", "normal", "healthy", "control")
FAT_SUPPRESSED_WORDS = ("STIR", "TIRM")


def blind_id(path) -> str:
    """Stable pseudonymous id; never shows the folder name."""
    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:8]
    return f"H_{digest.upper()}"


def guess_known(name: str) -> str | None:
    """Diagnosis suggested by a folder name (editable in the interface, hidden until revealed)."""
    n = name.strip().lower()
    if any(w in n for w in HEALTHY_WORDS) or re.fullmatch(r"\d+\s*y.*", n):
        return "HEALTHY"
    up = re.sub(r"[^A-Z0-9]", "", name.upper())
    return up if up in DISEASES else None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if v != v or v in (float("inf"), float("-inf")) else v
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ---------------------------------------------------------------- slices for the viewer

def _window(volume_images) -> tuple[float, float]:
    vals = np.concatenate([im[::4, ::4].ravel() for im in volume_images])
    lo, hi = np.percentile(vals, [1, 99.5])
    return float(lo), float(max(hi, lo + 1e-6))


def _png(image: np.ndarray, lo: float, hi: float) -> str:
    from PIL import Image

    u8 = (np.clip((image - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()  # in memory only
    Image.fromarray(u8).save(buf, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _mask(labels: np.ndarray) -> str:
    """Our label ids (1-54, muscledecode.labels) as zlib bytes; the browser inflates them."""
    return base64.b64encode(zlib.compress(np.clip(labels, 0, 255).astype(np.uint8).tobytes(), 6)).decode()


def _slice_list(images, labels_by_index, spacing, z_of, used) -> list[dict]:
    if not labels_by_index:
        return []
    lo, hi = _window([images[i] for i in labels_by_index])
    out = []
    for i in sorted(labels_by_index):
        im, lab = images[i], labels_by_index[i]
        out.append({"index": int(i), "z": z_of(i), "h": int(im.shape[0]), "w": int(im.shape[1]),
                    "spacing": [float(spacing[0]), float(spacing[1])], "used": bool(i in used),
                    "img": _png(im, lo, hi), "mask": _mask(lab)})
    return out


def _v1_labels_to_ours(mask: np.ndarray, image: np.ndarray) -> np.ndarray:
    """v1 class index (CLASS_NAMES order) + side by the body midline -> our label ids."""
    _, _, midline, _ = body_crop(image)
    cols = np.arange(mask.shape[1])[None, :]
    out = np.zeros(mask.shape, np.uint8)
    for c, name in enumerate(v1_config.CLASS_NAMES[1:], start=1):
        code = MUSCLE_TO_CODE.get(name)
        if code is None:
            continue
        m = mask == c
        out[m & (cols < midline)] = L.label_of(code, "R")  # image left = patient right, as features.py
        out[m & (cols >= midline)] = L.label_of(code, "L")
    return out


# ---------------------------------------------------------------- tables

def _side(s) -> str:
    return {"right": "R", "left": "L"}.get(s, s)


def _v1_rows(result) -> list[dict]:
    rows = []
    for r in result["rows"]:
        code = r.get("code") or r.get("muscle")
        if code not in L.CODES:
            continue
        ok = r.get("status") != "unable_to_assess" and r.get("grade") is not None
        rows.append({"code": code, "side": _side(r["side"]), "region": "thigh", "ff": r.get("ff"),
                     "grade": r.get("grade"), "distribution": r.get("distribution"), "volume": r.get("volume"),
                     "gradient": r.get("gradient"), "csa_mm2": r.get("csa_mm2"),
                     "csa_norm": r.get("csa_norm", r.get("csa_rel")),
                     "asymmetry": r.get("asymmetry", r.get("asym_csa")),
                     "status": r.get("status"), "reason": r.get("reason"), "confidence": r.get("confidence"),
                     "assessable": ok, "source": "unet" if ok else None})
    return rows


def _mm_rows(rows_a) -> list[dict]:
    rows = []
    for r in rows_a:
        code = r.get("code") or r.get("muscle")
        ok = r.get("status") == "ok"
        rows.append({"code": code, "side": r["side"], "region": r["region"], "ff": r.get("ff"),
                     "grade": r.get("grade"), "distribution": r.get("distribution"), "volume": r.get("volume"),
                     "gradient": r.get("gradient"), "csa_mm2": r.get("csa_mm2"), "asymmetry": r.get("asym_csa"),
                     "asym_ff": r.get("asym_ff"), "ff_rel": r.get("ff_rel"), "rank": r.get("rank"),
                     "status": r.get("status"), "reason": None, "confidence": r.get("confidence"),
                     "assessable": ok, "source": "musclemap" if ok else None})
    return rows


def hybrid_rows(v1_rows: list[dict] | None, mm_rows: list[dict] | None) -> list[dict]:
    """UNet v1 where it gives a value; MuscleMap where it does not (and for AL/AB, pelvis, leg)."""
    v1 = {(r["code"], r["side"]): r for r in v1_rows or []}
    mm = {(r["code"], r["side"]): r for r in mm_rows or []}
    out = []
    for m in L.ALL_MUSCLES:
        key = (m.code, m.side)
        a, b = v1.get(key), mm.get(key)
        if a and a["assessable"]:
            out.append(dict(a))
        elif b and b["assessable"]:
            out.append(dict(b))
        else:
            base = dict(a or b or {"code": m.code, "side": m.side, "region": L.REGION[m.code], "grade": None,
                                   "status": "not_found"})
            base.update(assessable=False, source=None)
            out.append(base)
    return out


def _table_b(rows: list[dict], case_id: str, sequence: str, use_ff: bool, normal_ranges=None, v1_result=None):
    """scratch/tableA/table_b.match_case on these rows. Its adapter needs status, grade and confidence:
    MuscleMap rows that passed muscledecode QC but have no confidence (mm_segment saves none) count as 1."""
    shaped = []
    for r in rows:
        shaped.append({"code": r["code"], "side": r["side"], "grade": r.get("grade") if r["assessable"] else None,
                       "status": r.get("status") if r["assessable"] else "unable_to_assess",
                       "confidence": (r.get("confidence") if r.get("confidence") is not None else 1.0),
                       "ff": r.get("ff"), "distribution": r.get("distribution"), "volume": r.get("volume"),
                       "gradient": r.get("gradient")})
    case = dict(v1_result or {})
    case.update({"case_id": case_id, "case_key": None, "group": "disease", "sequence": sequence, "rows": shaped})
    if v1_result is not None:
        case["rows"] = v1_result["rows"]  # v1: exactly Omar's rows (normality reads them too)
    m = match_case(case, normal_ranges=normal_ranges, use_ff=use_ff)
    m.pop("measures", None)
    return m


def _coverage(rows: list[dict]) -> dict:
    out = {}
    for region, codes in L.REGIONS.items():
        rr = [r for r in rows if r["code"] in codes]
        out[region] = {"assessed": sum(r["assessable"] for r in rr), "total": 2 * len(codes),
                       "unet": sum(r.get("source") == "unet" for r in rr),
                       "musclemap": sum(r.get("source") == "musclemap" for r in rr)}
    return out


# ---------------------------------------------------------------- the engine

class Engine:
    def __init__(self, device: str = "cpu", stride: int = 1, tta: bool = True, blind: bool = True, log=print):
        import torch

        self.log, self.stride, self.blind = log, stride, blind
        self.device = torch.device(device)
        self.variants = DEFAULT_VARIANTS if tta else ("identity",)
        self.info = {"device": device, "blind": blind, "unet": None, "musclemap": None, "normality": None}
        self.v1 = self.mm = None
        self.normal_ranges = self.volume_ranges = None
        if Path(v1_config.CKPT_PATH).exists():
            from run_tableA import load_model

            self.v1 = load_model(self.device)
            self.info["unet"] = str(v1_config.CKPT_PATH)
        from muscledecode.segment.musclemap import MuscleMapSegmenter, model_dir, weights_available

        if weights_available():
            self.mm = MuscleMapSegmenter(device=device)
            self.info["musclemap"] = f"{self.mm.name} ({model_dir()})"
        cache = TABLEA / "artifacts" / "public_features.pkl"
        if cache.exists():  # public controls only (Omar's cache)
            import pickle

            from features import volume_ranges_from_cases
            from normality import compute_normality
            from public_features import control_features

            with open(cache, "rb") as f:
                controls = control_features(pickle.load(f))
            self.normal_ranges = compute_normality(controls, seed=42)
            self.volume_ranges = volume_ranges_from_cases(controls)
            self.info["normality"] = f"{len(controls)} public controls"

    # ---- one case, both models
    def _new_case(self, key, label, kind, known):
        return {"key": key, "label": label, "kind": kind, "known_guess": known, "sources": {}, "notes": []}

    def _run_v1(self, case, label, sequence, *, cfg=None, case_dir=None, volume=None):
        from run_tableA import process_case, process_volume

        if self.v1 is None:
            case["notes"].append("UNet v1 weights not found: only MuscleMap.")
            return None, {}
        fs = sequence != "T1"
        if volume is not None:
            vol, spacing, series, z = volume
            cfg = {"case_id": case["key"], "series": series, "z_max": None, "sequence": sequence, "assess_fat": not fs}
            res = process_volume(label, cfg, vol, spacing, series, z, self.v1, self.device, self.variants,
                                 stride=self.stride, volume_ranges=self.volume_ranges, keep_masks=True)
        else:
            res = process_case(label, self.v1, self.device, self.variants, stride=self.stride, cfg=cfg,
                               case_dir=case_dir, volume_ranges=self.volume_ranges, keep_masks=True)
        if res is None:
            case["notes"].append("UNet v1: no series could be processed.")
            return None, {}
        rows = _v1_rows(res)
        part = {"series": res["series"], "sequence": res["sequence"], "quality": res["quality"], "rows": rows,
                "coverage": _coverage(rows),
                "table_b": _table_b(rows, case["key"], res["sequence"], False, self.normal_ranges, v1_result=res)}
        if self.normal_ranges is not None:
            from normality import evaluate_case_normality

            ev = evaluate_case_normality(res, self.normal_ranges)
            part["normality"] = {"status": ev["status"], "n_flags": ev["n_flags"],
                                 "flags": [{"muscle": f["muscle"], "feature": f["feature"], "value": f["value"]}
                                           for f in ev["flags"]]}
        vol = res["vol"]
        images = {z: vol[:, :, z] for z in res["masks"]}
        labels = {z: _v1_labels_to_ours(m, vol[:, :, z]) for z, m in res["masks"].items()}
        zs = res.get("z_positions") or []
        slices = {"thigh": _slice_list(images, labels, res["spacing"],
                                       lambda i: float(zs[i]) if i < len(zs) else None, set(res["masks"]))}
        return part, slices

    def _mm_part(self, case, res, info, trace):
        rows = _mm_rows(table_a_rows(res, case["key"]))
        regions = {}
        for r, v in info.items():
            regions[r] = None if not v else {k: v.get(k) for k in ("series", "slices", "assessed", "fat_suppressed",
                                                                   "low_contrast")}
        part = {"rows": rows, "coverage": _coverage(rows), "regions": regions, "warnings": list(res.warnings),
                "note": res.note, "scale": getattr(res, "scale", 1.0),
                "table_b": _table_b(rows, case["key"], "T1", True)}
        slices = {}
        cache = trace.get("cache")
        for r, vol in trace.get("volumes", {}).items():
            labels = {i: v[0] for (vid, i), v in cache.store.items() if vid == id(vol)}
            images = {i: vol.slices[i].image for i in labels}
            used = set((info.get(r) or {}).get("used", []))
            slices[r] = _slice_list(images, labels, vol.slices[0].spacing,
                                    lambda i, v=vol: v.slices[i].position_z, used)
        return part, slices

    def _finish(self, case, slices, emit, final):
        s = case["sources"]
        if "unet" in s or "musclemap" in s:
            rows = hybrid_rows((s.get("unet") or {}).get("rows"), (s.get("musclemap") or {}).get("rows"))
            seq = (s.get("unet") or {}).get("sequence", "T1")
            s["hybrid"] = {"rows": rows, "coverage": _coverage(rows),
                           "table_b": _table_b(rows, case["key"], "T1" if "musclemap" in s else seq, False)}
        emit({"type": "case", "case": _jsonable(case), "slices": slices, "final": final})

    def analyse_dicom(self, key, label, case_dir, series, known, emit, source_name=None):
        case = self._new_case(key, label, "dicom", known)
        slices = {"unet": {}, "musclemap": {}}
        lookup = source_name or label
        v1_cfg = v1_config.CASE_CONFIG.get(v1_config.CASE_ALIASES.get(lookup, lookup))
        cands = candidate_series(series)
        if v1_cfg:  # a known case: the series Omar chose for it
            cfg = dict(v1_cfg, case_id=key)
        elif cands:  # a new case: best axial T1 by its header (muscledecode), as v1 needs one series
            fs = is_fat_suppressed(cands[0]) or any(w in cands[0].description.upper() for w in FAT_SUPPRESSED_WORDS)
            cfg = {"case_id": key, "series": cands[0].description, "z_max": None,
                   "sequence": "TIRM" if fs else "T1", "assess_fat": not fs}
        else:
            cfg = None
        if cfg:
            emit({"type": "progress", "key": key, "text": f"UNet v1 · series '{cfg['series']}'"})
            part, sl = self._run_v1(case, label, cfg["sequence"], cfg=cfg, case_dir=case_dir)
            if part:
                case["sources"]["unet"], slices["unet"] = part, sl
                self._finish(case, slices, emit, final=self.mm is None)
        if self.mm is not None:
            emit({"type": "progress", "key": key, "text": "MuscleMap · choosing series and segmenting"})
            trace = {}
            res, info = analyse_case(series, self.mm, trace)
            if res is None:
                case["notes"].append("MuscleMap: no thigh, pelvis or leg series found.")
            else:
                case["sources"]["musclemap"], slices["musclemap"] = self._mm_part(case, res, info, trace)
        else:
            case["notes"].append("MuscleMap weights not found (models/musclemap).")
        self._finish(case, slices, emit, final=True)

    def analyse_marenostrum(self, key, label, pairs, known, emit):
        case = self._new_case(key, label, "marenostrum", known)
        slices = {"unet": {}, "musclemap": {}}
        emit({"type": "progress", "key": key, "text": "MuscleMap · reading mm_segment results"})
        trace = {}
        res, info = analyse_pairs(pairs, None, trace)
        if res is None:
            case["notes"].append("No thigh, pelvis or leg muscles in the segmentations.")
        else:
            case["sources"]["musclemap"], slices["musclemap"] = self._mm_part(case, res, info, trace)
        thigh = trace.get("volumes", {}).get("thigh")
        if thigh is not None and self.v1 is not None:
            emit({"type": "progress", "key": key, "text": "UNet v1 · same thigh series"})
            vol = np.stack([s.image for s in thigh.slices], axis=2)
            z = np.array([s.position_z for s in thigh.slices], dtype=float)
            seq = "TIRM" if (info.get("thigh") or {}).get("fat_suppressed") else "T1"
            part, sl = self._run_v1(case, label, seq, volume=(vol, thigh.slices[0].spacing, thigh.description, z))
            if part:
                case["sources"]["unet"], slices["unet"] = part, sl
        elif self.v1 is None:
            case["notes"].append("UNet v1 weights not found: only MuscleMap.")
        self._finish(case, slices, emit, final=True)

    # ---- jobs
    def run(self, job: dict, emit) -> None:
        jid = job["id"]
        if job["kind"] == "dicom":
            root = Path(job["path"])
            folders = [root] if job.get("mode") != "each" else sorted(d for d in root.iterdir() if d.is_dir())
            todo = []
            for d in folders:
                emit({"type": "progress", "key": None, "text": f"Reading DICOM headers in '{d.name}'"})
                studies = sorted(scan(d).items())
                for k, (_, series) in enumerate(studies, 1):
                    if self.blind:
                        label = blind_id(d if len(studies) == 1 else f"{d}/study{k}")
                        known = None
                    else:
                        label = d.name if len(studies) == 1 else f"{d.name} (study {k})"
                        known = guess_known(d.name)
                    todo.append((label, d, series, known))
            if not todo:
                emit({"type": "progress", "key": None, "text": "No DICOM study found in this folder."})
            for n, (label, d, series, known) in enumerate(todo, 1):
                key = f"{jid}-{n}"
                emit({"type": "start", "key": key, "label": label, "n": n, "of": len(todo)})
                self.analyse_dicom(key, label, d, series, known, emit, source_name=d.name)
        elif job["kind"] == "marenostrum":
            cases = find_pairs(job["nifti"], job["dseg"])
            if not cases:
                emit({"type": "progress", "key": None,
                      "text": "No image with a matching <name>_dseg.nii.gz (the two folders need the same layout)."})
            per_disease: dict[str, int] = {}
            for n, rel in enumerate(sorted(cases), 1):
                disease = rel.parts[-2] if len(rel.parts) >= 2 else (rel.parts[-1] if rel.parts else "case")
                per_disease[disease] = per_disease.get(disease, 0) + 1
                if self.blind:
                    label = blind_id(rel)
                    known = None
                else:
                    label = f"{disease} · case {per_disease[disease]}"  # never the case folder name (may identify)
                    known = guess_known(disease)
                key = f"{jid}-{n}"
                emit({"type": "start", "key": key, "label": label, "n": n, "of": len(cases)})
                self.analyse_marenostrum(key, label, cases[rel], known, emit)
        else:
            raise ValueError(f"unknown job kind {job['kind']!r}")
