"""Analyse a whole series (several axial slices) and evaluate a folder of cases.

Per slice: segmentation -> fat measures -> QC. The mid-thigh slices are the
ones where most of the 13 muscles are visible on both sides; per muscle the
median fat fraction over those slices gives the case-level grade. The
pattern matcher then runs on the case-level grades.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import ndimage as ndi

from muscledecode import labels as L
from muscledecode.grade import fat
from muscledecode.grade.fat import MuscleMeasure, grade_from_ff
from muscledecode.knowledge.classifier import rank, score_all
from muscledecode.knowledge.patterns import load_patterns
from muscledecode.qc import rules
from muscledecode.qc.rules import QCResult
from muscledecode.report.structured import build_report

SELECT_FRACTION = 0.8  # keep slices showing >= 80% of the best slice's muscles
COARSE_SLICES = 16  # first pass over the whole series (~3 s per slice on CPU)
REFINE_SLICES = 8  # extra slices around the position with most muscles
QUICK_SLICES = 6  # per candidate series, to pick the one that shows the thigh
MAX_CANDIDATES = 5
FEMUR_MIN_PX = 50
# one limb level per axial slice: a slice is thigh (femur) or leg (tibia + fibula), never both (the knee
# aside, where the larger bone decides). Enlarged images of small children made MuscleMap label leg
# muscles as thigh muscles in leg slices; the bones it also segments tell the level.
ONE_LIMB_LEVEL = False  # off until validated on public slices (experiment pending); the test enables it
_THIGH_IDS = np.array([m.label for m in L.ALL_MUSCLES if L.REGION[m.code] == "thigh"])
_LEG_IDS = np.array([m.label for m in L.ALL_MUSCLES if L.REGION[m.code] == "leg"])
# fat suppression: bright non-muscle tissue INSIDE THE BODY vs muscle. Public slices (HuashanMyo, mid
# thigh): T1 adult >= 1.33 (27), T1 simulated small child >= 1.13 (1/26 below 1.25), STIR <= 1.22 (20).
# The former check (non-muscle pixels above the image median) counted background: it called 19 % of
# adult T1 and 100 % of simulated small-child T1 fat-suppressed, so valid T1 thighs were discarded.
FAT_MUSCLE_MIN_RATIO = 1.25
# pseudo fat fraction = (I - muscle) / (fat - muscle): a 10 % error in muscle signal (coil, partial volume)
# becomes 0.1 / (contrast - 1) in fat fraction. Below 1.8 that is > 0.125, about one Mercuri grade:
# the region is "unable to assess" (seen in a small healthy child; public T1 subjects are all >= 1.81)
MIN_GRADING_CONTRAST = 1.8
MIN_REGION_MUSCLES = {"thigh": 4, "pelvis": 2, "leg": 3}  # quick scan: below this -> region not in series
# hackathon cohort is paediatric: with the age missing from the headers (anonymised DICOM, or mm_segment
# results that carry no header) the paediatric key contrasts are used, not the adult ones
PEDIATRIC_COHORT = True
MIN_DISTINCT_MUSCLES_FOR_SUGGESTION = 10  # sides merged. Public simulation: with <= 8 muscles the
# rules are at chance (TTN top-3 15% in TTN patients vs 14% others); with 10: 35% vs 10%; all: 58% vs 5%
MIN_CASES_PER_ROW = 3  # privacy: never print per-disease rows describing 1-2 patients
GRADIENT_MIN_SLICES, GRADIENT_MIN_SPAN_MM, GRADIENT_MIN_DIFF = 4, 40.0, 0.10
RETRY_SCALES = (1.0, 1.6, 2.2)  # image enlargement tried in order when few muscles are found
# also retry when the thigh was found (and is gradable) but fewer than half of ONE thigh's 13 muscles
# were assessed: pelvis and leg can add up to enough muscles while the thigh, which carries the
# healthy-range gate and most pattern signs, failed (seen in a small child; one-leg scans give 13)
RETRY_IF_THIGH_BELOW = 7
RETRY_IF_ASSESSED_BELOW = 16


@dataclass
class CaseResult:
    n_slices: int
    scan: list  # [(relative position 0-1, muscles visible)]
    qc_reasons: dict
    used_slices: list[int]
    measures: dict
    qc: dict
    candidates: list
    note: str | None
    report: object
    warnings: list[str]
    # when the pipeline abstains (candidates empty): the patterns scored anyway, low evidence,
    # never presented as a suggestion without the note that explains the abstention
    tentative: list = field(default_factory=list)


def _n_visible(labels: np.ndarray, side: str, codes=None) -> int:
    ids = {m.label for m in L.ALL_MUSCLES if m.side == side and (codes is None or m.code in codes)}
    return len(ids & set(np.unique(labels).tolist()))


def _visible(labels: np.ndarray, codes=None) -> int:
    # muscles visible in total (works with one leg out of the field of view)
    return _n_visible(labels, "R", codes) + _n_visible(labels, "L", codes)


def _fat_muscle_ratio(image: np.ndarray, labels: np.ndarray) -> float:
    """Bright non-muscle tissue of the body vs muscle. On T1, subcutaneous fat is clearly brighter;
    on STIR/TIRM it is suppressed. Background is excluded (small children fill little of the image)."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu

    mus = image[labels > 0]
    body = ndi.binary_fill_holes(image > threshold_otsu(image) * 0.5)
    other = image[body & ~ndi.binary_dilation(labels > 0, iterations=2)]
    if mus.size < 100 or other.size < 100:
        return float("nan")
    return float(np.percentile(other, 90) / max(np.median(mus), 1e-6))


class _SegCache:
    """Segment each slice at most once, whatever region asks for it."""

    def __init__(self, segmenter):
        self.seg, self.store = segmenter, {}
        self.level_fixes = Counter()  # slices whose labels of the other limb level were removed

    def get(self, vol, i: int):
        key = (id(vol), i)
        if key not in self.store:
            sl = vol.slices[i]
            labels, conf = self.seg.predict(sl.image, sl.spacing, vol.iop)
            fem = getattr(self.seg, "last_femur_px", 0)
            if ONE_LIMB_LEVEL:
                labels, conf = self._one_level(labels, conf, fem, getattr(self.seg, "last_leg_bone_px", 0))
            self.store[key] = (labels, conf, fem > FEMUR_MIN_PX)
        return self.store[key]

    def _one_level(self, labels, conf, femur_px: int, leg_bone_px: int):
        if leg_bone_px > max(femur_px, FEMUR_MIN_PX):
            wrong, name = _THIGH_IDS, "thigh labels removed from leg slices"
        elif femur_px > max(leg_bone_px, FEMUR_MIN_PX):
            wrong, name = _LEG_IDS, "leg labels removed from thigh slices"
        else:
            return labels, conf
        bad = np.isin(labels, wrong)
        if not bad.any():
            return labels, conf
        self.level_fixes[name] += 1
        labels = np.where(bad, 0, labels).astype(labels.dtype)
        return labels, {m: c for m, c in conf.items() if m.label not in set(wrong.tolist())}


TTA_ANGLES = (-5.0, 5.0)  # degrees: ff_sd_tta of Table A (TABLA_A.md)


class _RotatedSegmenter:
    """Test-time augmentation: segment a slightly rotated copy of each slice, rotate the labels back."""

    def __init__(self, segmenter, angle: float):
        self.seg, self.angle = segmenter, angle

    def __getattr__(self, name):  # second, last_femur_px, name... of the wrapped segmenter
        return getattr(self.seg, name)

    @property
    def scale(self):  # image enlargement for small children: set on the wrapped segmenter
        return self.seg.scale

    @scale.setter
    def scale(self, value):
        self.seg.scale = value

    def predict(self, image, spacing, iop=None):
        rotated = ndi.rotate(image, self.angle, reshape=False, order=1, mode="nearest")
        labels, conf = self.seg.predict(rotated, spacing, iop)
        back = ndi.rotate(labels, -self.angle, reshape=False, order=0, mode="constant", cval=0)
        return back.astype(labels.dtype), conf


def _region_pass(vol, cache: _SegCache, codes, warnings: list) -> dict:
    """Find the slices that show this region best and measure its muscles there."""
    n = len(vol.slices)
    done: dict[int, tuple] = {}

    def run(i: int):
        if i in done or not 0 <= i < n:
            return
        sl = vol.slices[i]
        if rules.burned_in_text_suspect(sl.image, sl.burned_in_annotation):
            warnings.append("Possible text burned into an image: stop and inform the mentors.")
        labels, conf, fem = cache.get(vol, i)
        done[i] = (i, sl, labels, conf, _visible(labels, codes), fem)

    for i in np.unique(np.linspace(0, n - 1, min(COARSE_SLICES, n)).round().astype(int)) if n else []:
        run(int(i))
    if done:
        peak = max(done.values(), key=lambda p: p[4])[0]
        step = max(n // COARSE_SLICES, 1)
        for i in range(peak - 2 * step, peak + 2 * step + 1):
            if len(done) >= COARSE_SLICES + REFINE_SLICES:
                break
            run(i)
    per_slice = [done[i] for i in sorted(done)]
    scan = [(p[0] / max(n - 1, 1), p[4], p[5]) for p in per_slice]
    out = {"scan": scan, "chosen": [], "ffs": {}, "reasons": Counter(), "contrasts": [], "best": None,
           "fat_suppressed": False, "mreasons": {}}
    if not per_slice:
        return out
    best = max(p[4] for p in per_slice)
    chosen = [p for p in per_slice if p[4] >= max(SELECT_FRACTION * best, 1)]
    region_muscles = [m for m in L.ALL_MUSCLES if m.code in codes]
    second = getattr(cache.seg, "second", None) if "VL" in codes else None  # thigh only
    for i, sl, labels, conf, _, _ in chosen:
        refs: dict = {}
        ms = fat.measure(sl.image, labels, sl.spacing, refs_out=refs)
        disagree = set()
        if second is not None:  # second opinion: muscles the two models segment differently are not graded
            from muscledecode.segment.scratch_unet import DISAGREE_DICE, agreement

            sc = getattr(cache.seg, "scale", 1.0) or 1.0  # same enlargement as MuscleMap (small children)
            disagree = {m for m, d in agreement(labels, second.predict_codes(sl.image, scale=sc)).items()
                        if d < DISAGREE_DICE and m in ms}
        out["contrasts"] += [f_ / max(m_, 1e-6) for m_, f_ in refs.values()]
        tot: dict = {}
        for m, me in ms.items():
            key = (L.REGION[m.code], m.side)
            tot[key] = tot.get(key, 0.0) + me.area_mm2
        for m, me in ms.items():
            me.rel_area = me.area_mm2 / max(tot[(L.REGION[m.code], m.side)], 1e-6)
        for m in region_muscles:
            if m in disagree:
                out["reasons"]["the two segmentation models disagree"] += 1
                out["mreasons"].setdefault(m, Counter())["the two segmentation models disagree"] += 1
                continue
            q = rules.check_muscle(m, sl.image, labels, sl.spacing, conf)
            if q.assessable and m in ms:
                ms[m].confidence = conf.get(m, float("nan"))
                out["ffs"].setdefault(m, []).append((i, ms[m]))
            elif q.reason != "muscle not identified in this slice":
                out["reasons"][(q.reason or "no measurement").split(" (")[0]] += 1
                out["mreasons"].setdefault(m, Counter())[(q.reason or "no measurement").split(" (")[0]] += 1
    if chosen:
        b = max(chosen, key=lambda p: p[4])
        out["best"] = b[:5]
        _, bsl, blab, _, _, _ = b
        ratio = _fat_muscle_ratio(bsl.image, blab)
        if ratio == ratio and ratio < FAT_MUSCLE_MIN_RATIO:
            out["fat_suppressed"] = True
            warnings.append(f"Fat is not brighter than muscle (ratio {ratio:.2f}): probably a fat-suppressed "
                            "sequence (STIR/TIRM); T1-based fat grading is not reliable for this series.")
    out["chosen"] = chosen
    return out


def _gradient(vals, z_of) -> str:
    """Fat predominance along the muscle: upper vs lower third of the analysed slices.

    Papers use it (TTN: upper semitendinosus; SEPN1: distal gastrocnemius). Needs >= 4 slices
    spanning >= 40 mm; z increases towards the head in DICOM patient coordinates."""
    if len(vals) < GRADIENT_MIN_SLICES or z_of is None:
        return "unknown"
    zs = [(z_of(i), v.fat_fraction) for i, v in vals if z_of(i) is not None]
    if len(zs) < GRADIENT_MIN_SLICES or max(z for z, _ in zs) - min(z for z, _ in zs) < GRADIENT_MIN_SPAN_MM:
        return "unknown"
    zs.sort()
    k = max(len(zs) // 3, 1)
    distal, proximal = np.median([f for _, f in zs[:k]]), np.median([f for _, f in zs[-k:]])
    if proximal - distal > GRADIENT_MIN_DIFF:
        return "proximal"
    if distal - proximal > GRADIENT_MIN_DIFF:
        return "distal"
    return "uniform"


def _status_code(reason: str | None) -> str:
    """QC reason text -> TABLA_A.md status code."""
    r = (reason or "").lower()
    if "too small" in r:
        return "too_small"
    if "field of view" in r:
        return "out_of_fov"
    if any(k in r for k in ("confidence", "disagree", "too thin", "fragmented")):
        return "low_conf"  # segmentation not trustworthy in every analysed slice
    if "fat-suppressed" in r or "fat cannot be graded" in r:
        return "fat_suppressed"
    return "not_found"


def _aggregate(ffs: dict, codes, measures: dict, qc: dict, missing_reason: str, z_of=None, mreasons=None) -> None:
    """Median fat fraction over the chosen slices -> one measure per muscle."""
    for m in L.ALL_MUSCLES:
        if m.code not in codes:
            continue
        vals = ffs.get(m, [])
        if not vals:
            # the most frequent reason over the analysed slices, kept as written so the report says why
            top = (mreasons or {}).get(m, Counter()).most_common(1)
            qc[m] = QCResult(False, top[0][0] if top else missing_reason)
            continue
        ff = float(np.median([v.fat_fraction for _, v in vals]))
        _, rep = min(vals, key=lambda iv: abs(iv[1].fat_fraction - ff))
        dist = Counter(v.distribution for _, v in vals).most_common(1)[0][0]
        rim = float(np.median([v.ff_rim for _, v in vals]))
        core = float(np.median([v.ff_core for _, v in vals]))
        rel = float(np.median([v.rel_area for _, v in vals]))
        mm = MuscleMeasure(m, rep.n_pixels, rep.area_mm2, rep.mean_intensity, ff, grade_from_ff(ff), rim, core, rel)
        confs = np.array([getattr(v, "confidence", np.nan) for _, v in vals], float)
        mm.confidence = float(np.nanmedian(confs)) if np.isfinite(confs).any() else float("nan")  # none: _dseg
        mm.gradient = _gradient(vals, z_of)
        if mm.distribution != dist:  # keep the majority over slices
            mm.ff_rim, mm.ff_core = (rim, core) if dist != "diffuse" else (ff, ff)
        measures[m], qc[m] = mm, QCResult(True)


def _finalize(n_slices, scan, reasons, used, measures, qc, warnings, method, contrasts, best, age=None) -> CaseResult:
    n_codes = len({m.code for m, q in qc.items() if q.assessable})
    if n_codes < MIN_DISTINCT_MUSCLES_FOR_SUGGESTION:
        cands, note = [], (f"Only {n_codes} different muscles could be assessed (minimum "
                           f"{MIN_DISTINCT_MUSCLES_FOR_SUGGESTION}): evidence insufficient for a pattern suggestion.")
    else:
        cands, note = rank(measures, qc, age=age, pediatric_if_unknown=PEDIATRIC_COHORT)
    if age is not None:
        method["patient_age_years"] = round(age, 1)
    elif PEDIATRIC_COHORT:
        method["patient_age_years"] = "unknown: paediatric key contrasts assumed"
    warnings = sorted(set(warnings))
    report = build_report(measures, qc, used[len(used) // 2] if used else 0, method, warnings, cands, note)
    out = CaseResult(n_slices, scan, dict(reasons), used, measures, qc, cands, note, report, warnings,
                     [] if cands else score_all(measures, qc, age, PEDIATRIC_COHORT))
    out.best = best
    out.age_known = age is not None
    out.fat_muscle_contrast = float(np.median(contrasts)) if contrasts else float("nan")
    ffs_all = [me.fat_fraction for me in measures.values()]
    out.ff_spread = float(np.ptp(ffs_all)) if len(ffs_all) > 1 else float("nan")
    out.ff_median = float(np.median(ffs_all)) if ffs_all else float("nan")
    return out


def choose_series(series: dict, segmenter, codes=None, cache: _SegCache | None = None, vols: dict | None = None,
                  region: str = "thigh"):
    """Pick the series that best shows a region: quick segmentation of a few
    slices of each candidate; most muscles of the region wins, then (thigh)
    femur hits, then header score. Returns (info, volume, summary)."""
    from muscledecode.dicomio.series import candidate_series, is_fat_suppressed, load_series

    codes = codes or L.REGIONS[region]
    cache = cache or _SegCache(segmenter)
    vols = {} if vols is None else vols
    cands = candidate_series(series)[:MAX_CANDIDATES]
    if not cands:
        return None, None, []
    results = []
    for info in cands:
        try:
            if id(info) not in vols:
                vols[id(info)] = load_series(info)
            vol = vols[id(info)]
        except Exception:
            results.append((info, None, -1, 0, True)); continue
        n = len(vol.slices)
        best_nv, fem, best_i = 0, 0, None
        for i in np.unique(np.linspace(0, n - 1, min(QUICK_SLICES, n)).round().astype(int)) if n else []:
            lab, _, f = cache.get(vol, int(i))
            nv_i = _visible(lab, codes)
            if nv_i > best_nv or best_i is None:
                best_nv, best_i = max(best_nv, nv_i), int(i)
            fem += f
        fs = is_fat_suppressed(info)
        if best_i is not None and not fs:
            lab, _, _ = cache.get(vol, best_i)
            r_ = _fat_muscle_ratio(vol.slices[best_i].image, lab)
            fs = r_ == r_ and r_ < FAT_MUSCLE_MIN_RATIO
        results.append((info, vol, best_nv, fem if region == "thigh" else 0, fs))
    ok = MIN_REGION_MUSCLES[region]
    # prefer series that show the region AND are not fat-suppressed; then most muscles
    info, vol, nv, fem, _ = max(results, key=lambda r: (r[2] >= ok or r[3] > 0, not r[4], r[2], r[3], r[0].score()))
    summary = [(r[0], r[2], r[3]) for r in results]
    if nv < MIN_REGION_MUSCLES[region] and fem == 0:
        return None, None, summary  # no series shows this region
    return info, vol, summary


def analyse_case(series: dict, segmenter, trace: dict | None = None, age: float | None = None) -> tuple[CaseResult | None, dict]:
    """Like _analyse_case_once, retrying with enlarged images when few muscles are found.
    trace, if given, receives what a viewer needs to show the segmentation (see analyse_regions).

    MuscleMap was trained on adults: the thigh of a small child at the model's
    1 mm grid is too small to be recognised (public test: anatomy shrunk to
    0.45x -> 0 muscles at scale 1, 22 muscles at scale 1.6). Cases that work
    at scale 1 are not touched.
    """
    best = None
    original = getattr(segmenter, "scale", 1.0)
    try:
        for sc in RETRY_SCALES:
            if hasattr(segmenter, "scale"):
                segmenter.scale = sc
            elif sc != 1.0:
                break
            attempt: dict = {}
            res, info = _analyse_case_once(series, segmenter, attempt, age)
            n = sum(q.assessable for q in res.qc.values()) if res else -1
            if best is None or n > best[0]:
                best = (n, res, info, sc, attempt)
            th = (info or {}).get("thigh")
            thigh_failed = bool(th) and not th.get("fat_suppressed") and not th.get("low_contrast") \
                and th.get("assessed", 0) < RETRY_IF_THIGH_BELOW
            # pelvis and leg found but no thigh at all: a scan covering both passes through the thigh,
            # so it was most likely too small to be recognised (small child) -> try the enlargement too
            thigh_failed |= not th and bool((info or {}).get("pelvis")) and bool((info or {}).get("leg"))
            if n >= RETRY_IF_ASSESSED_BELOW and not thigh_failed:
                break
    finally:
        if hasattr(segmenter, "scale"):
            segmenter.scale = original
    n, res, info, sc, attempt = best
    if trace is not None:
        trace.update(attempt)
    if res is not None:
        res.scale = sc
        if sc != 1.0:
            res.report.method["image_enlargement_for_segmentation"] = sc
    return res, info


def _analyse_case_once(series: dict, segmenter, trace: dict | None = None, age: float | None = None) -> tuple[CaseResult | None, dict]:
    """Thigh, pelvis and lower leg, each from the DICOM series that shows it best."""
    cache, vols = _SegCache(segmenter), {}

    def pick(region, codes):
        info, vol, _ = choose_series(series, segmenter, codes, cache, vols, region=region)
        return (None, None) if info is None else (info.description, vol)

    return analyse_regions(pick, cache, type(segmenter).__name__, trace, age)


def analyse_regions(pick, cache: _SegCache, segmentation: str, trace: dict | None = None,
                    age: float | None = None) -> tuple[CaseResult | None, dict]:
    """The analysis of one case, whatever the source of images and segmentations (DICOM segmented
    here, or mm_segment results read from disk: muscledecode/dseg.py). age in years, when known:
    pattern profiles with a paediatric variant use it (see knowledge/classifier.py).

    pick(region, codes) -> (series description, Volume) of the series that shows the region best,
    or (None, None). For each region: slice choice, fat measures, quality checks (fat suppression,
    low fat/muscle contrast, second opinion when cache.seg.second is set), median over slices.
    trace, if given, receives {"cache": cache, "volumes": {region: Volume}}: every segmented slice
    is in cache.store, for viewers (nothing is written anywhere)."""
    warnings = []
    if trace is not None:
        trace.update(cache=cache, volumes={})
    measures, qc, reasons, contrasts, used = {}, {}, Counter(), [], []
    regions_info, scan, best, n_slices = {}, [], None, 0
    for r, codes in L.REGIONS.items():
        desc, vol = pick(r, codes)
        if vol is None:
            regions_info[r] = None
            continue
        if trace is not None:
            trace["volumes"][r] = vol
        p = _region_pass(vol, cache, codes, warnings)
        if p["fat_suppressed"]:
            # fat is dark on STIR/TIRM: grading it as T1 would invert the result
            for m in L.ALL_MUSCLES:
                if m.code in codes:
                    qc[m] = QCResult(False, "only a fat-suppressed series shows this region: fat cannot be graded")
            regions_info[r] = {"series": desc, "slices": 0, "assessed": 0, "fat_suppressed": True}
            continue
        contrast = float(np.median(p["contrasts"])) if p["contrasts"] else float("nan")
        if contrast == contrast and contrast < MIN_GRADING_CONTRAST:
            why = (f"fat/muscle contrast too low for reliable T1 grading ({contrast:.2f} < {MIN_GRADING_CONTRAST}; "
                   "young child, coil edge or partial volume)")
            for m in L.ALL_MUSCLES:
                if m.code in codes:
                    qc[m] = QCResult(False, why)
            warnings.append(f"{r}: {why}: region not graded.")
            regions_info[r] = {"series": desc, "slices": 0, "assessed": 0, "low_contrast": True}
            continue
        _aggregate(p["ffs"], codes, measures, qc, f"not reliably segmented ({r})",
                   z_of=lambda i, v=vol: v.slices[i].position_z, mreasons=p["mreasons"])
        reasons.update(p["reasons"]); contrasts += p["contrasts"]
        used += [c[0] for c in p["chosen"]]
        regions_info[r] = {"series": desc, "slices": len(p["chosen"]), "used": [c[0] for c in p["chosen"]],
                           "assessed": sum(1 for m in p["ffs"]), "best": p["best"], "scan": p["scan"]}
        if r == "thigh":
            scan, best, n_slices = p["scan"], p["best"], len(vol.slices)
    if not any(regions_info.values()):
        return None, regions_info
    for m in L.ALL_MUSCLES:
        qc.setdefault(m, QCResult(False, f"{L.REGION[m.code]} not covered by any series"))
    method = {"segmentation": segmentation, "regions": {k: v for k, v in regions_info.items() if v},
              "aggregation": "median fat fraction over the slices that best show each region"}
    res = _finalize(n_slices, scan, reasons, used, measures, qc, warnings, method, contrasts, best, age)
    res.level_fixes = dict(cache.level_fixes)
    return res, regions_info


CONTROL_FOLDERS = {"HEALTHY", "CONTROL", "CONTROLS", "NORMAL", "SANO", "SANOS", "SANS", "SA"}


@dataclass
class CaseInput:
    """One case to analyse, from whatever source (DICOM here, mm_segment results in dseg.py)."""
    disease: str  # name of its top folder, upper case (the diagnosis, or a healthy-control folder)
    k: int  # number of the case within that folder
    n_series: int
    analyse: Callable  # analyse(wrap=None) -> (CaseResult | None, regions_info); wrap(segmenter) for TTA
    tta: bool = True  # False: the segmentation is fixed (read from disk), it cannot be re-run rotated


def wanted(folder: str, only: str | None) -> bool:
    """--only: comma-separated folder names, case ignored."""
    return not only or folder.upper() in {x.strip().upper() for x in only.split(",")}


def study_age_years(series: dict) -> float | None:
    """DICOM PatientAge ("12Y", "420D", ...) of the study -> age in years, or None."""
    for info in series.values():
        m = re.fullmatch(r"(\d+(?:\.\d+)?)([DWMY])", (getattr(info, "patient_age", "") or "").strip())
        if m:
            n = float(m.group(1))
            return {"D": n / 365.25, "W": n / 52.17, "M": n / 12, "Y": n}[m.group(2)]
    return None


def dicom_cases(root: str | Path, segmenter, only: str | None = None) -> tuple[list[str], list[CaseInput]]:
    """root/<disease>/... : every DICOM study below a top folder is one case (headers read only)."""
    from muscledecode.dicomio.series import scan

    folders, cases = [], []
    for sub in sorted(Path(root).iterdir()):
        if not sub.is_dir() or not wanted(sub.name, only):
            continue
        folders.append(sub.name.upper())
        for k, (_, series) in enumerate(sorted(scan(sub).items()), 1):
            age = study_age_years(series)
            cases.append(CaseInput(sub.name.upper(), k, len(series),
                                   lambda wrap=None, s=series, a=age: analyse_case(s, wrap(segmenter) if wrap else segmenter, age=a)))
    return folders, cases


def evaluate_folder(root: str | Path | None, segmenter, show_cases: bool = True, log=print, explain: str | None = None,
                    only: str | None = None, source: tuple | None = None) -> dict:
    """root/<disease>/... : every study below a disease folder is one case.
    A folder named healthy/control/sano/sans holds healthy children: there the right answer is no suggestion.
    source: (folders, cases) from dicom_cases (default, on root) or dseg.dseg_cases."""
    folders, cases = source if source is not None else dicom_cases(root, segmenter, only)
    known = set(load_patterns())
    D = sorted(known)
    cm = np.zeros((len(D), len(D) + 1), int)  # last column: no suggestion
    rows = []
    controls = []  # (suggestion given?, abstained for too few muscles?, gate note) for healthy children
    skipped = Counter()
    usable = {f for f in folders if f in known or f in CONTROL_FOLDERS}
    skipped["folder not in knowledge base"] += len(set(folders) - usable)
    skipped["disease folder without images"] += len(usable - {c.disease for c in cases})
    skipped = Counter({k: v for k, v in skipped.items() if v})
    for case in cases:
        dx, k = case.disease, case.k
        if dx not in usable:
            continue
        try:
            res, regions_info = case.analyse()
            if res is None:
                reason = "no thigh, pelvis or leg series found"
                skipped[reason] += 1
                if show_cases:
                    log(f"[{dx} case {k}] skipped: {reason}")
                continue
        except Exception as e:  # report and continue with the next case
            skipped[f"error: {type(e).__name__}: {str(e)[:80]}"] += 1
            if show_cases:
                log(f"[{dx} case {k}] skipped: {type(e).__name__}: {str(e)[:120]}")
            continue
        res.regions_info = regions_info
        top = [c.disease for c in res.candidates[:3]]
        if dx in CONTROL_FOLDERS:
            too_few = (res.note or "").startswith("Only ")
            controls.append((bool(top), too_few))
        else:
            rows.append((dx, top, res))
            cm[D.index(dx), D.index(top[0]) if top else len(D)] += 1
        if show_cases:
            g = {f"{m.code}{m.side}": me.grade for m, me in res.measures.items()}
            n_ok = sum(q.assessable for q in res.qc.values())
            reg = ", ".join(f"{r} {v['assessed']}/{2 * len(L.REGIONS[r])}" if v else f"{r} -"
                            for r, v in regions_info.items())
            log(f"[{dx} case {k}] muscles assessed {n_ok} ({reg}) -> " + (", ".join(f"{c.disease} {c.score:+.2f}" for c in res.candidates[:3])
                                                     or (res.note or "no suggestion")))
            if res.tentative:
                log("    tentative (low evidence): " + ", ".join(f"{c.disease} {c.score:+.2f}" for c in res.tentative[:3]))
            if res.warnings:
                log("    WARNING: " + "; ".join(res.warnings))
            if explain:
                from muscledecode.report.narrative import as_text, narrative

                log(as_text(narrative(res.report, explain), with_refs=False))
    n = len(rows)
    q = [r for _, _, r in rows]

    def dist(vals, fmt="{:.2f}"):
        v = [x for x in vals if x == x]
        return (fmt.format(np.median(v)) + " [" + fmt.format(min(v)) + " - " + fmt.format(max(v)) + "]") if v else "-"

    quality = [
        "quality indicators across analysed cases, median [min - max]:",
        f"  muscles assessed (all regions):   {dist([sum(x.assessable for x in r.qc.values()) for r in q], '{:.0f}')}",
        *[f"  {rg + ' muscles assessed':32s}  "
          f"{dist([sum(1 for m, x in r.qc.items() if x.assessable and L.REGION[m.code] == rg) for r in q], '{:.0f}')}"
          f"  (of {2 * len(L.REGIONS[rg])}; region found in {sum(1 for r in q if getattr(r, 'regions_info', {}).get(rg))} cases)"
          for rg in L.REGIONS],
        f"  fat/muscle signal ratio:          {dist([getattr(r, 'fat_muscle_contrast', float('nan')) for r in q])}",
        f"  median muscle fat fraction:       {dist([getattr(r, 'ff_median', float('nan')) for r in q])}",
        f"  spread of fat fraction (max-min): {dist([getattr(r, 'ff_spread', float('nan')) for r in q])}",
        f"  cases segmented with image enlargement (small children): "
        f"{sum(1 for r in q if getattr(r, 'scale', 1.0) != 1.0)} (x1.6: {sum(1 for r in q if getattr(r, 'scale', 1.0) == 1.6)}, "
        f"x2.2: {sum(1 for r in q if getattr(r, 'scale', 1.0) == 2.2)})",
        f"  age read from the DICOM headers in {sum(getattr(r, 'age_known', False) for r in q)} of {len(q)} cases"
        f" (otherwise paediatric keys assumed: {PEDIATRIC_COHORT})",
        f"  cases with a fat-suppression warning: {sum(any('fat-suppressed' in w for w in r.warnings) for r in q)}",
        *[f"  {rg} excluded as fat-suppressed in {sum(1 for r in q if (getattr(r, 'regions_info', {}).get(rg) or {}).get('fat_suppressed'))} cases"
          f", for low fat/muscle contrast in {sum(1 for r in q if (getattr(r, 'regions_info', {}).get(rg) or {}).get('low_contrast'))}"
          for rg in L.REGIONS],
    ]
    t1 = np.mean([t[:1] == [d] for d, t, _ in rows]) if n else float("nan")
    t3 = np.mean([d in t for d, t, _ in rows]) if n else float("nan")
    answered = [(d, t) for d, t, _ in rows if t]
    abstained = [r for _, t, r in rows if not t]
    why = Counter("too few muscles assessed" if (r.note or "").startswith("Only ") else "within the healthy range"
                  if "healthy range" in (r.note or "") or "clearly affected" in (r.note or "") else "other"
                  for r in abstained)
    # every case through the predictor: the abstentions replaced by their tentative ranking
    allr = [(d, t or [c.disease for c in r.tentative[:3]]) for d, t, r in rows]
    f1 = np.mean([t[:1] == [d] for d, t in allr]) if n else float("nan")
    f3 = np.mean([d in t for d, t in allr]) if n else float("nan")
    ab = [(d, [c.disease for c in r.tentative[:3]]) for d, t, r in rows if not t]
    a1 = np.mean([t[:1] == [d] for d, t in answered]) if answered else float("nan")
    a3 = np.mean([d in t for d, t in answered]) if answered else float("nan")
    lines = ["", "== Aggregate results (shareable) ==",
             f"cases analysed: {n}   skipped: {dict(skipped) or 0}", *quality,
             f"top-1: {t1:.0%}   top-3: {t3:.0%}   (over all analysed cases; abstentions count as errors)" if n
             else "no case analysed",
             f"coverage: suggestion given in {len(answered)}/{n} cases; on those: top-1 {a1:.0%}, top-3 {a3:.0%}"
             if n else "",
             f"abstentions: {len(abstained)}" + (f" ({', '.join(f'{v} {k}' for k, v in sorted(why.items()))})" if why else ""),
             f"every case through the predictor (abstentions replaced by their tentative, low-evidence ranking): "
             f"top-1 {f1:.0%}, top-3 {f3:.0%}" + (f"; on the {len(ab)} abstentions alone: "
             f"top-1 {np.mean([t[:1] == [d] for d, t in ab]):.0%}, top-3 {np.mean([d in t for d, t in ab]):.0%}" if len(ab) >= MIN_CASES_PER_ROW else "")
             if n else "",
             "confusion (rows = folder, columns = first suggestion; '-' = none):",
             "        " + " ".join(f"{d[:5]:>5}" for d in D) + "     -"]
    small = [d for i, d in enumerate(D) if 0 < cm[i].sum() < MIN_CASES_PER_ROW]
    for i, d in enumerate(D):
        if cm[i].sum() >= MIN_CASES_PER_ROW:
            lines.append(f"{d:7} " + " ".join(f"{v:5d}" for v in cm[i]))
    if small:
        lines.append(f"(rows hidden for {len(small)} disease(s) with fewer than {MIN_CASES_PER_ROW} cases: "
                     "a row would describe individual patients)")
    if controls:
        fp = sum(g for g, _ in controls)
        few = sum(f for g, f in controls if not g)
        lines += [f"healthy children (control folder): {len(controls)}; no disease suggested in "
                  f"{len(controls) - fp}/{len(controls)} (correct), a disease suggested in {fp} (false positive)",
                  f"  of the 'no suggestion': {few} only because too few muscles could be assessed (not a real test), "
                  f"{len(controls) - fp - few} after a full assessment"]
    log("\n".join(lines))
    return {"n": n, "top1": t1, "top3": t3, "confusion": cm.tolist(), "labels": D,
            "controls": len(controls), "controls_false_positive": sum(g for g, _ in controls),
            "top1_all": f1, "top3_all": f3, "abstained": len(abstained)}


TABLE_A_COLUMNS = ["case_id", "muscle", "side", "ff", "grade", "distribution", "csa_mm2", "csa_rel", "asym_ff",
                   "asym_csa", "ff_rel", "rank", "status", "confidence"]  # TABLA_A.md
TABLE_A_EXTRA = ["region", "volume", "gradient", "ff_sd_tta"]


def table_a_rows(res, case_id: str, tta_sd: dict | None = None) -> list[dict]:
    """One row per muscle and side, columns of TABLA_A.md (blind: no diagnosis) + extras.
    ff_rel and rank are computed within the patient (rank 1 = most affected muscle)."""
    med, rank = {}, {}
    for region in L.REGIONS:  # within the patient AND the region (each region may come from another series)
        ms = [m for m in res.measures if L.REGION[m.code] == region]
        if ms:
            med[region] = float(np.median([res.measures[m].fat_fraction for m in ms]))
            for i, m in enumerate(sorted(ms, key=lambda m: -res.measures[m].fat_fraction)):
                rank[m] = i + 1
    rows = []
    for m in L.ALL_MUSCLES:
        me, q = res.measures.get(m), res.qc.get(m)
        other = res.measures.get(L.MuscleId(m.code, "L" if m.side == "R" else "R"))
        sign = 1 if m.side == "R" else -1  # asymmetry always as right - left
        row = {"case_id": case_id, "muscle": m.code, "side": m.side, "region": L.REGION[m.code]}
        if me is None:
            row.update({c: None for c in TABLE_A_COLUMNS[3:] + TABLE_A_EXTRA if c not in row})
            row["status"] = _status_code(q.reason if q else None)
            rows.append(row)
            continue
        conf = getattr(me, "confidence", float("nan"))
        row.update({
            "ff": round(me.fat_fraction, 3), "grade": me.grade, "distribution": me.distribution,
            "csa_mm2": round(me.area_mm2, 1), "csa_rel": round(me.rel_area, 3),
            "asym_ff": None if other is None else round(sign * (me.fat_fraction - other.fat_fraction), 3),
            "asym_csa": None if other is None else round(
                sign * (me.area_mm2 - other.area_mm2) / max((me.area_mm2 + other.area_mm2) / 2, 1e-6), 3),
            "ff_rel": round(me.fat_fraction - med[L.REGION[m.code]], 3), "rank": rank[m], "status": "ok",
            "confidence": None if conf != conf else round(conf, 2),
            "volume": me.volume, "gradient": me.gradient,
            "ff_sd_tta": None if not tta_sd or m not in tta_sd else round(tta_sd[m], 3),
        })
        rows.append(row)
    return rows


def table_a(res, case_id: str = "C000", tta_sd: dict | None = None) -> str:
    """Text table (screen only: patient-level data)."""
    cols = TABLE_A_COLUMNS + TABLE_A_EXTRA
    signed = {"asym_ff", "asym_csa", "ff_rel"}

    def fmt(c, v):
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:+.3f}" if c in signed else (f"{v:.1f}" if c == "csa_mm2" else f"{v:.3f}")
        return str(v)

    lines = [" | ".join(cols)]
    for r in table_a_rows(res, case_id, tta_sd):
        lines.append(" | ".join(fmt(c, r.get(c)) for c in cols))
    return "\n".join(lines)

def case_json(res, info, k: int, tta_sd: dict | None = None,
              pipeline: str = "musclemap_wholebody_in_memory") -> dict:
    """Per-case features in the team's agreed schema (blind: no diagnosis). Screen only."""
    muscles = [r for r in table_a_rows(res, f"C{k:03d}", tta_sd) if r["status"] == "ok"]
    rep = res.report
    aff = sorted({x["muscle"] for x in muscles if x["grade"] >= 2})
    pres = sorted({x["muscle"] for x in muscles if x["grade"] == 0})
    return {
        "case_id": f"C{k:03d}", "pipeline": pipeline,
        "scale": getattr(res, "scale", 1.0),
        "coverage": {r: bool(v) and not v.get("fat_suppressed") and not v.get("low_contrast") for r, v in info.items()},
        "muscles": muscles,
        "pattern": {"affected": aff, "preserved": pres,
                    "symmetry": "asymmetric" if any("Asymmetry" in x.text for x in rep.sentences) else "symmetric"},
        "match_status": "suggestion" if res.candidates else "abstained",
        "suggestions": [{"pattern": c.disease, "score": round(c.score, 3),
                         "for": [x.text for x in c.supporting][:4], "against": [x.text for x in c.against][:3]}
                        for c in res.candidates[:3]],
        "tentative": [{"pattern": c.disease, "score": round(c.score, 3)} for c in res.tentative[:3]],
        "note": res.note, "warnings": res.warnings,
        "limits": ["T1 pseudo fat fraction (not Dixon)", "references from adults", "no paediatric validation"],
    }


PATTERN_SPACE = Path(__file__).with_name("knowledge") / "pattern_space.json"


def pattern_space_position(res):
    """Project a case (bilateral Mercuri grades) into the public PCA pattern space.
    Returns (xy, {pattern: distance}) or None if the model file is absent."""
    import json

    if not PATTERN_SPACE.is_file() or not res.measures:
        return None
    with open(PATTERN_SPACE, "rb") as f:
        mdl = json.load(f)
    g: dict[str, list] = {}
    for m, me in res.measures.items():
        g.setdefault(m.code, []).append(me.grade)
    vals = [float(np.mean(v)) for v in g.values()]
    fill = float(np.median(vals))
    v = np.array([float(np.mean(g[c])) if c in g else fill for c in mdl["codes"]])
    v = (v - v.mean()) / (v.std() + 0.5)
    xy = (v - np.array(mdl["mean"])) @ np.array(mdl["components"]).T
    dist = {k: float(np.hypot(*(xy - np.array(c)))) for k, c in mdl["prototypes"].items()}
    return xy, dict(sorted(dist.items(), key=lambda kv: kv[1])), mdl


def _show_pca(pos, title: str) -> None:
    import matplotlib.pyplot as plt

    xy, dist, mdl = pos
    fig, ax = plt.subplots(figsize=(10, 7))
    for name, (x, y) in mdl["public_centroids"].items():
        ax.scatter([x], [y], s=60, color="lightgray", edgecolor="gray")
        ax.annotate(name, (x, y), xytext=(4, -10), textcoords="offset points", fontsize=8, color="gray")
    for k, (x, y) in mdl["prototypes"].items():
        ax.scatter([x], [y], s=180, marker="*", color="black")
        ax.annotate(k, (x, y), xytext=(5, 5), textcoords="offset points", fontsize=11, fontweight="bold")
    ax.scatter([xy[0]], [xy[1]], s=250, marker="X", color="red")
    ax.annotate("this case", (xy[0], xy[1]), xytext=(6, 6), textcoords="offset points", color="red", fontsize=11)
    ax.set_title(title + "\n(stars: literature prototypes; grey: public disease centroids) - not saved")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def diagnose_folder(root: str | Path | None, segmenter, show: bool = False, log=print, only: str | None = None,
                    table: bool = False, as_json: bool = False, tta: bool = False, pca: bool = False,
                    blind: bool = False, source: tuple | None = None,
                    pipeline: str = "musclemap_wholebody_in_memory") -> None:
    """Table A and technical description of each case, with exactly the analysis used by evaluate
    (series per region, enlargement for small children). No identifiers, no pixels.

    Each case gets an id C001, C002... (the case_id of Table A). blind: random order and the
    diagnosis only in a key printed at the very end.
    source: (folders, cases) from dicom_cases (default, on root) or dseg.dseg_cases.
    pipeline: value of the JSON "pipeline" field (DICOM in memory or mm_segment results).
    show=True opens one window per region with the slice that shows it best and
    its segmentation (contours, muscle codes, grades). Nothing is written to disk.
    """
    import random

    _, cases = source if source is not None else dicom_cases(root, segmenter, only)
    cases = list(cases)
    if blind:  # hide the diagnosis: random order, anonymous case ids, key printed at the very end
        random.Random().shuffle(cases)
    key = []
    for n_case, case in enumerate(cases, 1):
        cid = f"C{n_case:03d}"
        name = cid if blind else f"{cid} = {case.disease} case {case.k}"
        key.append((cid, f"{case.disease} case {case.k}"))
        log(f"\n[{name}] {case.n_series} series in study")
        res, info = case.analyse()
        if res is None:
            log("    no thigh, pelvis or leg series found")
            continue
        log(f"    segmentation scale: x{getattr(res, 'scale', 1.0)}"
            + ("  (image enlarged: small child)" if getattr(res, "scale", 1.0) != 1.0 else ""))
        for what, k in sorted(getattr(res, "level_fixes", {}).items()):
            log(f"    limb level by bone (femur vs tibia + fibula): {what} in {k} slices")
        for r, v in info.items():
            if not v:
                log(f"    {r:6}: not found in any series")
            elif v.get("fat_suppressed"):
                log(f"    {r:6}: only fat-suppressed series ('{v['series'][:28]}'): not graded")
            elif v.get("low_contrast"):
                log(f"    {r:6}: series '{v['series'][:28]}': fat/muscle contrast too low, not graded")
            else:
                prof = " ".join(f"{int(round(pos * 100))}%:{nv}" for pos, nv, _ in v["scan"])
                log(f"    {r:6}: series '{v['series'][:28]}', {v['slices']} slices used, "
                    f"{v['assessed']} muscles assessed; muscles visible by position: {prof}")
        for w in res.warnings:
            log(f"    WARNING: {w}")
        log(f"    -> {', '.join(f'{c.disease} {c.score:+.2f}' for c in res.candidates[:3]) or res.note}")
        if res.tentative:
            log(f"    tentative ranking (low evidence, not a suggestion): "
                f"{', '.join(f'{c.disease} {c.score:+.2f}' for c in res.tentative[:3])}")
        tta_sd = None
        if tta and not case.tta:
            log("    TTA not available: the segmentation was read from disk, it cannot be re-run")
        elif tta:  # stability of each muscle's fat fraction under small rotations
            runs = [res] + [case.analyse(lambda sg, a=a: _RotatedSegmenter(sg, a))[0] for a in TTA_ANGLES]
            tta_sd = {}
            for m in res.measures:
                v = [r.measures[m].fat_fraction for r in runs if r is not None and m in r.measures]
                if len(v) > 1:
                    tta_sd[m] = float(np.std(v))
            if tta_sd:
                log(f"    TTA (rotations {TTA_ANGLES}): fat fraction SD per muscle, median "
                    f"{np.median(list(tta_sd.values())):.3f}, max {max(tta_sd.values()):.3f}")
        if pca:
            pos = pattern_space_position(res)
            if pos:
                log("    pattern space (PCA, public expert grades): nearest literature prototypes "
                    + ", ".join(f"{dis} {d:.2f}" for dis, d in list(pos[1].items())[:4]))
                if show:
                    _show_pca(pos, f"{name} - position in the muscle-pattern space")
        if table:
            log(table_a(res, cid, tta_sd))
        if as_json:
            import json

            log(json.dumps(case_json(res, info, n_case, tta_sd, pipeline=pipeline), indent=1))
        if show:
            for r, v in info.items():
                if v and v.get("best") is not None:
                    _show(res, v["best"], f"{name} - {r} - slice {v['best'][0]}")
    if not cases:
        log("No case found (expected <folder>/<disease>/<case>/... with images).")
    if blind:
        _print_key(key, log)


def _print_key(key, log) -> None:
    log("\n" + "=" * 20 + " KEY (look only after writing down your blind assessment) " + "=" * 20)
    for a, b in key:
        log(f"   {a} = {b}")


def _show(res, best, title: str) -> None:
    import io
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    from muscledecode.app.render import overlay_png

    i, sl, labels, conf, _ = best
    png = overlay_png(sl.image, SimpleNamespace(labels=labels, report=res.report), title=title,
                      image_label="T1 axial (case data — do not save or share)")
    img = plt.imread(io.BytesIO(png), format="png")
    fig = plt.figure(figsize=(18, 8))
    plt.imshow(img)
    plt.axis("off")
    fig.canvas.manager.set_window_title(title)
    plt.tight_layout()
    plt.show()  # blocks until the window is closed; nothing is written
    plt.close(fig)
