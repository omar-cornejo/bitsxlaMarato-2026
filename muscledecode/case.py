"""Analyse a whole series (several axial slices) and evaluate a folder of cases.

Per slice: segmentation -> fat measures -> QC. The mid-thigh slices are the
ones where most of the 13 muscles are visible on both sides; per muscle the
median fat fraction over those slices gives the case-level grade. The
pattern matcher then runs on the case-level grades.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from muscledecode import labels as L
from muscledecode.grade import fat
from muscledecode.grade.fat import MuscleMeasure, grade_from_ff
from muscledecode.knowledge.classifier import rank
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
FAT_MUSCLE_MIN_RATIO = 1.3  # on T1, subcutaneous fat is much brighter than muscle
MIN_THIGH_MUSCLES = 4  # quick scan: below this and no femur -> the series is not a thigh
MIN_ASSESSED_FOR_SUGGESTION = 8  # fewer assessed muscles -> no pattern suggestion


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


def _n_visible(labels: np.ndarray, side: str) -> int:
    ids = {m.label for m in L.ALL_MUSCLES if m.side == side}
    return len(ids & set(np.unique(labels).tolist()))


def analyse_volume(vol, segmenter) -> CaseResult:
    per_slice = []
    warnings = []
    n = len(vol.slices)
    done: dict[int, tuple] = {}
    femur: dict[int, bool] = {}

    def run(i: int):
        if i in done or not 0 <= i < n:
            return
        sl = vol.slices[i]
        if rules.burned_in_text_suspect(sl.image, sl.burned_in_annotation):
            warnings.append("Possible text burned into an image: stop and inform the mentors.")
        labels, conf = segmenter.predict(sl.image, sl.spacing, vol.iop)
        # muscles visible in total (works with one leg out of the field of view)
        done[i] = (i, sl, labels, conf, _n_visible(labels, "R") + _n_visible(labels, "L"))
        femur[i] = getattr(segmenter, "last_femur_px", 0) > FEMUR_MIN_PX

    # coarse scan of the whole series, then refine around the best position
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
    self_scan = [(i / max(n - 1, 1), p[4], femur.get(i, False)) for i, p in sorted(done.items())]
    if not per_slice:
        return CaseResult(0, [], {}, [], {}, {}, [], "No image slices.", None, warnings)
    best = max(p[4] for p in per_slice)
    chosen = [p for p in per_slice if p[4] >= max(SELECT_FRACTION * best, 1)]
    ffs: dict[L.MuscleId, list] = {}
    reasons: Counter = Counter()
    contrasts = []
    for i, sl, labels, conf, _ in chosen:
        refs: dict = {}
        ms = fat.measure(sl.image, labels, sl.spacing, refs_out=refs)
        contrasts += [f_ / max(m_, 1e-6) for m_, f_ in refs.values()]
        for m in L.ALL_MUSCLES:
            q = rules.check_muscle(m, sl.image, labels, sl.spacing, conf)
            if q.assessable and m in ms:
                ffs.setdefault(m, []).append((i, ms[m]))
            elif q.reason != "muscle not identified in this slice":
                reasons[(q.reason or "no measurement").split(" (")[0]] += 1
    measures, qc = {}, {}
    for m in L.ALL_MUSCLES:
        vals = ffs.get(m, [])
        if not vals:
            qc[m] = QCResult(False, "not reliably segmented in the mid-thigh slices")
            continue
        ff = float(np.median([v.fat_fraction for _, v in vals]))
        i_med, rep = min(vals, key=lambda iv: abs(iv[1].fat_fraction - ff))
        dist = Counter(v.distribution for _, v in vals).most_common(1)[0][0]
        rim = float(np.median([v.ff_rim for _, v in vals]))
        core = float(np.median([v.ff_core for _, v in vals]))
        mm = MuscleMeasure(m, rep.n_pixels, rep.area_mm2, rep.mean_intensity, ff, grade_from_ff(ff), rim, core)
        if mm.distribution != dist:  # keep the majority over slices
            mm.ff_rim, mm.ff_core = (rim, core) if dist != "diffuse" else (ff, ff)
        measures[m], qc[m] = mm, QCResult(True)
    if chosen:
        _, bsl, blab, _, _ = max(chosen, key=lambda p: p[4])
        mus = bsl.image[(blab > 0)]
        body = bsl.image > np.percentile(bsl.image, 50)
        other = bsl.image[body & (blab == 0)]
        if mus.size > 100 and other.size > 100:
            ratio = np.percentile(other, 90) / max(np.median(mus), 1e-6)
            if ratio < FAT_MUSCLE_MIN_RATIO:
                warnings.append(f"Fat is not brighter than muscle (ratio {ratio:.2f}): probably a fat-suppressed "
                                "sequence (STIR/TIRM); T1-based fat grading is not reliable for this case.")
    n_assessed = sum(q.assessable for q in qc.values())
    if n_assessed < MIN_ASSESSED_FOR_SUGGESTION:
        cands, note = [], (f"Only {n_assessed} muscles could be assessed (minimum {MIN_ASSESSED_FOR_SUGGESTION}): "
                           "no pattern suggestion.")
    else:
        cands, note = rank(measures, qc)
    used = [p[0] for p in chosen]
    method = {"segmentation": type(segmenter).__name__, "slices_used": used,
              "aggregation": "median fat fraction over mid-thigh slices"}
    report = build_report(measures, qc, used[len(used) // 2] if used else 0, method,
                          sorted(set(warnings)), cands, note)
    best_slice = max(chosen, key=lambda p: p[4]) if chosen else None
    out = CaseResult(len(vol.slices), self_scan, dict(reasons), used, measures, qc, cands, note, report,
                     sorted(set(warnings)))
    out.best = best_slice
    out.fat_muscle_contrast = float(np.median(contrasts)) if contrasts else float("nan")
    ffs_all = [me.fat_fraction for me in measures.values()]
    out.ff_spread = float(np.ptp(ffs_all)) if len(ffs_all) > 1 else float("nan")
    out.ff_median = float(np.median(ffs_all)) if ffs_all else float("nan")
    return out


def choose_series(series: dict, segmenter):
    """Pick the series that shows the thigh: quick segmentation of a few slices
    of each candidate; most muscles wins, then femur hits, then header score.
    Returns (info, volume, summary) where summary lists each candidate's result."""
    from muscledecode.dicomio.series import candidate_series, load_series

    cands = candidate_series(series)[:MAX_CANDIDATES]
    if not cands:
        return None, None, []
    if len(cands) == 1:
        return cands[0], load_series(cands[0]), [(cands[0], None, None)]
    results = []
    for info in cands:
        try:
            vol = load_series(info)
        except Exception:
            results.append((info, None, -1, 0)); continue
        n = len(vol.slices)
        best_nv, fem = 0, 0
        for i in np.unique(np.linspace(0, n - 1, min(QUICK_SLICES, n)).round().astype(int)) if n else []:
            lab, _ = segmenter.predict(vol.slices[i].image, vol.slices[i].spacing, vol.iop)
            best_nv = max(best_nv, _n_visible(lab, "R") + _n_visible(lab, "L"))
            fem += getattr(segmenter, "last_femur_px", 0) > FEMUR_MIN_PX
        results.append((info, vol, best_nv, fem))
    info, vol, nv, fem = max(results, key=lambda r: (r[2], r[3], r[0].score()))
    summary = [(r[0], r[2], r[3]) for r in results]
    if nv < MIN_THIGH_MUSCLES and fem == 0:
        return None, None, summary  # no series shows the thigh
    return info, vol, summary


def evaluate_folder(root: str | Path, segmenter, show_cases: bool = True, log=print) -> dict:
    """root/<disease>/... : every study below a disease folder is one case."""
    from muscledecode.dicomio.series import scan

    known = set(load_patterns())
    D = sorted(known)
    cm = np.zeros((len(D), len(D) + 1), int)  # last column: no suggestion
    rows = []
    skipped = Counter()
    for sub in sorted(Path(root).iterdir()):
        if not sub.is_dir():
            continue
        dx = sub.name.upper()
        if dx not in known:
            skipped[f"folder not in knowledge base"] += 1
            continue
        studies = scan(sub)
        if not studies:
            skipped["disease folder without DICOM"] += 1
        for k, (st, series) in enumerate(sorted(studies.items()), 1):
            try:
                info, vol, summary = choose_series(series, segmenter)
                if info is None:
                    reason = "no thigh series found" if summary else "no usable axial MR series"
                    skipped[reason] += 1
                    if show_cases:
                        log(f"[{dx} case {k}] skipped: {reason}")
                    continue
                res = analyse_volume(vol, segmenter)
            except Exception as e:  # report and continue with the next case
                skipped[f"error: {type(e).__name__}: {str(e)[:80]}"] += 1
                if show_cases:
                    log(f"[{dx} case {k}] skipped: {type(e).__name__}: {str(e)[:120]}")
                continue
            if vol.errors and show_cases:
                log(f"[{dx} case {k}] note: {sum(vol.errors.values())} slice(s) could not be decoded {vol.errors}")
            top = [c.disease for c in res.candidates[:3]]
            if not top:
                skipped["too few muscles assessed"] += 1
            rows.append((dx, top, res))
            cm[D.index(dx), D.index(top[0]) if top else len(D)] += 1
            if show_cases:
                g = {f"{m.code}{m.side}": me.grade for m, me in res.measures.items()}
                n_ok = sum(q.assessable for q in res.qc.values())
                log(f"[{dx} case {k}] slices used {len(res.used_slices)}/{res.n_slices}, "
                    f"muscles assessed {n_ok}/26 -> " + (", ".join(f"{c.disease} {c.score:+.2f}" for c in res.candidates[:3])
                                                         or (res.note or "no suggestion")))
                if res.warnings:
                    log("    WARNING: " + "; ".join(res.warnings))
    n = len(rows)
    q = [r for _, _, r in rows]

    def dist(vals, fmt="{:.2f}"):
        v = [x for x in vals if x == x]
        return (fmt.format(np.median(v)) + " [" + fmt.format(min(v)) + " - " + fmt.format(max(v)) + "]") if v else "-"

    quality = [
        "quality indicators across analysed cases, median [min - max]:",
        f"  muscles assessed (of 26):         {dist([sum(x.assessable for x in r.qc.values()) for r in q], '{:.0f}')}",
        f"  fat/muscle signal ratio:          {dist([getattr(r, 'fat_muscle_contrast', float('nan')) for r in q])}",
        f"  median muscle fat fraction:       {dist([getattr(r, 'ff_median', float('nan')) for r in q])}",
        f"  spread of fat fraction (max-min): {dist([getattr(r, 'ff_spread', float('nan')) for r in q])}",
        f"  cases with a fat-suppression warning: {sum(any('fat-suppressed' in w for w in r.warnings) for r in q)}",
    ]
    t1 = np.mean([t[:1] == [d] for d, t, _ in rows]) if n else float("nan")
    t3 = np.mean([d in t for d, t, _ in rows]) if n else float("nan")
    lines = ["", "== Aggregate results (shareable if no disease has only 1-2 cases) ==",
             f"cases analysed: {n}   skipped: {dict(skipped) or 0}", *quality,
             f"top-1: {t1:.0%}   top-3: {t3:.0%}" if n else "no case analysed",
             "confusion (rows = folder, columns = first suggestion; '-' = none):",
             "        " + " ".join(f"{d[:5]:>5}" for d in D) + "     -"]
    for i, d in enumerate(D):
        if cm[i].sum():
            lines.append(f"{d:7} " + " ".join(f"{v:5d}" for v in cm[i]))
    log("\n".join(lines))
    return {"n": n, "top1": t1, "top3": t3, "confusion": cm.tolist(), "labels": D}


def _orientation(iop) -> str:
    n = np.abs(np.cross(np.asarray(iop[:3], float), np.asarray(iop[3:], float)))
    return ("sagittal", "coronal", "axial")[int(np.argmax(n))]


def diagnose_folder(root: str | Path, segmenter, show: bool = False, log=print) -> None:
    """Technical description of each case to debug segmentation (no identifiers, no pixels).

    show=True opens a window per case with the slice that shows most
    muscles and its segmentation (nothing is written to disk).
    """
    from muscledecode.dicomio.series import scan

    for sub in sorted(Path(root).iterdir()):
        if not sub.is_dir():
            continue
        dx = sub.name.upper()
        for k, (_, series) in enumerate(sorted(scan(sub).items()), 1):
            log(f"\n[{dx} case {k}] series in study:")
            try:
                info, vol, summary = choose_series(series, segmenter)
            except Exception as e:
                log(f"    error choosing series: {type(e).__name__}: {str(e)[:100]}")
                continue
            quick = {id(r[0]): r for r in summary}
            for s_ in sorted(series.values(), key=lambda s_: -s_.score()):
                mark = "->" if s_ is info else "  "
                q = quick.get(id(s_))
                qtxt = (f", quick scan: max {q[1]} muscles, femur in {q[2]} slices" if q and q[1] is not None else "")
                log(f"   {mark} '{s_.description[:28]}' {len(s_.files)} files, {'axial' if s_.axial else 'not axial'}, "
                    f"rows {s_.rows}, image type '{s_.image_type[:30]}', score {s_.score():.0f}{qtxt}")
            if info is None or vol is None:
                log("    no usable series")
                continue
            if not vol.slices:
                log("    no decodable slices")
                continue
            zs = [s.position_z for s in vol.slices if s.position_z is not None]
            sh = vol.slices[0].image.shape
            log(f"    chosen: {len(vol.slices)} slices, {_orientation(vol.iop)} "
                f"(IOP {tuple(round(x, 2) for x in vol.iop)}), matrix {sh[0]}x{sh[1]}, "
                f"pixel {vol.slices[0].spacing[0]:.2f} mm, z extent {max(zs) - min(zs) if zs else 0:.0f} mm, "
                f"intensity p1-p99 {np.percentile(vol.slices[len(vol.slices) // 2].image, 1):.0f}-"
                f"{np.percentile(vol.slices[len(vol.slices) // 2].image, 99):.0f}")
            if vol.errors:
                log(f"    undecodable slices: {vol.errors}")
            res = analyse_volume(vol, segmenter)
            prof = " ".join(f"{int(round(pos * 100))}%:{nv}{'f' if fem else ''}" for pos, nv, fem in res.scan)
            log(f"    muscles visible (R+L, max 26) by position; 'f' = femur detected: {prof}")
            for w in res.warnings:
                log(f"    WARNING: {w}")
            n_ok = sum(q.assessable for q in res.qc.values())
            log(f"    slices used {len(res.used_slices)}, muscles assessed {n_ok}/26, "
                f"rejections: {res.qc_reasons or 'none'}")
            if show and getattr(res, "best", None) is not None:
                _show(res, f"{dx} case {k} — slice {res.best[0]}")


def _show(res, title: str) -> None:
    import io
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    from muscledecode.app.render import overlay_png

    i, sl, labels, conf, _ = res.best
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
