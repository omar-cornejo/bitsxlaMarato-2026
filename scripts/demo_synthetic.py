"""Public demo on synthetic phantoms only. Writes figures and reports to synthetic/.

    .venv/bin/python scripts/demo_synthetic.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from muscledecode import labels as L
from muscledecode.app.render import overlay_png
from muscledecode.eval.metrics import audit_report, grade_agreement
from muscledecode.knowledge.patterns import load_patterns
from muscledecode.pipeline import analyse
from muscledecode.segment.base import GivenLabels
from muscledecode.synthetic.phantom import make_phantom

OUT = Path(__file__).resolve().parents[1] / "synthetic"
OUT.mkdir(exist_ok=True)
for old in OUT.glob("demo_*"):
    old.unlink()
DISEASES = list(load_patterns())


def run(ph):
    return analyse(ph.image, ph.spacing, GivenLabels(ph.muscle_labels))


# 1. one figure per disease pattern, plus a cropped field of view
for d in DISEASES + ["crop"]:
    pattern, trunc = ("disease:TTN", 70) if d == "crop" else (f"disease:{d}", 0)
    ph = make_phantom(42, pattern, truncate_px=trunc)
    res = run(ph)
    name = f"demo_{d}"
    title = f"Synthetic phantom with the {pattern.split(':')[1]} literature pattern" + (" — cropped field of view" if trunc else "")
    (OUT / f"{name}.png").write_bytes(overlay_png(ph.image, res, title=title))
    (OUT / f"{name}.json").write_text(json.dumps(res.report.to_dict(), indent=1, default=str))
    top = [s.disease for s in res.report.suggestions]
    print(f"{name:12} suggestions={top}")

# 2. grading and pattern matching over many phantoms (aggregates only)
ref, pred, om, un = [], [], 0, 0
cm = np.zeros((len(DISEASES), len(DISEASES)), int)
top3 = 0
for i, d in enumerate(DISEASES):
    for seed in range(100, 120):
        ph = make_phantom(seed, f"disease:{d}")
        res = run(ph)
        for m in L.ALL_MUSCLES:
            if m in res.measures and res.qc[m].assessable:
                ref.append(ph.grades[m]); pred.append(res.measures[m].grade)
        a = audit_report(res.report, ph.grades); om += a["omitted"]; un += a["unsupported"]
        sugg = [s.disease for s in res.report.suggestions]
        if sugg:
            cm[i, DISEASES.index(sugg[0])] += 1
            top3 += d in sugg
n = cm.sum()
ag = grade_agreement(ref, pred)
summary = {
    "phantoms": int(n), "grading": ag, "omitted_findings": om, "unsupported_findings": un,
    "pattern_top1": float(np.trace(cm) / n), "pattern_top3": float(top3 / n),
    "pattern_confusion": {"labels": DISEASES, "matrix": cm.tolist()},
    "caveat": "phantoms are generated from the same knowledge base the matcher uses: this only checks the pipeline end to end",
}
(OUT / "metrics_synthetic.json").write_text(json.dumps(summary, indent=1))
print(f"\n{n} disease phantoms: grading kappa={ag['kappa_quadratic']:.3f} exact={ag['exact']:.3f} "
      f"within1={ag['within_1']:.3f} | pattern top1={summary['pattern_top1']:.2f} top3={summary['pattern_top3']:.2f} "
      f"| omitted={om} unsupported={un}")
