"""End-to-end analysis of one slice, entirely in memory."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from muscledecode import labels as L
from muscledecode.grade import fat
from muscledecode.knowledge.classifier import rank
from muscledecode.qc import rules
from muscledecode.report.structured import Report, build_report
from muscledecode.segment.base import Segmenter


@dataclass
class Result:
    labels: np.ndarray
    measures: dict
    qc: dict
    report: Report


def analyse(
    image: np.ndarray,
    spacing: tuple[float, float],
    segmenter: Segmenter,
    slice_index: int = 0,
    burned_in_tag: str | None = None,
) -> Result:
    warnings = []
    if rules.burned_in_text_suspect(image, burned_in_tag):
        warnings.append("Possible text burned into the image: stop and inform the mentors.")
    labels, conf = segmenter.predict(image, spacing)
    measures = fat.measure(image, labels, spacing)
    qc = {m: rules.check_muscle(m, image, labels, spacing, conf) for m in L.ALL_MUSCLES}
    method = {
        "segmentation": type(segmenter).__name__,
        "grading": "T1 pseudo fat fraction, per-thigh references",
        "thresholds": list(fat.DEFAULT_THRESHOLDS),
        "scale": "modified Mercuri 0-4",
    }
    method["pattern_matching"] = "rule-based contrasts from knowledge/patterns.yaml (literature)"
    candidates, note = rank(measures, qc)
    report = build_report(measures, qc, slice_index, method, warnings, candidates, note)
    return Result(labels, measures, qc, report)
