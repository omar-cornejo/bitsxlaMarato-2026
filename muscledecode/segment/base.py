"""Segmenter that returns labels given from outside (expert contours, synthetic ground truth)."""
from __future__ import annotations

import numpy as np

from muscledecode import labels as L


class GivenLabels:
    """Uses labels supplied from outside: expert contours, or synthetic ground
    truth. Lets grading and reporting run before a segmentation model exists
    (the reduced task "grade on expert contours")."""

    def __init__(self, labels: np.ndarray):
        self.labels = np.where(labels <= 2 * len(L.CODES), labels, 0).astype(np.int16)

    def predict(self, image, spacing):
        return self.labels, {m: 1.0 for m in L.ALL_MUSCLES}
