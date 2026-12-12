"""Segmenter interface. F1 plugs a public model in here."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from muscledecode import labels as L


class Segmenter(Protocol):
    def predict(self, image: np.ndarray, spacing: tuple[float, float]) -> tuple[np.ndarray, dict[L.MuscleId, float]]:
        """Return (muscle label map 0-26, confidence per muscle 0-1)."""


class GivenLabels:
    """Uses labels supplied from outside: expert contours, or synthetic ground
    truth. Lets grading and reporting run before a segmentation model exists
    (the reduced task "grade on expert contours")."""

    def __init__(self, labels: np.ndarray):
        self.labels = np.where(labels <= 2 * len(L.CODES), labels, 0).astype(np.int16)

    def predict(self, image, spacing):
        return self.labels, {m: 1.0 for m in L.ALL_MUSCLES}
