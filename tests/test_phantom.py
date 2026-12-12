import numpy as np
from scipy import ndimage as ndi

from muscledecode import labels as L
from muscledecode.synthetic.phantom import GRADE_FF_BAND, make_phantom


def test_all_muscles_present_and_deterministic():
    a, b = make_phantom(3), make_phantom(3)
    assert np.array_equal(a.image, b.image)
    present = set(np.unique(a.muscle_labels)) - {0}
    assert present == {m.label for m in L.ALL_MUSCLES if m.code in L.THIGH_CODES}


def test_anatomy_lateral_and_anterior():
    ph = make_phantom(5)
    H, W = ph.labels.shape

    def cx(code, side):
        return ndi.center_of_mass(ph.labels == L.label_of(code, side))

    # right thigh is on the image left: VL (lateral) has the smallest x
    assert cx("VL", "R")[1] < min(cx(c, "R")[1] for c in L.THIGH_CODES if c != "VL")
    assert cx("VL", "L")[1] > max(cx(c, "L")[1] for c in L.THIGH_CODES if c != "VL")
    # RF anterior (top) of ST
    assert cx("RF", "R")[0] < cx("ST", "R")[0]


def test_fat_fraction_matches_grade_band():
    ph = make_phantom(9, "random")
    for m, ff in ph.fat_fraction.items():
        lo, hi = GRADE_FF_BAND[ph.grades[m]]
        assert lo - 0.05 <= ff <= hi + 0.05, (m, ff)
