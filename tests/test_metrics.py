import numpy as np
import pytest

from muscledecode.eval.metrics import dice_per_label, grade_agreement, identification_rate, quadratic_weighted_kappa


def test_dice():
    a = np.zeros((4, 4), int); a[:2] = 1
    b = np.zeros((4, 4), int); b[:1] = 1
    d = dice_per_label(b, a, [1, 2])
    assert d == {1: pytest.approx(2 * 4 / (4 + 8))}
    assert identification_rate(d) == 1.0


def test_kappa_perfect_and_known_value():
    assert quadratic_weighted_kappa([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) == 1.0
    # by hand: sum(W*O) = 1, sum(W*E) = 40/4 = 10 -> kappa = 1 - 1/10
    assert quadratic_weighted_kappa([0, 1, 2, 3], [0, 2, 2, 3]) == pytest.approx(0.9, abs=1e-9)


def test_agreement_counts():
    ag = grade_agreement([0, 1, 2, 4], [0, 2, 2, 2])
    assert ag["exact"] == 0.5 and ag["within_1"] == 0.75
    assert np.array(ag["confusion"]).sum() == 4
