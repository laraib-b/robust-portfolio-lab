import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stability import weight_l1_distance


def test_identical_weights_have_zero_distance():
    w = np.array([0.5, 0.5])
    assert weight_l1_distance(w, w) == 0.0


def test_full_flip_distance():
    w1 = np.array([1.0, 0.0])
    w2 = np.array([0.0, 1.0])
    assert abs(weight_l1_distance(w1, w2) - 1.0) < 1e-12
