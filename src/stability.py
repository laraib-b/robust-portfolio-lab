"""Diagnostics for allocation stability under estimation changes."""

from __future__ import annotations

import numpy as np


def weight_l1_distance(w1, w2) -> float:
    """One-way turnover-style distance between two weight vectors."""
    w1 = np.asarray(w1, dtype=float)
    w2 = np.asarray(w2, dtype=float)
    return 0.5 * float(np.abs(w1 - w2).sum())


# TODO: perturbation tests, rolling weight path volatility, etc.
