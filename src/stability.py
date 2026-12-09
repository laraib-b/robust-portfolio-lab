"""Diagnostics for allocation stability under estimation changes."""

from __future__ import annotations

import numpy as np
import pandas as pd

def weight_l1_distance(w1, w2) -> float:
    """One-way turnover-style distance between two weight vectors."""
    w1 = np.asarray(w1, dtype=float)
    w2 = np.asarray(w2, dtype=float)
    return 0.5 * float(np.abs(w1 - w2).sum())


# TODO: perturbation tests, rolling weight path volatility, etc.

def rolling_weight_distances(returns: pd.DataFrame,
    cov_fn, weight_fn, window: int = 252, step: int = 21
    ) -> pd.Series:
    """
    At each rebalance date t:
      - weights from returns[t-window : t] using cov_fn
      - weights from returns[t-window-step : t-step]
      - store L1 distance between those weights
    """

    distances = []
    dates = []

    t = window + step
    while t <= len(returns):
        recent = returns.iloc[t - window : t]
        earlier = returns.iloc[t - window - step : t - step]

        w_recent = weight_fn(cov_fn(recent))
        w_earlier = weight_fn(cov_fn(earlier))

        distances.append(weight_l1_distance(w_recent, w_earlier))
        dates.append(returns.index[t - 1])
        t += step

    return pd.Series(distances, index=pd.DatetimeIndex(dates))

