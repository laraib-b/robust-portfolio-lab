"""Long-only portfolio optimizers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def equal_weight(n: int) -> np.ndarray:
    return np.repeat(1.0 / n, n)


def min_variance_weights(returns: pd.DataFrame) -> np.ndarray:
    return min_variance_from_cov(returns.cov())


def max_sharpe_weights(
    returns: pd.DataFrame,
    trading_days: int = 252,
    rf: float = 0.0,
) -> np.ndarray:
    """
    Long-only maximum-Sharpe portfolio.
    Uses ONLY the return window you pass in (no peeking outside).
    """
    mu = returns.mean().values
    cov = returns.cov().values
    n = returns.shape[1]
    w0 = equal_weight(n)

    def neg_sharpe(w):
        ann_ret = trading_days * float(w @ mu)
        ann_vol = np.sqrt(trading_days * float(w @ cov @ w))
        if ann_vol <= 1e-12:
            return 1e6
        return -((ann_ret - rf) / ann_vol)

    result = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=tuple((0.0, 1.0) for _ in range(n)),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-14, "maxiter": 1000},
    )

    w = np.clip(result.x, 0.0, None)
    return w / w.sum()

def min_variance_from_cov(cov: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Long-only min-variance given a covariance matrix."""

    if isinstance(cov, pd.DataFrame):
        cov_arr = cov.values
    else:
        cov_arr = np.asarray(cov, dtype=float)

    n = cov_arr.shape[0]
    w0 = equal_weight(n)

    result = minimize(
        lambda w: float(w @ cov_arr @ w),
        w0,
        method="SLSQP",
        bounds=tuple((0.0,1.0) for _ in range(n)),
        constraints={"type":"eq", "fun": lambda w: np.sum(w)-1.0},
        options={"ftol": 1e-14, "maxiter": 1000}
    )

    w = np.clip(result.x, 0.0, None)
    return w / w.sum()