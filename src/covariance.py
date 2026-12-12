"""Covariance estimators: sample and Ledoit-Wolf shrinkage."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Sample covariance matrix of asset returns."""
    return returns.cov()


def ledoit_wolf_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Ledoit-Wolf shrinkage covariance.
    Returns a DataFrame with the same tickers as columns/index.
    """
    lw = LedoitWolf().fit(returns.values)
    return pd.DataFrame(
        lw.covariance_,
        index=returns.columns,
        columns=returns.columns,
    )


def condition_number(cov: pd.DataFrame) -> float:
    """
    Large condition number => matrix is numerically ill-conditioned.
    Useful diagnostic when comparing sample vs shrinkage.
    """
    eigvals = np.linalg.eigvalsh(cov.values)
    eigvals = eigvals[eigvals > 0]
    return float(eigvals.max() / eigvals.min())
