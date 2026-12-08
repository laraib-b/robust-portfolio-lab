"""Covariance estimators (sample and shrinkage) — to be implemented in Project 2."""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.covariance import LedoitWolf

def sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Sample covariance matrix of asset returns."""
    return returns.cov()


# TODO: Ledoit-Wolf / shrinkage estimator
# TODO: helpers to compare condition numbers / stability

def ledoit_wolf_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Ledoit-Wolf shrinkage covariance.
    Returns a DataFrame with the same tickers as columns/index.
    """
    lw = LedoitWolf().fit(returns.values)
    cov = pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)

    return cov

def condition_number(cov: pd.DataFrame) -> float:
    """
    Large condition number => matrix is numerically 'unstable'/ill-conditioned.
    Useful diagnostic when comparing sample vs shrinkage.
    """
    eigvals = np.linalg.eigvalsh(cov.values)
    eigvals = eigvals[eigvals > 0]
    return float(eigvals.max() / eigvals.min())