"""Covariance estimators (sample and shrinkage) — to be implemented in Project 2."""

from __future__ import annotations

import pandas as pd


def sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Sample covariance matrix of asset returns."""
    return returns.cov()


# TODO: Ledoit-Wolf / shrinkage estimator
# TODO: helpers to compare condition numbers / stability
