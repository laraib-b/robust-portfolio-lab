import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from covariance import condition_number, ledoit_wolf_covariance, sample_covariance


def _toy_returns(n_days: int = 300, n_assets: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, 0.01, size=(n_days, n_assets))
    cols = [f"A{i}" for i in range(n_assets)]
    return pd.DataFrame(data, columns=cols)


def test_sample_and_lw_shapes_match():
    r = _toy_returns()
    s = sample_covariance(r)
    z = ledoit_wolf_covariance(r)
    assert s.shape == (4, 4)
    assert z.shape == (4, 4)
    assert list(s.columns) == list(r.columns)


def test_lw_condition_number_not_worse_on_toy_data():
    r = _toy_returns()
    s = sample_covariance(r)
    z = ledoit_wolf_covariance(r)
    assert condition_number(z) <= condition_number(s) * 1.05
