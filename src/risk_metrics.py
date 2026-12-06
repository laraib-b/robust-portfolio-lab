"""Portfolio performance and risk summary metrics — to be expanded in Project 2."""

from __future__ import annotations

import numpy as np
import pandas as pd


def performance_metrics(returns: pd.Series, trading_days: int = 252) -> dict:
    r = returns.dropna()
    ann_return = float(r.mean() * trading_days)
    ann_vol = float(r.std() * np.sqrt(trading_days))
    sharpe = ann_return / ann_vol if ann_vol > 0 else float("nan")
    wealth = (1 + r).cumprod()
    max_drawdown = float((wealth / wealth.cummax() - 1).min())
    return {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
    }
