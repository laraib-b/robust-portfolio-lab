"""Walk-forward backtesting utilities — to be implemented in Project 2."""

from __future__ import annotations

# TODO: rolling estimation / rebalance engine (gross and net of costs)
import numpy as np
import pandas as pd

def backtest_with_costs(
    returns: pd.DataFrame,
    weight_fn,
    estimation_window: int = 252,
    rebalance_every: int = 21,
    cost_rate: float = 0.0,
) -> tuple[pd.Series, float]:
    """
    Walk-forward backtest.
    weight_fn(returns_window) -> 1d weights aligned to returns.columns
    """
    portfolio_returns = []
    turnovers = []
    prev_w = None
    i = estimation_window

    while i < len(returns):
        est = returns.iloc[i - estimation_window : i]
        if len (est) < estimation_window:
            break

        w = np.asarray(weight_fn(est), dtype=float)
        w = w / w.sum()

        if prev_w is None:
            turnover = 0.5 * np.abs(w).sum()
        else:
            turnover = 0.5 * np.abs(w - prev_w).sum()

        turnovers.append(turnover)
        cost = turnover * cost_rate

        hold_end = min(i + rebalance_every, len(returns))
        hold = returns.iloc[i:hold_end]

        if hold.empty:
            break

        pr = np.array(hold.values @ w, dtype=float, copy=True)
        pr[0] -= cost

        portfolio_returns.append(pd.Series(pr, index=hold.index))
        prev_w = w.copy()
        i = hold_end

    out = pd.concat(portfolio_returns).sort_index()
    avg_to = float(np.mean(turnovers)) if turnovers else 0.0

    return out, avg_to

