# Robust Portfolio Lab

Project 2 — **estimation risk, covariance shrinkage, and allocation stability**.

Project 1 showed that mean–variance optimizers can look strong in-sample but are fragile out of sample. This project studies *why* weights jump when inputs are estimated from noisy history, and whether Ledoit–Wolf covariance shrinkage produces more stable allocations and better walk-forward performance.

## Status

Core Project 2 work is complete:

- Estimation-instability demos (min-var and max-Sharpe)
- Sample vs Ledoit–Wolf covariance estimators
- Rolling stability comparison across many rebalance dates
- Walk-forward OOS backtest (equal-weight, min-var sample, min-var LW, SPY) with 10 bps costs

## Universe

`AAPL`, `MSFT`, `NVDA`, `AMZN`, `KO`, `WMT`, `JPM`, `XOM`, `JNJ` + benchmark `SPY`  
Cached adjusted closes ~2020-01 → 2026-10

## Methods (short)

| Piece | What we do |
|---|---|
| Instability | Same optimizer on two nearby 252-day windows; L1 weight distance |
| Sample cov | `returns.cov()` |
| Ledoit–Wolf | sklearn shrinkage covariance toward a structured target |
| Min-var | Long-only, fully invested; SciPy SLSQP with tight `ftol` |
| Backtest | 252-day estimate → hold 21 days → repeat; cost = turnover × 0.001 |

## Notebooks

| Notebook | Purpose |
|---|---|
| `01_estimation_instability.ipynb` | Nearby windows → weight jumps; sample vs LW on one pair |
| `02_shrinkage_covariance.ipynb` | Rolling mean L1 distance (sample vs LW) |
| `03_backtest_comparison.ipynb` | OOS performance + turnover with costs |
| `04_experiments.ipynb` | Window-length sensitivity for sample vs LW stability |

## Setup

```powershell
cd robust-portfolio-lab
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Select the `.venv` kernel (`Python (robust-portfolio-lab)`).

## Key findings (this sample)

- Optimal weights move when the estimation window shifts (~1 month); max-Sharpe moved more than min-var.
- Ledoit–Wolf improved covariance conditioning and **reduced** average min-var weight jumps (rolling mean L1 ≈ 0.063 → 0.054 at 252 days).
- Window-length experiment: LW cut mean L1 at 60 / 126 / 252 days (0.207→0.140, 0.113→0.085, 0.063→0.054). Short windows are noisier; shrinkage helps most there.
- In the OOS backtest (net 10 bps), min-var + LW beat min-var + sample on Sharpe (≈ 1.12 vs 1.06) with lower turnover.
- Equal-weight still had the best overall Sharpe (≈ 1.49). Shrinkage helped min-var; it did not automatically beat a simple baseline.

Results are sample-specific and not investment advice.

## Assumptions and limitations

- Long-only, fully invested portfolios
- Risk-free rate = 0 when Sharpe appears
- Simple proportional trading-cost model
- Small liquid mega-cap-heavy universe
- Yahoo Finance adjusted prices / cache limitations

## Layout

```
robust-portfolio-lab/
  README.md
  requirements.txt
  src/
    data_loader.py
    covariance.py
    portfolio_optimizer.py
    backtester.py
    stability.py
    risk_metrics.py
  notebooks/
  tests/
  data/cache/
  results/
```

## Disclaimer

Learning / research only. Not investment advice.
