# Robust Portfolio Lab

Project 2 — **estimation risk, covariance shrinkage, and allocation stability**.

Project 1 showed that mean–variance optimizers can look strong in-sample but are fragile out of sample. Project 2 studies *why* weights jump around when inputs are estimated from noisy history, and whether better covariance estimates (e.g. shrinkage) produce more stable allocations and more reliable out-of-sample behavior.

## Status

Scaffolding only — implementation starts next session.

## Relation to Project 1

Same asset universe and price cache pattern. New research focus:

- How sensitive are optimal weights to small changes in \(\mu\) / \(\Sigma\)?
- Does covariance shrinkage stabilize portfolios?
- Do more stable estimators improve walk-forward performance?

## Universe

`AAPL`, `MSFT`, `NVDA`, `AMZN`, `KO`, `WMT`, `JPM`, `XOM`, `JNJ` + benchmark `SPY`.

## Setup

```powershell
cd robust-portfolio-lab
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Select the `.venv` kernel in notebooks.

## Planned layout

```
robust-portfolio-lab/
  src/
    data_loader.py       # shared price load/download
    covariance.py        # sample cov + shrinkage (to implement)
    portfolio_optimizer.py
    backtester.py
    stability.py         # weight-change / perturbation diagnostics
    risk_metrics.py
  notebooks/
    01_estimation_instability.ipynb
    02_shrinkage_covariance.ipynb
    03_backtest_comparison.ipynb
    04_experiments.ipynb
  tests/
  data/cache/
  results/
```

## Disclaimer

Learning / research only. Not investment advice.
