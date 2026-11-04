# Sovereign Curve Lab

**Can machine learning forecast the one-month change in the slope (2s10s) of the euro area and U.S. sovereign yield curves — and which economic, monetary and financial factors drive it in each zone?**

Academic project — *Machine Learning for Finance* (G. Coqueret), MSc in Finance, emlyon business school.

> Work in progress. The final deliverable is a self-updating website.

## Approach

- **Target:** change in the 10Y–2Y yield spread over the next 20 business days, euro area (ECB AAA curve, par yields) and United States (Treasury constant-maturity yields).
- **Factors:** curve (level, slope, curvature, momentum, volatility), monetary policy (2Y yield vs policy rate), inflation (realised and market-implied), activity, risk and financial conditions, oil, EURUSD.
- **Point-in-time data:** each value is dated when it became public (U.S. macro data as first released, via ALFRED), so models never use information unavailable at the time.
- **Models:** naive benchmarks, OLS, ridge/LASSO, random forest, boosted trees — one model per zone, evaluated with an expanding-window walk-forward with purging; 2023–2026 kept as a final hold-out.
- **Explainability:** LASSO coefficients, permutation importance by factor family, SHAP.

## Project structure

```
src/
  config.py       central settings (paths, API key from .env, sample start)
  catalogue.py    the 37 data series: source, family, frequency, point-in-time rule
  sources.py      download functions (ECB Data Portal, FRED/ALFRED, Eurostat)
  fetch.py        step 1 - download every series        -> data/raw/
  panel.py        step 2 - point-in-time daily panel      -> data/processed/panel_daily.csv
  checks.py       step 3 - automated data-quality report  -> data/processed/data_quality_report.csv
  build_data.py   runs steps 1-3
  explore.py      exploratory charts                      -> reports/figures/
reports/figures/  charts
app/              website (to come)
```

## How to run

```bash
python -m pip install -r requirements.txt
cp .env.example .env              # then add a free FRED API key
python -m src.build_data          # download data, build the panel, run quality checks
python -m src.explore             # exploratory charts
```

## Data sources

European Central Bank Data Portal · Federal Reserve Bank of St. Louis (FRED, ALFRED) · Eurostat.

## Use of generative AI

Code was written with the help of Claude (Anthropic), under my direction; a log of prompts, outputs, decisions and problems is kept for the project report.
