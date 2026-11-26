# Sovereign Curve Lab

**Can machine learning forecast the one-month change in the slope (2s10s) of the euro area and U.S. sovereign yield curves — and which economic, monetary and financial factors drive it in each zone?**

Academic project — *Machine Learning for Finance* (G. Coqueret), MSc in Finance, emlyon business school.

> Work in progress. The final deliverable is a self-updating website, rebuilt every business day by GitHub Actions and published on GitHub Pages.

## Approach

- **Target:** change in the 10Y–2Y yield spread over the next 20 business days, euro area (ECB AAA curve, par yields) and United States (Treasury constant-maturity yields).
- **Factors:** curve (level, slope, curvature, momentum, volatility), monetary policy (2Y yield vs policy rate), inflation (realised and market-implied), activity, risk and financial conditions, oil, EURUSD.
- **Point-in-time data:** each value is dated when it became public, and U.S. macro data are taken *as first released* (ALFRED vintages; 12-month changes computed inside one published version). Two limits, stated openly: euro-area macro series (HICP, unemployment, industrial production) are the latest revised version, dated with a conservative publication lag; the Chicago Fed NFCI is real-time only from 2011 (latest version before). A robustness check restricted to 2012-2022 is reported.
- **Timing convention:** the EUR curve is taken at the European close; for the EUR model, U.S. market data (which close later in New York) are those of the previous business day.
- **Data contract:** after every update, automated checks (plausible bounds, staleness, publication lags, and cross-checks of the same quantity from two sources) must pass; otherwise the pipeline stops and nothing downstream is updated. Status: `data/processed/data_status.json`.
- **Models:** naive benchmarks, OLS, ridge/LASSO, random forest, boosted trees — one model per zone, evaluated with an expanding-window walk-forward with purging; 2023–2026 kept as a final hold-out.
- **Evaluation:** out-of-sample R² against the no-change forecast, Diebold-Mariano and Pesaran-Timmermann-type tests with Newey-West errors, hit ratios against the base rate, and a placebo (time-shifted targets, 50 draws).
- **Explainability:** LASSO coefficients, permutation importance by factor family, SHAP.

## Project structure

```
src/
  config.py       central settings (paths, API key from .env, sample start)
  catalogue.py    the 41 data series (37 + 4 control series): source, family, point-in-time rule, bounds
  sources.py      download functions (ECB Data Portal, FRED/ALFRED, Eurostat)
  fetch.py        step 1 - download every series        -> data/raw/
  panel.py        step 2 - point-in-time daily panel      -> data/processed/panel_daily.csv
  checks.py       step 3 - data contract (blocking checks) -> data/processed/data_status.json
  features.py     step 4 - features and target, per zone  -> data/processed/features_<zone>.csv
  build_data.py   runs steps 1-4 (stops after step 3 if a critical check fails)
  explore.py      exploratory charts                      -> reports/figures/
  models.py       walk-forward evaluation of the models   -> reports/tables/, reports/figures/
  trees.py        phase E, track D: random forest, XGBoost, direction model
  risk.py         phase E, track R: forecasting slope volatility and large moves
  attribution.py  phase E, track X: explaining each week's move by driver
  variants.py     phase E: 3-month horizon, reduced / sign-restricted models, forward-implied change
  explain.py      permutation importance by family, SHAP, results by regime
  strategy.py     DV01-neutral 2s10s steepener / flattener backtest with costs
  expectations.py expectations-hypothesis test (2s10s and its legs) and other curve segments
  term_premium.py U.S. slope split into expected rates and term premium (Kim-Wright, descriptive)
  spillover.py    next-day spillover from the U.S. close to the euro area slope
  ranges.py       calibrated forecast ranges (split conformal prediction, HAR-scaled)
  neural.py       neural network (multi-layer perceptron) on the 26 features
  publish.py      curve monitor data for the website                -> site_data/
  build_site.py   builds the static website from site_data/ and reports/tables/ -> _site/
tests/            automated tests (point-in-time merge, no look-ahead, purging, statistics)
reports/          charts and result tables
site/             website templates, stylesheet, self-hosted font and chart library
site_data/        the small files the website reads (written daily by src/publish.py)
```

## How to run

```bash
python -m pip install -r requirements.txt
cp .env.example .env              # then add a free FRED API key
python -m src.build_data          # download data, build the panel, run the data contract, build features
python -m src.explore             # exploratory charts
python -m src.models              # walk-forward evaluation (about 10 min with the placebo)
python -m src.trees               # tree models and direction model
python -m src.risk                # risk forecasts (add --placebo 0 50 for the placebo test)
python -m src.attribution         # weekly attribution of slope moves
python -m src.variants            # remaining variants and forward-implied benchmark
python -m src.explain             # explainability and regimes
python -m src.strategy            # strategy backtest
python -m src.expectations        # expectations hypothesis and curve segments
python -m src.term_premium        # Kim-Wright decomposition (U.S.; downloads 4 FRED series if missing)
python -m src.spillover           # U.S. -> euro area next-day spillover
python -m src.ranges              # conformal forecast ranges
python -m src.neural              # neural network (about 10 min)
python -m src.publish             # curve monitor data -> site_data/
python -m src.build_site          # website -> _site/ (open _site/index.html, or: python -m http.server -d _site)
python -m pytest                  # automated tests
python -m src.checks --as-of 2026-12-05   # re-check a frozen data snapshot (staleness vs its download date)
```

## Data sources

European Central Bank Data Portal · Federal Reserve Bank of St. Louis (FRED, ALFRED) · Eurostat.

## Use of generative AI

Code was written with the help of Claude (Anthropic), under my direction; a log of prompts, outputs, decisions and problems is kept for the project report.
