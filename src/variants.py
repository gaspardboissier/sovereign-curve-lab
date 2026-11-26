"""
Phase E, track D2 — the four remaining pre-registered variants (phase-e-plan.md, addendum of
26 Nov 2026, written before this file was run):

    3-month horizon      ridge / LASSO on the 26 features, target = 60-business-day change
    reduced set          OLS / ridge on 8 features chosen on economic grounds (1-month target)
    sign-restricted      ridge with coefficients constrained to economically expected signs
    forward-implied      the slope change already priced in today's curve (no estimation)

Same walk-forward (test years 2010-2022), purge, CV inside the training data, hold-out untouched.

Outputs: reports/tables/variants_comparison.csv, data/processed/variants_predictions_<zone>.csv

How to run (project root):
    .venv/bin/python -m src.variants
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import DATA_PROCESSED
from src.features import FAMILIES, slopes
from src.models import (CV, DEV_END, GRIDS, PURGE, TABLES, TEST_YEARS, hac_slope_t, newey_west_t,
                        r2_oos, split)

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # small-penalty fits
warnings.filterwarnings("ignore", category=UserWarning)          # library notices (xgboost, joblib)

H3 = 60                                     # 3 months of business days
PURGE_3M = pd.Timedelta(days=85)            # 60 business days = 84 calendar days in our panel
CV_3M = TimeSeriesSplit(n_splits=5, gap=12)
REDUCED = ["slope", "slope_chg_1m", "y2_minus_policy", "infl_headline", "unemployment_chg_3m",
           "vix_log", "us_baa_spread", "other_zone_slope_chg_1m"]
SIGNS = {"slope": -1, "y2_minus_policy": -1, "infl_headline": -1, "unemployment_chg_3m": +1,
         "vix_log": +1, "us_baa_spread": +1, "other_zone_slope_chg_1m": +1}
MATURITIES = {"EUR": {0.25: "EUR_3M", 1: "EUR_1Y", 2: "EUR_2Y", 5: "EUR_5Y", 10: "EUR_10Y", 30: "EUR_30Y"},
              "US": {0.25: "US_3M", 1: "US_1Y", 2: "US_2Y", 5: "US_5Y", 10: "US_10Y", 30: "US_30Y"}}


# --- forward-implied slope change --------------------------------------------------------
def zero_rate(curve: pd.DataFrame, T: float) -> pd.Series:
    """Rate of maturity T, linear in maturity between the curve's points; flat below the first
    point, linear extrapolation of the last segment above the last one."""
    mats = np.array(sorted(curve.columns))
    if T <= mats[0]:
        return curve[mats[0]]
    i = min(np.searchsorted(mats, T), len(mats) - 1)
    a, b = mats[i - 1], mats[i]
    w = (T - a) / (b - a)
    return curve[a] * (1 - w) + curve[b] * w


def implied_slope_change(panel: pd.DataFrame, zone: str, h: float) -> pd.Series:
    """Slope change over h years priced by the curve (forwards), in bp:
    [F(10, h) - F(2, h)] - [z(10) - z(2)],  F(T, h) = [(T + h) z(T + h) - h z(h)] / T."""
    curve = pd.DataFrame({m: panel[c] for m, c in MATURITIES[zone].items()})
    z = lambda T: zero_rate(curve, T)
    fwd = lambda T: ((T + h) * z(T + h) - h * z(h)) / T
    return ((fwd(10) - fwd(2)) - (z(10) - z(2))) * 100


# --- data --------------------------------------------------------------------------------
def load(zone: str) -> pd.DataFrame:
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    s = slopes(panel)[zone]
    extra = pd.DataFrame({"target_3m": s.shift(-H3) - s,
                          "slope_chg_3m_bench": s.diff(H3),
                          "implied_1m": implied_slope_change(panel, zone, 1 / 12),
                          "implied_3m": implied_slope_change(panel, zone, 3 / 12)})
    feats = pd.read_csv(DATA_PROCESSED / f"features_{zone}.csv", index_col=0, parse_dates=True)
    return feats.join(extra, how="left")


def split_3m(data: pd.DataFrame, year: int):
    start = pd.Timestamp(f"{year}-01-01")
    return (data[data.index < start - PURGE_3M],
            data[(data.index >= start) & (data.index < pd.Timestamp(f"{year + 1}-01-01"))])


# --- models ------------------------------------------------------------------------------
def tuned(est, grid, cv=CV):
    return GridSearchCV(Pipeline([("scale", StandardScaler()), ("model", est)]), {"model__alpha": grid},
                        cv=cv, scoring="neg_mean_squared_error")


def sign_restricted(features: list):
    signs = np.array([SIGNS[f] for f in features], dtype=float)
    pipe = Pipeline([("scale", StandardScaler()),
                     ("sign", FunctionTransformer(lambda X: X * signs)),
                     ("model", Ridge(positive=True))])
    return GridSearchCV(pipe, {"model__alpha": GRIDS["ridge"]}, cv=CV, scoring="neg_mean_squared_error")


def walk_forward_1m(data: pd.DataFrame) -> pd.DataFrame:
    dev = data.dropna(subset=["target"])
    dev = dev[dev.index <= DEV_END - PURGE]
    signed = [f for f in REDUCED if f in SIGNS]
    out = []
    for year in TEST_YEARS:
        tr, te = split(dev, year)
        y = tr["target"].values
        p = pd.DataFrame(index=te.index)
        p["actual"] = te["target"]
        p["naive_zero"] = 0.0
        p["forward_implied"] = te["implied_1m"]
        p["reduced_ols"] = make_pipeline(StandardScaler(), LinearRegression()).fit(tr[REDUCED], y).predict(te[REDUCED])
        p["reduced_ridge"] = tuned(Ridge(), GRIDS["ridge"]).fit(tr[REDUCED], y).predict(te[REDUCED])
        p["sign_restricted"] = sign_restricted(signed).fit(tr[signed], y).predict(te[signed])
        out.append(p)
    return pd.concat(out)


def walk_forward_3m(data: pd.DataFrame) -> pd.DataFrame:
    dev = data.dropna(subset=["target_3m"])
    dev = dev[dev.index <= DEV_END - PURGE_3M]
    X = list(FAMILIES)
    out = []
    for year in TEST_YEARS:
        tr, te = split_3m(dev, year)
        y = tr["target_3m"].values
        p = pd.DataFrame(index=te.index)
        p["actual"] = te["target_3m"]
        p["naive_zero"] = 0.0
        p["hist_mean"] = y.mean()
        p["momentum"] = te["slope_chg_3m_bench"]
        p["majority"] = 1.0 if (y > 0).mean() > 0.5 else -1.0
        p["forward_implied"] = te["implied_3m"]
        p["ridge"] = tuned(Ridge(), GRIDS["ridge"], CV_3M).fit(tr[X], y).predict(te[X])
        p["lasso"] = tuned(Lasso(max_iter=20000), GRIDS["lasso"], CV_3M).fit(tr[X], y).predict(te[X])
        out.append(p)
    return pd.concat(out)


def evaluate(p: pd.DataFrame, model: str, lags: int) -> dict:
    y, f = p["actual"], p[model]
    size = model != "majority"
    moving = y != 0
    hit = (np.sign(f) == np.sign(y))[moving]
    return {"R2_oos vs naive (%)": r2_oos(y, f) if size else np.nan,
            "DM t-stat": newey_west_t(y ** 2 - (y - f) ** 2, lags) if size and model != "naive_zero" else np.nan,
            "hit ratio (%)": 100 * hit.mean() if model != "naive_zero" else np.nan,
            "base rate (%)": 100 * max((y[moving] > 0).mean(), (y[moving] < 0).mean()),
            "PT t-stat": hac_slope_t((y[moving] > 0).astype(float), (f[moving] > 0).astype(float), lags)
            if model not in ("naive_zero", "majority", "hist_mean") else np.nan,
            "R2_oos 2012-22 (%)": r2_oos(y[y.index.year >= 2012], f[f.index.year >= 2012]) if size else np.nan}


def main() -> None:
    rows = []
    for zone in ("EUR", "US"):
        data = load(zone)
        p1, p3 = walk_forward_1m(data), walk_forward_3m(data)
        p1.join(p3.add_suffix("_3m"), how="outer").to_csv(DATA_PROCESSED / f"variants_predictions_{zone}.csv")
        for m in ("forward_implied", "reduced_ols", "reduced_ridge", "sign_restricted"):
            rows.append({"zone": zone, "horizon": "1 month", "model": m, **evaluate(p1, m, 8)})
        for m in ("hist_mean", "momentum", "majority", "forward_implied", "ridge", "lasso"):
            rows.append({"zone": zone, "horizon": "3 months", "model": m, **evaluate(p3, m, 16)})
        print(f"{zone}: {len(p1)} weeks (1 month), {len(p3)} weeks (3 months)")
    table = pd.DataFrame(rows)
    table.round(3).to_csv(TABLES / "variants_comparison.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\nOut-of-sample, 2010-2022 (hold-out untouched):")
        print(table.round(1).to_string(index=False))
    print("\nSaved: reports/tables/variants_comparison.csv, data/processed/variants_predictions_*.csv")


if __name__ == "__main__":
    main()
