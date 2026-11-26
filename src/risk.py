"""
Phase E, track R — Forecasting slope RISK rather than direction.

Pre-registered plan (project doc phase-e-plan.md, fixed 9 Nov 2026 before any computation):
the targets, benchmarks, models, metrics and success criterion below were written down before
this file was run. Hyper-parameter grids of the tree models were fixed on 26 Nov 2026, also
before the first run.

Two targets per zone, on Fridays t (slope S in bp, dS = daily change):
    R-vol  log realised volatility of daily slope changes over the next 20 business days,
           RV(t) = sqrt(mean of dS^2 over t+1 ... t+20)   (bp per day)
    R-big  probability of a large move: 1{|S(t+20) - S(t)| > 15 bp}

Benchmarks = indicators a desk already has:
    R-vol  b1 "random walk": log past 20-day RV          b2 "HAR" (Corsi 2009): OLS of log RV
           on log RV over the past 5, 20 and 60 days     -> the bar to beat
    R-big  b1 training base rate                         b2 logistic on log past 20-day RV
                                                         -> the bar to beat
Candidate models (same inputs: HAR terms + the 26 features + |slope change 1m|):
    ridge / L2-logistic (penalty chosen by time-ordered CV), random forest, XGBoost.

Success criterion (ex ante): beat the best existing indicator (HAR / past-volatility logistic)
with a Diebold-Mariano t-stat above 1.96 (Newey-West, 8 lags). The best model per target and
zone is then run through the circular-shift placebo (50 draws).

Protocol: identical to src/models.py — expanding walk-forward, test years 2010-2022, purge,
hold-out 2023-2026 untouched.

Outputs: reports/tables/risk_comparison.csv, risk_calibration_<zone>.csv, risk_placebo.csv (+ _draws),
         data/processed/risk_predictions_<zone>.csv, reports/figures/risk_forecasts.png

How to run (project root):
    .venv/bin/python -m src.risk                   # models (about 15-30 min)
    .venv/bin/python -m src.risk --placebo 0 50    # placebo of the best models (long; can be split)
"""

import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from src.config import DATA_PROCESSED
from src.features import FAMILIES, HORIZON, slopes
from src.models import CV, DEV_END, FIGURES, PURGE, SEED, TABLES, TEST_YEARS, newey_west_t, split

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BIG_MOVE = 15.0            # bp
FLOOR = 0.1                # bp/day: floor before taking logs (a 20-day window with no move at all)
N_PLACEBO = 50
HAR = ["log_rv_5d", "log_rv_20d", "log_rv_60d"]

# Grids fixed before the first run (26 Nov 2026)
GRID_RIDGE = {"model__alpha": np.logspace(-2, 5, 30)}
GRID_LOGIT = {"model__C": np.logspace(-4, 1, 25)}
GRID_RF = {"model__max_depth": [3, 6], "model__min_samples_leaf": [20, 50]}
GRID_XGB = {"model__max_depth": [2, 3], "model__learning_rate": [0.03, 0.1]}


# --- data --------------------------------------------------------------------------------
def volatility_columns(slope: pd.Series) -> pd.DataFrame:
    """Daily HAR inputs (past realised volatility) and the R-vol target (next 20 days)."""
    ds2 = slope.diff() ** 2
    log_rv = lambda k: np.log(np.maximum(np.sqrt(ds2.rolling(k).mean()), FLOOR))
    return pd.DataFrame({
        "log_rv_5d": log_rv(5), "log_rv_20d": log_rv(20), "log_rv_60d": log_rv(60),
        # next 20 business days t+1 ... t+20: rolling window ending at t+20, moved back to t
        "target_log_rv": np.log(np.maximum(np.sqrt(ds2.rolling(HORIZON).mean().shift(-HORIZON)), FLOOR)),
    })


def risk_table(zone: str) -> pd.DataFrame:
    """Weekly (Friday) table: the 26 features, HAR terms, |1m change| and both risk targets."""
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    daily = volatility_columns(slopes(panel)[zone])
    feats = pd.read_csv(DATA_PROCESSED / f"features_{zone}.csv", index_col=0, parse_dates=True)
    table = feats.join(daily, how="left")
    table["abs_slope_chg_1m"] = table["slope_chg_1m"].abs()
    table["target_big"] = (table["target"].abs() > BIG_MOVE).astype(float).where(table["target"].notna())
    return table


def load_dev(zone: str) -> pd.DataFrame:
    t = risk_table(zone).dropna(subset=["target", "target_log_rv"] + HAR)
    return t[t.index <= DEV_END - PURGE]


INPUTS = HAR + list(FAMILIES) + ["abs_slope_chg_1m"]


# --- models ------------------------------------------------------------------------------
def tuned(estimator, grid, scoring):
    pipe = Pipeline([("scale", StandardScaler()), ("model", estimator)])
    return GridSearchCV(pipe, grid, cv=CV, scoring=scoring, n_jobs=1)


def vol_models() -> dict:
    mse = "neg_mean_squared_error"
    return {
        "ridge": tuned(Ridge(), GRID_RIDGE, mse),
        "random_forest": tuned(RandomForestRegressor(n_estimators=300, max_features=0.33, random_state=SEED,
                                                     n_jobs=1), GRID_RF, mse),
        "xgboost": tuned(XGBRegressor(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                                      random_state=SEED, n_jobs=1, verbosity=0), GRID_XGB, mse),
    }


def big_models() -> dict:
    brier = "neg_brier_score"
    return {
        "logit_l2": tuned(LogisticRegression(max_iter=5000), GRID_LOGIT, brier),
        "random_forest": tuned(RandomForestClassifier(n_estimators=300, max_features=0.33, random_state=SEED,
                                                      n_jobs=1), GRID_RF, brier),
        "xgboost": tuned(XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                                       random_state=SEED, n_jobs=1, verbosity=0), GRID_XGB, brier),
    }


def walk_forward(data: pd.DataFrame, placebo_shift: int | None = None, only: tuple | None = None) -> pd.DataFrame:
    """Out-of-sample forecasts of both targets, one column per model."""
    rows = []
    for year in TEST_YEARS:
        train, test = split(data, year)
        if test.empty:
            continue
        X_tr, X_te = train[INPUTS], test[INPUTS]
        y_vol, y_big = train["target_log_rv"].values, train["target_big"].values
        if placebo_shift is not None:                       # same shift for both targets
            k = placebo_shift % len(train)
            y_vol, y_big = np.roll(y_vol, k), np.roll(y_big, k)

        p = pd.DataFrame(index=test.index)
        p["vol_actual"], p["big_actual"] = test["target_log_rv"], test["target_big"]
        # benchmarks
        p["vol_random_walk"] = test["log_rv_20d"]
        p["vol_har"] = LinearRegression().fit(train[HAR], y_vol).predict(test[HAR])
        p["big_base_rate"] = y_big.mean()
        p["big_past_vol"] = make_pipeline(StandardScaler(), LogisticRegression()).fit(
            train[["log_rv_20d"]], y_big).predict_proba(test[["log_rv_20d"]])[:, 1]
        # candidates
        for name, m in vol_models().items():
            if only is None or f"vol_{name}" in only:
                p[f"vol_{name}"] = m.fit(X_tr, y_vol).predict(X_te)
        for name, m in big_models().items():
            if only is None or f"big_{name}" in only:
                p[f"big_{name}"] = m.fit(X_tr, y_big).predict_proba(X_te)[:, 1]
        rows.append(p)
    return pd.concat(rows)


# --- evaluation --------------------------------------------------------------------------
def qlike(log_rv_actual, log_rv_forecast):
    """QLIKE loss on variances (robust to noise in realised volatility, Patton 2011)."""
    ratio = np.exp(2 * (log_rv_actual - log_rv_forecast))
    return ratio - np.log(ratio) - 1


def evaluate_vol(p: pd.DataFrame, model: str) -> dict:
    y, f, har = p["vol_actual"], p[model], p["vol_har"]
    se, se_har, se_rw = (y - f) ** 2, (y - har) ** 2, (y - p["vol_random_walk"]) ** 2
    return {"target": "R-vol (log RV)", "model": model.removeprefix("vol_"),
            "score vs HAR (%)": 100 * (1 - se.sum() / se_har.sum()),
            "score vs random walk (%)": 100 * (1 - se.sum() / se_rw.sum()),
            "QLIKE": qlike(y, f).mean(),
            "DM t vs HAR": newey_west_t(se_har - se) if model != "vol_har" else np.nan,
            "corr(forecast, actual)": np.corrcoef(f, y)[0, 1]}


def evaluate_big(p: pd.DataFrame, model: str) -> dict:
    y, f = p["big_actual"], p[model]
    b, b_ref, b_base = (f - y) ** 2, (p["big_past_vol"] - y) ** 2, (p["big_base_rate"] - y) ** 2
    auc = roc_auc_score(y, f) if f.nunique() > 1 else np.nan
    return {"target": "R-big (>15 bp)", "model": model.removeprefix("big_"),
            "score vs past-vol logistic (%)": 100 * (1 - b.sum() / b_ref.sum()),
            "score vs base rate (%)": 100 * (1 - b.sum() / b_base.sum()),
            "Brier": b.mean(), "AUC": auc,
            "DM t vs past-vol logistic": newey_west_t(b_ref - b) if model != "big_past_vol" else np.nan,
            "share of big moves (%)": 100 * y.mean()}


def calibration(p: pd.DataFrame, model: str, bins: int = 5) -> pd.DataFrame:
    """Forecast probability vs observed frequency, by quintile of forecast."""
    q = pd.qcut(p[model].rank(method="first"), bins, labels=False)
    return p.groupby(q).agg(mean_forecast=(model, "mean"), observed=("big_actual", "mean"),
                            n=("big_actual", "size")).round(3)


def placebo_draws(zone: str, model: str, draws: range) -> pd.DataFrame:
    """Placebo for one model: the training targets are circularly shifted (>= 1 year), the whole
    walk-forward is re-run, and the placebo forecasts are scored against the REAL benchmarks
    (HAR / past-volatility logistic fitted on the true targets). Draws can be run in batches."""
    data = load_dev(zone)
    real = pd.read_csv(DATA_PROCESSED / f"risk_predictions_{zone}.csv", index_col=0, parse_dates=True)
    rng = np.random.default_rng(SEED)
    shifts = [int(s) for s in rng.integers(52, 10_000, N_PLACEBO)]
    scorer, key = ((evaluate_vol, "score vs HAR (%)") if model.startswith("vol_")
                   else (evaluate_big, "score vs past-vol logistic (%)"))

    def one(d):
        warnings.filterwarnings("ignore", category=ConvergenceWarning)   # workers start fresh
        warnings.filterwarnings("ignore", category=UserWarning)
        fake = walk_forward(data, placebo_shift=shifts[d], only=(model,))[model]
        p = real.copy()
        p[model] = fake
        return {"zone": zone, "model": model, "draw": d, "shift": shifts[d], "score (%)": scorer(p, model)[key]}
    return pd.DataFrame(Parallel(n_jobs=-1)(delayed(one)(d) for d in draws))


def placebo_summary() -> pd.DataFrame:
    """Combine the saved placebo draws with the real scores."""
    draws = pd.read_csv(TABLES / "risk_placebo_draws.csv")
    table = pd.read_csv(TABLES / "risk_comparison.csv")
    rows = []
    for (zone, model), g in draws.groupby(["zone", "model"]):
        prefix, key = model.split("_", 1)
        col = "score vs HAR (%)" if prefix == "vol" else "score vs past-vol logistic (%)"
        real = table[(table.zone == zone) & (table.model == key) &
                     table.target.str.startswith("R-vol" if prefix == "vol" else "R-big")][col].iloc[0]
        rows.append({"zone": zone, "model": model, "draws": len(g), "real score (%)": real,
                     "placebo median (%)": g["score (%)"].median(),
                     "placebo 95th pct (%)": g["score (%)"].quantile(0.95),
                     "share of placebos >= real (%)": 100 * (g["score (%)"] >= real).mean()})
    out = pd.DataFrame(rows)
    out.round(2).to_csv(TABLES / "risk_placebo.csv", index=False)
    return out


def best_models(p: pd.DataFrame) -> tuple[str, str]:
    """Best candidate (not benchmark) for each target, by its primary score."""
    vol = [c for c in p if c.startswith("vol_") and c not in ("vol_actual", "vol_random_walk", "vol_har")]
    big = [c for c in p if c.startswith("big_") and c not in ("big_actual", "big_base_rate", "big_past_vol")]
    return (max(vol, key=lambda c: evaluate_vol(p, c)["score vs HAR (%)"]),
            max(big, key=lambda c: evaluate_big(p, c)["score vs past-vol logistic (%)"]))


def plot(results: dict) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax, (zone, p) in zip(axes, results.items(), strict=True):
        ax.plot(p.index, np.exp(p["vol_actual"]), color="#8A94A6", lw=0.9, label="realised next 20 days")
        ax.plot(p.index, np.exp(p["vol_har"]), color="#1FA2C9", lw=1.3, label="HAR forecast")
        best = max((c for c in p if c.startswith("vol_") and c not in ("vol_actual", "vol_har", "vol_random_walk")),
                   key=lambda c: evaluate_vol(p, c)["score vs HAR (%)"])
        ax.plot(p.index, np.exp(p[best]), color="#0F2147", lw=1.3, label=f"{best.removeprefix('vol_')} forecast")
        ax.set_title(f"{zone}: volatility of daily 2s10s changes, next 20 business days (bp/day)",
                     loc="left", fontsize=11, color="#0F2147", fontweight="bold")
        ax.grid(True, color="#E3E8EF")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=3)
    fig.text(0.99, 0.01, "Out-of-sample walk-forward, weekly, 2010-2022.", ha="right", fontsize=8, color="#8A94A6")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / "risk_forecasts.png", dpi=200)
    plt.close(fig)


def main() -> None:
    rows, results = [], {}
    for zone in ("EUR", "US"):
        data = load_dev(zone)
        p = walk_forward(data)
        p.to_csv(DATA_PROCESSED / f"risk_predictions_{zone}.csv")
        results[zone] = p
        vol_cols = [c for c in p if c.startswith("vol_") and c != "vol_actual"]
        big_cols = [c for c in p if c.startswith("big_") and c != "big_actual"]
        rows += [{"zone": zone, **evaluate_vol(p, c)} for c in vol_cols]
        rows += [{"zone": zone, **evaluate_big(p, c)} for c in big_cols]
        best_vol, best_big = best_models(p)
        calibration(p, best_big).to_csv(TABLES / f"risk_calibration_{zone}.csv")
        print(f"{zone}: {len(p)} out-of-sample weeks, {len(data)} development weeks; "
              f"best candidates: {best_vol}, {best_big}")

    table = pd.DataFrame(rows)
    table.round(3).to_csv(TABLES / "risk_comparison.csv", index=False)
    plot(results)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\nOut-of-sample risk forecasts, 2010-2022 (hold-out 2023-2026 untouched):")
        print(table.set_index(["zone", "target", "model"]).round(2).to_string())
    print("\nSaved: reports/tables/risk_comparison.csv, risk_calibration_*.csv, "
          "data/processed/risk_predictions_*.csv, reports/figures/risk_forecasts.png")


def main_placebo(first: int, last: int) -> None:
    """Placebo draws first..last-1 for the best candidates of each zone; appends to the draws file."""
    path = TABLES / "risk_placebo_draws.csv"
    for zone in ("EUR", "US"):
        p = pd.read_csv(DATA_PROCESSED / f"risk_predictions_{zone}.csv", index_col=0, parse_dates=True)
        for model in best_models(p):
            out = placebo_draws(zone, model, range(first, last))
            out.to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"{zone} {model}: draws {first}-{last - 1} done", flush=True)
    print(placebo_summary().round(2).to_string(index=False))


if __name__ == "__main__":
    if "--placebo" in sys.argv:            # e.g. --placebo 0 10
        i = sys.argv.index("--placebo")
        main_placebo(int(sys.argv[i + 1]), int(sys.argv[i + 2]))
    else:
        main()
