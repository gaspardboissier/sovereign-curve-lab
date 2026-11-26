"""
Phase D — Linear models, evaluated with an expanding-window walk-forward.

Protocol (see revision sheet 6):
- Development sample: Fridays up to end-2022 whose target window also ends before 2023.
  The 2023-2026 hold-out is NOT touched here.
- Walk-forward: for each test year 2010, 2011, ..., 2022, train on all earlier data,
  predict the test year, then move on (models re-estimated once a year).
- Purging: training rows whose 20-day target window overlaps the test year are removed.
- Hyper-parameters (ridge / LASSO penalty) are chosen inside the training data only, with
  time-ordered cross-validation (TimeSeriesSplit, 4-week gap). The scaler is re-fitted inside
  each validation fold, and both models are tuned on the same criterion (mean squared error).

Models compared:
    naive_zero   the slope does not move (random walk)          -> benchmark for R2_oos
    hist_mean    average past change
    momentum     next month repeats the past month
    majority     always predict the most frequent direction of the training data (direction only)
    ols          linear regression on all features
    ridge        penalised regression (L2)
    lasso        penalised regression (L1), sets useless factors to zero

Statistical tests (overlapping 4-week targets on weekly data -> HAC / Newey-West errors, 8 lags):
    DM t-stat   Diebold-Mariano: is the model's squared error lower than the naive one's?
                (> 1.96: significantly better at 5%; < -1.96: significantly worse)
    PT t-stat   Pesaran-Timmermann-type test: is the predicted direction informative?
                (HAC t-stat of the regression of actual direction on predicted direction)

Placebo test: the same models trained on targets shifted in time (circular shift of at least one
year) — the time structure of the target is kept, but its link with the features is broken.
50 draws give the distribution of R2_oos that "no information" produces; the real model must sit
well above it to claim anything.

Outputs: reports/tables/model_comparison.csv, lasso_coefficients_<zone>.csv, alphas_<zone>.csv,
         placebo_<zone>.csv, data/processed/predictions_<zone>.csv, reports/figures/oos_performance.png

How to run (project root):
    .venv/bin/python -m src.models
"""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED, PROJECT_ROOT
from src.features import FAMILIES

warnings.filterwarnings("ignore", category=ConvergenceWarning)

TABLES = PROJECT_ROOT / "reports" / "tables"
FIGURES = PROJECT_ROOT / "reports" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

DEV_END = pd.Timestamp("2022-12-31")
TEST_YEARS = range(2010, 2023)
PURGE = pd.Timedelta(days=29)            # 20 business days = 28 calendar days in our panel
CV = TimeSeriesSplit(n_splits=5, gap=4)  # time-ordered CV, 4-week gap between folds
GRIDS = {"ridge": np.logspace(-2, 7, 40), "lasso": np.logspace(-3, 1.5, 40)}
NW_LAGS = 8                              # Newey-West lags (targets overlap over 4 weeks)
N_PLACEBO = 50
SEED = 42
ZERO = 1e-8                              # a coefficient below this is "not selected"


def load_dev(zone: str) -> pd.DataFrame:
    table = pd.read_csv(DATA_PROCESSED / f"features_{zone}.csv", index_col=0, parse_dates=True)
    table = table.dropna(subset=["target"])
    return table[table.index <= DEV_END - PURGE]          # target window ends before 2023


def make_models() -> dict:
    """OLS, and ridge / LASSO whose penalty is chosen by time-ordered CV on MSE.
    The scaler sits INSIDE the pipeline that GridSearchCV refits on each fold."""
    def tuned(estimator, grid):
        pipe = Pipeline([("scale", StandardScaler()), ("model", estimator)])
        return GridSearchCV(pipe, {"model__alpha": grid}, cv=CV, scoring="neg_mean_squared_error")
    return {
        "ols": make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": tuned(Ridge(), GRIDS["ridge"]),
        "lasso": tuned(Lasso(max_iter=20000), GRIDS["lasso"]),
    }


def split(data: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows (all earlier data, purged) and test rows (the calendar year) for one refit.
    Purging: a training row dated t has a target window ending at t + 28 days, so rows within
    29 days of the test year are removed — no training target overlaps the test year."""
    test_start = pd.Timestamp(f"{year}-01-01")
    train = data[data.index < test_start - PURGE]
    test = data[(data.index >= test_start) & (data.index < pd.Timestamp(f"{year + 1}-01-01"))]
    return train, test


def walk_forward(data: pd.DataFrame, placebo_shift: int | None = None, only=("ols", "ridge", "lasso")):
    """
    Out-of-sample predictions (one column per model), yearly LASSO coefficients, chosen penalties.
    placebo_shift: if given, the training target is rotated by that many weeks (placebo test).
    """
    features = list(FAMILIES)
    preds, coefs, alphas = [], {}, []
    for year in TEST_YEARS:
        train, test = split(data, year)
        if test.empty:
            continue
        X_tr, y_tr, X_te = train[features], train["target"].values, test[features]
        if placebo_shift is not None:
            y_tr = np.roll(y_tr, placebo_shift % len(y_tr))

        p = pd.DataFrame(index=test.index)
        p["actual"] = test["target"]
        p["naive_zero"] = 0.0
        p["hist_mean"] = y_tr.mean()
        p["momentum"] = test["slope_chg_1m"]
        p["majority"] = 1.0 if (y_tr > 0).mean() > 0.5 else -1.0
        for name, model in make_models().items():
            if name not in only:
                continue
            model.fit(X_tr, y_tr)
            p[name] = model.predict(X_te)
            if name in GRIDS:
                a, grid = model.best_params_["model__alpha"], GRIDS[name]
                alphas.append({"year": year, "model": name, "alpha": a,
                               "on_grid_edge": bool(np.isclose(a, grid[0]) or np.isclose(a, grid[-1]))})
            if name == "lasso":
                coefs[year] = pd.Series(model.best_estimator_[-1].coef_, index=features)
        preds.append(p)
    return pd.concat(preds), pd.DataFrame(coefs), pd.DataFrame(alphas)


# --- statistics ------------------------------------------------------------------------
def long_run_variance(v: np.ndarray, lags: int = NW_LAGS) -> float:
    """Newey-West estimate of the variance of a (centred) series, allowing for autocorrelation."""
    n = len(v)
    s = v @ v / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (v[k:] @ v[:-k]) / n
    return s


def newey_west_t(series, lags: int = NW_LAGS) -> float:
    """t-statistic of the mean of a series, with a Newey-West (HAC) standard error."""
    x = np.asarray(series, dtype=float)
    var = long_run_variance(x - x.mean(), lags)
    return x.mean() / np.sqrt(var / len(x)) if var > 0 else np.nan


def hac_slope_t(y, x, lags: int = NW_LAGS) -> float:
    """HAC t-statistic of b in the regression y = a + b x (b > 0: x is informative on y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0:
        return np.nan                                     # constant forecast: nothing to test
    xc, yc = x - x.mean(), y - y.mean()
    b = (xc @ yc) / (xc @ xc)
    residual = yc - b * xc
    var_b = len(x) * long_run_variance(xc * residual, lags) / (xc @ xc) ** 2
    return b / np.sqrt(var_b)


def r2_oos(y: pd.Series, f: pd.Series) -> float:
    """1 - SSE(model) / SSE(no-change forecast), in %."""
    return 100 * (1 - ((y - f) ** 2).sum() / (y ** 2).sum())


def evaluate(p: pd.DataFrame, model: str) -> dict:
    y, f = p["actual"], p[model]
    size_based = model != "majority"                      # majority predicts a direction only
    err = y - f
    out = {"RMSE (bp)": np.sqrt((err ** 2).mean()) if size_based else np.nan,
           "R2_oos vs naive (%)": r2_oos(y, f) if size_based else np.nan,
           "DM t-stat": newey_west_t(y ** 2 - err ** 2) if size_based and model != "naive_zero" else np.nan}
    if model != "naive_zero":
        moving = y != 0                                   # exact 0 bp moves have no direction
        direction = np.sign(f)
        hit = (direction == np.sign(y))[moving]
        out["hit ratio (%)"] = 100 * hit.mean()
        out["base rate (%)"] = 100 * max((y[moving] > 0).mean(), (y[moving] < 0).mean())
        out["PT t-stat"] = hac_slope_t((y[moving] > 0).astype(float), (f[moving] > 0).astype(float))
        if model not in ("majority", "hist_mean"):
            # strongest third of the predictions, threshold from PAST predictions only
            threshold = f.abs().expanding().quantile(2 / 3).shift(1)
            strong = (f.abs() >= threshold)[moving]
            out["hit, strongest third (%)"] = 100 * hit[strong].mean()
        big = (y.abs() > 15)[moving]
        out["hit, moves > 15 bp (%)"] = 100 * hit[big].mean()
    periods = {"2010-14": (2010, 2014), "2015-19": (2015, 2019), "2020-22": (2020, 2022),
               "2012-22": (2012, 2022)}                   # 2012-22: robustness (NFCI real-time from 2011)
    for label, (a, b) in periods.items():
        sub = p[(p.index.year >= a) & (p.index.year <= b)]
        out[f"R2_oos {label} (%)"] = r2_oos(sub["actual"], sub[model]) if size_based else np.nan
    return out


def placebo(data: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """R2_oos of ridge and LASSO over N_PLACEBO circular shifts of the training target."""
    rng = np.random.default_rng(SEED)
    shifts = [int(s) for s in rng.integers(52, 10_000, N_PLACEBO)]   # >= 1 year; reduced modulo n

    def one_draw(draw: int, shift: int) -> dict:
        warnings.filterwarnings("ignore", category=ConvergenceWarning)   # parallel workers start fresh
        pp, _, _ = walk_forward(data, placebo_shift=shift, only=("ridge", "lasso"))
        return {"draw": draw, "shift": shift, **{m: r2_oos(pp["actual"], pp[m]) for m in ("ridge", "lasso")}}

    # the draws are independent: run them in parallel on all processor cores
    out = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one_draw)(d, s) for d, s in enumerate(shifts)))
    for m in ("ridge", "lasso"):
        real_r2 = r2_oos(real["actual"], real[m])
        out[f"{m}_real"] = real_r2
    return out


def plot_cumulative(results: dict) -> None:
    """Cumulative SSE(naive) - SSE(model): rising line = model beats the naive benchmark."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    colors = {"lasso": "#0F2147", "ridge": "#1FA2C9", "ols": "#E0A526", "momentum": "#8A94A6"}
    for ax, (zone, p) in zip(axes, results.items(), strict=True):
        for m, c in colors.items():
            gain = (p["actual"] ** 2 - (p["actual"] - p[m]) ** 2).cumsum()
            ax.plot(gain.index, gain / 1000, color=c, lw=1.4, label=m)
        ax.axhline(0, color="#1C2B4A", lw=0.8)
        ax.set_title(f"{zone}: cumulative gain vs naive benchmark", loc="left", fontsize=11,
                     color="#0F2147", fontweight="bold")
        ax.set_ylabel("cumulative SSE reduction (thousand bp²)")
        ax.grid(True, color="#E3E8EF")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.text(0.99, 0.01, "Out-of-sample walk-forward, weekly, 2010-2022. Rising = model beats 'no change'.",
             ha="right", fontsize=8, color="#8A94A6")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / "oos_performance.png", dpi=200)
    plt.close(fig)


def main(run_placebo: bool = True) -> None:
    rows, results = [], {}
    for zone in ("EUR", "US"):
        data = load_dev(zone)
        p, coefs, alphas = walk_forward(data)
        p.to_csv(DATA_PROCESSED / f"predictions_{zone}.csv")
        alphas.to_csv(TABLES / f"alphas_{zone}.csv", index=False)
        results[zone] = p
        for m in ("naive_zero", "hist_mean", "momentum", "majority", "ols", "ridge", "lasso"):
            rows.append({"zone": zone, "model": m, **evaluate(p, m)})

        # LASSO coefficients on standardised features: factors SELECTED IN-SAMPLE (not "drivers":
        # the LASSO has no out-of-sample skill). Years where it keeps no factor at all are counted.
        selected = coefs.abs() > ZERO
        summary = pd.DataFrame({"family": pd.Series(FAMILIES), "mean_coef": coefs.mean(axis=1),
                                "share_years_selected (%)": 100 * selected.mean(axis=1)})
        summary.sort_values("mean_coef", key=abs, ascending=False).to_csv(
            TABLES / f"lasso_coefficients_{zone}.csv")
        empty_years = [y for y in coefs.columns if not selected[y].any()]

        n = len(p)
        print(f"{zone}: {n} out-of-sample weeks (~{n // 4} independent months), {len(data)} development weeks")
        print(f"  LASSO keeps no factor (forecast = historical mean) in {len(empty_years)}/{coefs.shape[1]} "
              f"years: {empty_years}")
        edge = alphas[alphas["on_grid_edge"]]
        print(f"  penalties on a grid edge: {len(edge)} of {len(alphas)} "
              f"{edge[['year', 'model', 'alpha']].to_dict('records') if len(edge) else ''}")
        # (an upper-edge ridge penalty shrinks every coefficient to ~0: the forecast is then the
        #  historical mean within 0.01 bp, so a wider grid could not change the predictions)

        if run_placebo:
            pl = placebo(data, p)
            pl.to_csv(TABLES / f"placebo_{zone}.csv", index=False)
            for m in ("ridge", "lasso"):
                real = pl[f"{m}_real"].iloc[0]
                rows.append({"zone": zone, "model": f"{m} PLACEBO (median of {N_PLACEBO})",
                             "R2_oos vs naive (%)": pl[m].median(),
                             "placebo 95th pct (%)": pl[m].quantile(0.95),
                             "share of placebos >= real (%)": 100 * (pl[m] >= real).mean()})

    table = pd.DataFrame(rows).set_index(["zone", "model"])
    table.round(2).to_csv(TABLES / "model_comparison.csv")
    plot_cumulative(results)

    cols = [c for c in ["R2_oos vs naive (%)", "DM t-stat", "hit ratio (%)", "base rate (%)", "PT t-stat",
                        "hit, strongest third (%)", "R2_oos 2010-14 (%)", "R2_oos 2015-19 (%)",
                        "R2_oos 2020-22 (%)", "R2_oos 2012-22 (%)", "placebo 95th pct (%)",
                        "share of placebos >= real (%)"] if c in table]
    with pd.option_context("display.width", 300, "display.max_columns", 20):
        print("\nOut-of-sample results, 2010-2022 (hold-out 2023-2026 untouched):")
        print(table[cols].round(1).to_string())
    for zone in ("EUR", "US"):
        c = pd.read_csv(TABLES / f"lasso_coefficients_{zone}.csv", index_col=0)
        print(f"\nLASSO, {zone} — factors selected in-sample (standardised coefficients, avg over yearly refits):")
        print(c.head(8).round(2).to_string())
    print("\nSaved: reports/tables/, data/processed/predictions_*.csv, reports/figures/oos_performance.png")


if __name__ == "__main__":
    main()
