"""
Phase D — First models, evaluated with an expanding-window walk-forward.

Protocol (see revision sheet 6):
- Development sample: Fridays up to end-2022 whose target window also ends before 2023.
  The 2023-2026 hold-out is NOT touched here.
- Walk-forward: for each test year 2010, 2011, ..., 2022, train on all earlier data,
  predict the test year, then move on (models re-estimated once a year).
- Purging: training rows whose 20-day target window overlaps the test year are removed.
- Hyper-parameters (ridge / LASSO penalty) are chosen inside the training data only,
  with time-ordered cross-validation (TimeSeriesSplit, with a 4-week gap).
- Features are standardised inside each model, with means/std of the training data only.

Models compared:
    naive_zero   the slope does not move (random walk)          -> benchmark for R2_oos
    hist_mean    average past change
    momentum     next month repeats the past month
    ols          linear regression on all features
    ridge        penalised regression (L2)
    lasso        penalised regression (L1), sets useless factors to zero
Direction benchmark: "majority" = always predict the most frequent direction in the training data.

Placebo test: LASSO trained on SHUFFLED targets. If the pipeline is sound it must NOT beat
the naive benchmark (otherwise information leaks from somewhere).

Outputs: reports/tables/model_comparison.csv, reports/tables/lasso_coefficients_<zone>.csv,
         data/processed/predictions_<zone>.csv, reports/figures/oos_performance.png

How to run (project root):
    .venv/bin/python -m src.models
"""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED, PROJECT_ROOT
from src.features import FAMILIES

warnings.filterwarnings("ignore", category=ConvergenceWarning)

TABLES = PROJECT_ROOT / "reports" / "tables"
FIGURES = PROJECT_ROOT / "reports" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)

DEV_END = pd.Timestamp("2022-12-31")
TEST_YEARS = range(2010, 2023)
PURGE = pd.Timedelta(days=29)            # 20 business days ~ 28 calendar days
CV = TimeSeriesSplit(n_splits=5, gap=4)  # time-ordered CV, 4-week gap between folds
SEED = 42


def load_dev(zone: str) -> pd.DataFrame:
    table = pd.read_csv(DATA_PROCESSED / f"features_{zone}.csv", index_col=0, parse_dates=True)
    table = table.dropna(subset=["target"])
    return table[table.index <= DEV_END - PURGE]          # target window ends before 2023


def make_models() -> dict:
    alphas_ridge = np.logspace(-2, 4, 30)
    return {
        "ols": make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=alphas_ridge, cv=CV)),
        # 50 penalty values chosen automatically from the training data (scikit-learn default
        # method); "alphas=<int>" is the syntax accepted by recent scikit-learn versions
        "lasso": make_pipeline(StandardScaler(), LassoCV(alphas=50, cv=CV,
                                                          max_iter=20000, random_state=SEED)),
    }


def walk_forward(data: pd.DataFrame, placebo: bool = False):
    """Return out-of-sample predictions (one column per model) and yearly LASSO coefficients."""
    features = list(FAMILIES)
    rng = np.random.default_rng(SEED)
    preds, coefs = [], {}
    for year in TEST_YEARS:
        test_start = pd.Timestamp(f"{year}-01-01")
        train = data[data.index < test_start - PURGE]      # purging
        test = data[(data.index >= test_start) & (data.index < pd.Timestamp(f"{year + 1}-01-01"))]
        if test.empty:
            continue
        X_tr, y_tr, X_te = train[features], train["target"].values, test[features]
        if placebo:
            y_tr = rng.permutation(y_tr)

        p = pd.DataFrame(index=test.index)
        p["actual"] = test["target"]
        p["naive_zero"] = 0.0
        p["hist_mean"] = y_tr.mean()
        p["momentum"] = test["slope_chg_1m"]
        p["majority_sign"] = 1.0 if (y_tr > 0).mean() > 0.5 else -1.0
        for name, model in make_models().items():
            if placebo and name != "lasso":
                continue
            model.fit(X_tr, y_tr)
            p[name] = model.predict(X_te)
            if name == "lasso":
                coefs[year] = pd.Series(model[-1].coef_, index=features)
        preds.append(p)
    return pd.concat(preds), pd.DataFrame(coefs)


def evaluate(p: pd.DataFrame, model: str) -> dict:
    y, f = p["actual"], p[model]
    sse_naive = (y ** 2).sum()
    err = y - f
    out = {"RMSE (bp)": np.sqrt((err ** 2).mean()), "MAE (bp)": err.abs().mean(),
           "R2_oos vs naive (%)": 100 * (1 - (err ** 2).sum() / sse_naive)}
    if model == "majority_sign":          # direction-only rule: size-based metrics are meaningless
        out = {k: np.nan for k in out}
    if model != "naive_zero":
        direction = np.sign(f) if model != "majority_sign" else p["majority_sign"]
        hit = (direction == np.sign(y))
        out["hit ratio (%)"] = 100 * hit.mean()
        strong = f.abs() >= f.abs().quantile(2 / 3) if model not in ("majority_sign", "hist_mean") else None
        out["hit, strongest third (%)"] = 100 * hit[strong].mean() if strong is not None else np.nan
        big = y.abs() > 15
        out["hit, moves > 15 bp (%)"] = 100 * hit[big].mean()
    for label, (a, b) in {"2010-14": (2010, 2014), "2015-19": (2015, 2019), "2020-22": (2020, 2022)}.items():
        sub = p[(p.index.year >= a) & (p.index.year <= b)]
        e = sub["actual"] - sub[model]
        out[f"R2_oos {label} (%)"] = (np.nan if model == "majority_sign" else
                                      100 * (1 - (e ** 2).sum() / (sub["actual"] ** 2).sum()))
    return out


def plot_cumulative(results: dict) -> None:
    """Cumulative SSE(naive) - SSE(model): rising line = model beats the naive benchmark."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    colors = {"lasso": "#0F2147", "ridge": "#1FA2C9", "ols": "#E0A526", "momentum": "#8A94A6"}
    for ax, (zone, p) in zip(axes, results.items()):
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


def main() -> None:
    rows, results = [], {}
    for zone in ("EUR", "US"):
        data = load_dev(zone)
        p, coefs = walk_forward(data)
        p.to_csv(DATA_PROCESSED / f"predictions_{zone}.csv")
        results[zone] = p
        for m in ("naive_zero", "hist_mean", "momentum", "majority_sign", "ols", "ridge", "lasso"):
            rows.append({"zone": zone, "model": m, **evaluate(p, m)})

        # LASSO coefficients on standardised features: average effect and how often selected
        summary = pd.DataFrame({"family": pd.Series(FAMILIES), "mean_coef": coefs.mean(axis=1),
                                "share_years_selected (%)": 100 * (coefs != 0).mean(axis=1)})
        summary.sort_values("mean_coef", key=abs, ascending=False).to_csv(
            TABLES / f"lasso_coefficients_{zone}.csv")

        # placebo: LASSO on shuffled targets
        pp, _ = walk_forward(data, placebo=True)
        rows.append({"zone": zone, "model": "lasso PLACEBO (shuffled y)", **evaluate(pp, "lasso")})

        n = len(p)
        print(f"{zone}: {n} out-of-sample weeks (~{n // 4} independent months), "
              f"{len(data)} development weeks")

    table = pd.DataFrame(rows).set_index(["zone", "model"])
    table.round(2).to_csv(TABLES / "model_comparison.csv")
    plot_cumulative(results)

    cols = ["RMSE (bp)", "R2_oos vs naive (%)", "hit ratio (%)", "hit, strongest third (%)",
            "hit, moves > 15 bp (%)", "R2_oos 2010-14 (%)", "R2_oos 2015-19 (%)", "R2_oos 2020-22 (%)"]
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\nOut-of-sample results, 2010-2022 (hold-out 2023-2026 untouched):")
        print(table[cols].round(1).to_string())
    for zone in ("EUR", "US"):
        c = pd.read_csv(TABLES / f"lasso_coefficients_{zone}.csv", index_col=0)
        print(f"\nLASSO, {zone} — most important factors (standardised coefficients, avg over yearly refits):")
        print(c.head(8).round(2).to_string())
    print("\nSaved: reports/tables/, data/processed/predictions_*.csv, reports/figures/oos_performance.png")


if __name__ == "__main__":
    main()
