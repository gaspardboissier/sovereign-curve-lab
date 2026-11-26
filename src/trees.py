"""
Phase E, track D — Tree models and a direction model for the one-month slope change.

Pre-registered plan (project doc phase-e-plan.md, fixed 9 Nov 2026); grids fixed 26 Nov 2026
before the first run. Same target, data, walk-forward, purge, hold-out and tests as src/models.py.

    random_forest  RandomForestRegressor on the 26 features (depth / leaf size chosen by CV)
    xgboost        XGBRegressor on the 26 features (depth / learning rate chosen by CV)
    direction      L2-logistic model of P(steepening), penalty chosen by CV on the Brier score;
                   compared with the training base rate (hit ratio vs base rate, Pesaran-
                   Timmermann-type test, Brier skill score, AUC)

Outputs: reports/tables/trees_comparison.csv, data/processed/trees_predictions_<zone>.csv

How to run (project root):
    .venv/bin/python -m src.trees
"""

import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import DATA_PROCESSED
from src.features import FAMILIES
from src.models import CV, SEED, TABLES, TEST_YEARS, evaluate, hac_slope_t, load_dev, newey_west_t, split

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # small-penalty fits
warnings.filterwarnings("ignore", category=UserWarning)          # library notices (xgboost, joblib)

GRID_RF = {"model__max_depth": [3, 6], "model__min_samples_leaf": [20, 50]}
GRID_XGB = {"model__max_depth": [2, 3], "model__learning_rate": [0.03, 0.1]}
GRID_LOGIT = {"model__C": np.logspace(-4, 1, 25)}


def tuned(estimator, grid, scoring):
    return GridSearchCV(Pipeline([("scale", StandardScaler()), ("model", estimator)]), grid,
                        cv=CV, scoring=scoring, n_jobs=1)


def walk_forward(data: pd.DataFrame, placebo_shift: int | None = None, direction_only: bool = False) -> pd.DataFrame:
    features = list(FAMILIES)
    out = []
    for year in TEST_YEARS:
        train, test = split(data, year)
        X_tr, X_te, y = train[features], test[features], train["target"].values
        if placebo_shift is not None:
            y = np.roll(y, placebo_shift % len(y))
        up = (y > 0).astype(int)
        p = pd.DataFrame(index=test.index)
        p["actual"] = test["target"]
        p["base_rate_up"] = up.mean()
        mse = "neg_mean_squared_error"
        if direction_only:
            p["direction_prob_up"] = tuned(LogisticRegression(max_iter=5000), GRID_LOGIT, "neg_brier_score"
                                           ).fit(X_tr, up).predict_proba(X_te)[:, 1]
            out.append(p)
            continue
        p["random_forest"] = tuned(RandomForestRegressor(n_estimators=300, max_features=0.33, random_state=SEED,
                                                         n_jobs=1), GRID_RF, mse).fit(X_tr, y).predict(X_te)
        p["xgboost"] = tuned(XGBRegressor(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                                          random_state=SEED, n_jobs=1, verbosity=0), GRID_XGB, mse
                             ).fit(X_tr, y).predict(X_te)
        p["direction_prob_up"] = tuned(LogisticRegression(max_iter=5000), GRID_LOGIT, "neg_brier_score"
                                       ).fit(X_tr, up).predict_proba(X_te)[:, 1]
        out.append(p)
    return pd.concat(out)


def evaluate_direction(p: pd.DataFrame) -> dict:
    moving = p["actual"] != 0
    y = (p.loc[moving, "actual"] > 0).astype(float)
    f, base = p.loc[moving, "direction_prob_up"], p.loc[moving, "base_rate_up"]
    hit = ((f > 0.5).astype(float) == y)
    b, b_base = (f - y) ** 2, (base - y) ** 2
    return {"model": "direction (logistic)",
            "hit ratio (%)": 100 * hit.mean(),
            "base rate (%)": 100 * max(y.mean(), 1 - y.mean()),
            "PT t-stat": hac_slope_t(y.values, (f > 0.5).astype(float).values),
            "Brier skill vs base rate (%)": 100 * (1 - b.sum() / b_base.sum()),
            "DM t vs base rate (Brier)": newey_west_t(b_base - b),
            "AUC": roc_auc_score(y, f)}


def placebo_direction(zone: str, n: int = 50) -> pd.DataFrame:
    """Direction model re-run on circularly shifted training targets (>= 1 year), scored against the
    REAL training base rate. Run because the U.S. direction model beat the base rate (Brier, DM t > 1.96)."""
    data = load_dev(zone)
    real = pd.read_csv(DATA_PROCESSED / f"trees_predictions_{zone}.csv", index_col=0, parse_dates=True)
    shifts = [int(x) for x in np.random.default_rng(SEED).integers(52, 10_000, n)]

    def one(shift):
        warnings.filterwarnings("ignore", category=ConvergenceWarning)   # workers start fresh
        warnings.filterwarnings("ignore", category=UserWarning)
        p = real.copy()
        p["direction_prob_up"] = walk_forward(data, placebo_shift=shift, direction_only=True)["direction_prob_up"]
        return evaluate_direction(p)["Brier skill vs base rate (%)"]
    draws = Parallel(n_jobs=-1)(delayed(one)(s) for s in shifts)
    out = pd.DataFrame({"zone": zone, "shift": shifts, "Brier skill vs base rate (%)": draws})
    out.to_csv(TABLES / f"trees_placebo_direction_{zone}.csv", index=False)
    return out


def main() -> None:
    rows = []
    for zone in ("EUR", "US"):
        p = walk_forward(load_dev(zone))
        p.to_csv(DATA_PROCESSED / f"trees_predictions_{zone}.csv")
        for m in ("random_forest", "xgboost"):
            rows.append({"zone": zone, "model": m, **evaluate(p, m)})
        rows.append({"zone": zone, **evaluate_direction(p)})
    table = pd.DataFrame(rows)
    table.round(3).to_csv(TABLES / "trees_comparison.csv", index=False)
    cols = ["zone", "model", "R2_oos vs naive (%)", "DM t-stat", "hit ratio (%)", "base rate (%)", "PT t-stat",
            "Brier skill vs base rate (%)", "DM t vs base rate (Brier)", "AUC", "R2_oos 2012-22 (%)"]
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("Out-of-sample, 2010-2022 (hold-out untouched):")
        print(table[[c for c in cols if c in table]].round(2).to_string(index=False))
    print("\nSaved: reports/tables/trees_comparison.csv, data/processed/trees_predictions_*.csv")


if __name__ == "__main__":
    if "--placebo-direction" in sys.argv:
        zone = sys.argv[sys.argv.index("--placebo-direction") + 1]
        d = placebo_direction(zone)
        real = evaluate_direction(pd.read_csv(DATA_PROCESSED / f"trees_predictions_{zone}.csv",
                                              index_col=0, parse_dates=True))["Brier skill vs base rate (%)"]
        x = d["Brier skill vs base rate (%)"]
        print(f"{zone} direction model: real Brier skill {real:.2f}%, placebo median {x.median():.2f}%, "
              f"95th pct {x.quantile(0.95):.2f}%, share of placebos >= real {100 * (x >= real).mean():.0f}%")
    else:
        main()
