"""
Research addendum R6 (phase-e-plan.md, addendum 2, written before running): a neural network
(course session 6) for the 1-month slope change.

MLPRegressor on the 26 standardised features. Configuration chosen each year by time-ordered CV
inside the training data: hidden layers (16) or (32, 16); L2 penalty 0.001 / 0.1 / 10; early
stopping; Adam. Forecast = average of 5 networks (selected configuration, 5 random seeds).
Same walk-forward, purge, evaluation and hold-out as phase D.

Output: reports/tables/neural.csv, data/processed/neural_predictions_<zone>.csv

How to run (project root):
    .venv/bin/python -m src.neural
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED
from src.features import FAMILIES
from src.models import CV, SEED, TABLES, TEST_YEARS, evaluate, load_dev, split

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # small-penalty fits
warnings.filterwarnings("ignore", category=UserWarning)          # library notices (xgboost, joblib)
GRID = {"model__hidden_layer_sizes": [(16,), (32, 16)], "model__alpha": [0.001, 0.1, 10.0]}
SEEDS = 5


def network(seed: int) -> Pipeline:
    return Pipeline([("scale", StandardScaler()),
                     ("model", MLPRegressor(early_stopping=True, validation_fraction=0.15, max_iter=2000,
                                            n_iter_no_change=20, random_state=seed))])


def walk_forward(data: pd.DataFrame) -> pd.DataFrame:
    X = list(FAMILIES)
    out = []
    for year in TEST_YEARS:
        tr, te = split(data, year)
        search = GridSearchCV(network(SEED), GRID, cv=CV, scoring="neg_mean_squared_error").fit(tr[X], tr["target"])
        best = search.best_estimator_
        forecasts = []
        for k in range(SEEDS):
            net = clone(best).set_params(model__random_state=SEED + k)
            forecasts.append(net.fit(tr[X], tr["target"]).predict(te[X]))
        out.append(pd.DataFrame({"actual": te["target"], "naive_zero": 0.0, "mlp": np.mean(forecasts, axis=0),
                                 "config": str(search.best_params_)}, index=te.index))
    return pd.concat(out)


def main() -> None:
    rows = []
    for zone in ("EUR", "US"):
        p = walk_forward(load_dev(zone))
        p.to_csv(DATA_PROCESSED / f"neural_predictions_{zone}.csv")
        rows.append({"zone": zone, "model": "mlp", **evaluate(p, "mlp")})
        print(zone, "configurations chosen:", p.groupby(p.index.year)["config"].first().value_counts().to_dict(),
              flush=True)
    table = pd.DataFrame(rows)
    table.round(3).to_csv(TABLES / "neural.csv", index=False)
    cols = ["zone", "R2_oos vs naive (%)", "DM t-stat", "hit ratio (%)", "base rate (%)", "PT t-stat",
            "R2_oos 2012-22 (%)"]
    print(table[cols].round(2).to_string(index=False))
    print("Saved: reports/tables/neural.csv, data/processed/neural_predictions_*.csv")


if __name__ == "__main__":
    main()
