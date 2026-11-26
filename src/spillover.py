"""
Research addendum R4 (phase-e-plan.md, addendum 2, written before running):
next-day spillover from the U.S. curve to the euro-area curve.

The U.S. close comes about 5 hours after the European close. Does the U.S. move of day t,
part of which happens after Europe has closed, show up in the euro 2s10s the next day?

    dEUR(t -> t+1) = a + b1 dUS_2s10s(t) + b2 dUS_10y(t) + b3 dEUR(t-1 -> t) + error

Walk-forward out of sample 2010-2022 (yearly OLS refit). This measures how information travels
between markets; it is not a trading rule (the euro market reacts at its open, before the close
used here).

Output: reports/tables/spillover.csv

How to run (project root):
    .venv/bin/python -m src.spillover
"""

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED
from src.expectations import ols_hac
from src.features import slopes
from src.models import DEV_END, TABLES, TEST_YEARS, newey_west_t, r2_oos

REGRESSORS = ["us_slope_chg", "us_10y_chg", "eur_slope_chg"]


def daily_table(panel: pd.DataFrame) -> pd.DataFrame:
    s = slopes(panel)
    d = pd.DataFrame({"us_slope_chg": s["US"].diff(), "us_10y_chg": panel["US_10Y"].diff() * 100,
                      "eur_slope_chg": s["EUR"].diff()})
    d["target"] = d["eur_slope_chg"].shift(-1)                 # tomorrow's euro move
    return d.dropna()


def development_rows(d: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Days whose target (the move from t to the next business day) ends in 2022 at the latest."""
    last_2022 = calendar[calendar <= DEV_END][-1]
    return d[d.index < last_2022]


def fit(d: pd.DataFrame, cutoff: pd.Timestamp) -> np.ndarray:
    """OLS coefficients (const + REGRESSORS) on days whose next-day target is known at `cutoff`."""
    tr = d[d.index < cutoff]                 # target of day t is the move t -> t+1 <= cutoff
    X = np.column_stack([np.ones(len(tr)), tr[REGRESSORS]])
    return np.linalg.lstsq(X, tr["target"].values, rcond=None)[0]


def main() -> None:
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    d = daily_table(panel)
    d = development_rows(d, panel.index)
    preds = []
    for year in TEST_YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        tr = d[d.index < start - pd.Timedelta(days=3)]
        te = d[(d.index >= start) & (d.index < pd.Timestamp(f"{year + 1}-01-01"))]
        X = np.column_stack([np.ones(len(tr)), tr[REGRESSORS]])
        beta = np.linalg.lstsq(X, tr["target"].values, rcond=None)[0]
        f = np.column_stack([np.ones(len(te)), te[REGRESSORS]]) @ beta
        preds.append(pd.DataFrame({"actual": te["target"], "forecast": f}, index=te.index))
    p = pd.concat(preds)
    moving = p["actual"] != 0
    hit = (np.sign(p.loc[moving, "forecast"]) == np.sign(p.loc[moving, "actual"])).mean()
    base = max((p.loc[moving, "actual"] > 0).mean(), (p.loc[moving, "actual"] < 0).mean())
    full = d[d.index >= "2005-01-01"]
    rows = [{"model": "full-sample coefficients 2005-2022 (in sample)", **{
        f"{k}": v for k, v in zip(["const"] + REGRESSORS,
                                  np.linalg.lstsq(np.column_stack([np.ones(len(full)), full[REGRESSORS]]),
                                                  full["target"].values, rcond=None)[0], strict=True)}}]
    single = ols_hac(full["target"].values, full["us_slope_chg"].values, 5)
    out = {"days out of sample": len(p), "R2oos vs no change (%)": r2_oos(p["actual"], p["forecast"]),
           "DM t": newey_west_t(p["actual"] ** 2 - (p["actual"] - p["forecast"]) ** 2, 5),
           "hit ratio (%)": 100 * hit, "base rate (%)": 100 * base,
           "in-sample beta on U.S. slope change alone": single["beta"], "its t-stat": single["t(beta=0)"]}
    table = pd.DataFrame([out]).round(3)
    table.to_csv(TABLES / "spillover.csv", index=False)
    print("Next-day U.S. -> euro 2s10s spillover, out of sample 2010-2022:")
    print(table.T.to_string(header=False))
    print("\n", pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nSaved: reports/tables/spillover.csv")


if __name__ == "__main__":
    main()
