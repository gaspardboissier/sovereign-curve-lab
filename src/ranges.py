"""
Research addendum R5 (phase-e-plan.md, addendum 2, written before running):
calibrated ranges for the 1-month slope change (split conformal prediction).

    centre = forward-implied change (the best point forecast found)
    scale  = HAR forecast of daily volatility x sqrt(20)
    normalised error = (actual - centre) / scale
For each test year, the 80% and 90% quantiles of |normalised error| over PAST out-of-sample weeks
only (purged) give the interval: centre +/- q x scale. Compared with constant-width intervals
(quantiles of |actual - centre| over the same past weeks). 2010 serves only as history, so
coverage is measured on 2011-2022.

Output: reports/tables/ranges.csv

How to run (project root):
    .venv/bin/python -m src.ranges
"""

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED
from src.models import PURGE, TABLES

LEVELS = (0.8, 0.9)


def inputs(zone: str) -> pd.DataFrame:
    v = pd.read_csv(DATA_PROCESSED / f"variants_predictions_{zone}.csv", index_col=0, parse_dates=True)
    r = pd.read_csv(DATA_PROCESSED / f"risk_predictions_{zone}.csv", index_col=0, parse_dates=True)
    d = v[["actual", "forward_implied"]].join(np.exp(r["vol_har"]).rename("vol"), how="inner").dropna()
    d["scale"] = d["vol"] * np.sqrt(20)
    d["err"] = d["actual"] - d["forward_implied"]
    d["norm_err"] = d["err"] / d["scale"]
    return d


def calibrate(d: pd.DataFrame, cutoff: pd.Timestamp, levels=LEVELS) -> dict:
    """Quantiles of |normalised error| over out-of-sample weeks whose target is known at `cutoff`
    (week + purge <= cutoff). Used by the website: today's range = centre +/- q x scale."""
    past = d[d.index <= cutoff - PURGE]
    return {level: float(np.quantile(past["norm_err"].abs(), level)) for level in levels}


def evaluate(d: pd.DataFrame) -> list:
    rows = []
    for level in LEVELS:
        out = []
        for year in range(2011, 2023):
            start = pd.Timestamp(f"{year}-01-01")
            past = d[d.index < start - PURGE]
            test = d[d.index.year == year].copy()
            q_adapt = np.quantile(past["norm_err"].abs(), level)
            q_const = np.quantile(past["err"].abs(), level)
            test["in_adaptive"] = test["err"].abs() <= q_adapt * test["scale"]
            test["in_constant"] = test["err"].abs() <= q_const
            test["width_adaptive"] = 2 * q_adapt * test["scale"]
            test["width_constant"] = 2 * q_const
            test["volatile"] = test["vol"] > past["vol"].quantile(2 / 3)    # past-only threshold
            out.append(test)
        t = pd.concat(out)
        for regime, g in (("all weeks", t), ("calm weeks", t[~t["volatile"]]), ("volatile weeks", t[t["volatile"]])):
            rows.append({"level (%)": int(level * 100), "weeks": regime, "n": len(g),
                         "coverage adaptive (%)": 100 * g["in_adaptive"].mean(),
                         "coverage constant (%)": 100 * g["in_constant"].mean(),
                         "avg width adaptive (bp)": g["width_adaptive"].mean(),
                         "avg width constant (bp)": g["width_constant"].mean()})
    return rows


def main() -> None:
    rows = []
    for zone in ("EUR", "US"):
        rows += [{"zone": zone, **r} for r in evaluate(inputs(zone))]
    table = pd.DataFrame(rows)
    table.round(2).to_csv(TABLES / "ranges.csv", index=False)
    print("Calibrated ranges for the 1-month 2s10s change, out of sample 2011-2022:")
    print(table.round(1).to_string(index=False))
    print("\nSaved: reports/tables/ranges.csv")


if __name__ == "__main__":
    main()
