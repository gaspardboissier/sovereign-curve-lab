"""
Step 2 of the pipeline: build the point-in-time daily panel.

Goal: one row per business day, one column per series, where each cell contains
the LAST VALUE THAT WAS KNOWN ON THAT DAY — never a value published later.

How it works, for each series:
1. apply its transform (e.g. 12-month % change), on the reference dates — except for
   first-release series, already transformed inside one published version at download;
2. look at the date each value became available (publication date);
3. on every business day, keep the most recent value already available ("as-of" merge).

Output: data/processed/panel_daily.csv

How to run (project root):
    .venv/bin/python -m src.panel
"""

import pandas as pd

from src.catalogue import CATALOGUE
from src.config import DATA_PROCESSED, DATA_RAW, START_DATE


def apply_transform(df: pd.DataFrame, transform: str | None) -> pd.DataFrame:
    """Compute 12-month % changes ('yoy') or monthly changes ('diff') on reference dates."""
    if transform is None:
        return df
    df = df.sort_values("date").copy()
    months = 12 if transform == "yoy" else 1
    previous = df.set_index("date")["value"].reindex(df["date"] - pd.DateOffset(months=months)).values
    if transform == "yoy":
        df["value"] = (df["value"].values / previous - 1) * 100
    elif transform == "diff":
        df["value"] = df["value"].values - previous
    else:
        raise ValueError(f"unknown transform: {transform}")
    return df.dropna(subset=["value"])


def as_of(calendar: pd.DatetimeIndex, df: pd.DataFrame) -> pd.Series:
    """For each day of the calendar, the latest value already available on that day."""
    known = (df.sort_values(["available", "date"])
               .drop_duplicates("available", keep="last")[["available", "value"]])
    known["available"] = known["available"].astype("datetime64[ns]")
    days = pd.DataFrame({"day": calendar.astype("datetime64[ns]")})
    merged = pd.merge_asof(days, known,
                           left_on="day", right_on="available", direction="backward")
    return pd.Series(merged["value"].values, index=calendar)


def build_panel() -> pd.DataFrame:
    calendar = pd.bdate_range(START_DATE, pd.Timestamp.today().normalize(), name="date")
    columns, last_curve_obs = {}, []
    for series in CATALOGUE:
        path = DATA_RAW / f"{series.name}.csv"
        if not path.exists():
            print(f"  skipped {series.name:<17} (not downloaded)")
            continue
        raw = pd.read_csv(path, parse_dates=["date", "available"])
        if series.name in ("EUR_PAR_10Y", "US_10Y"):
            last_curve_obs.append(raw["date"].max())
        # first-release series arrive already transformed (inside one published version)
        if series.availability != "first_release":
            raw = apply_transform(raw, series.transform)
        columns[series.name] = as_of(calendar, raw)
    panel = pd.DataFrame(columns, index=calendar)
    # Stop at the last day on which BOTH curves have a new observation, so that the last
    # rows never carry a stale curve for one of the two zones.
    if last_curve_obs:
        panel = panel.loc[:min(last_curve_obs)]
    return panel


def main() -> None:
    print("Building the point-in-time daily panel...")
    panel = build_panel()
    panel.to_csv(DATA_PROCESSED / "panel_daily.csv")
    print(f"  {panel.shape[0]} business days x {panel.shape[1]} series "
          f"({panel.index.min():%Y-%m-%d} -> {panel.index.max():%Y-%m-%d})")
    print("  Saved: data/processed/panel_daily.csv")


if __name__ == "__main__":
    main()
