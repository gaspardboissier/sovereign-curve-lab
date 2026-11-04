"""
Step 3 of the pipeline: automatic data-quality checks.

Run after every data update. It flags problems that would silently distort
the analysis, so that we look at them BEFORE they reach the models:

1. Download status  : series that failed to download.
2. Staleness        : series whose last observation is too old for their frequency
                      (e.g. a discontinued series that would be forward-filled forever).
3. Extreme jumps    : daily changes above 8 standard deviations (possible data errors,
                      or genuine market events to be aware of).
4. Release lags     : for first-release macro data, publication delay must be positive
                      and plausible (otherwise the point-in-time logic is wrong).
5. Cross-checks     : our U.S. 2s10s vs FRED's own 2s10s series; €STR vs ECB deposit rate;
                      ECB spot vs par yields (convention difference).

Output: printed summary + data/processed/data_quality_report.csv

How to run (project root):
    .venv/bin/python -m src.checks
"""

import pandas as pd

from src.catalogue import CATALOGUE
from src.config import DATA_PROCESSED, DATA_RAW

# Maximum acceptable age of the last observation, in calendar days.
MAX_AGE = {"D": 10, "W": 21, "M": {"first_release": 75, "month_end+1": 100, "month_end+2": 130}}
JUMP_THRESHOLD = 8   # a daily change larger than 8 standard deviations is flagged


def check_series(series, today: pd.Timestamp) -> dict:
    row = {"name": series.name, "family": series.family, "freq": series.freq, "warnings": []}
    path = DATA_RAW / f"{series.name}.csv"
    if not path.exists():
        row["warnings"].append("not downloaded")
        return row
    raw = pd.read_csv(path, parse_dates=["date", "available"])
    row.update(n_obs=len(raw), first=raw["date"].min().date(), last=raw["date"].max().date(),
               min=round(raw["value"].min(), 3), max=round(raw["value"].max(), 3))

    # 2. staleness
    limit = MAX_AGE[series.freq]
    limit = limit[series.availability] if isinstance(limit, dict) else limit
    age = (today - raw["date"].max()).days
    row["age_days"] = age
    if age > limit:
        row["warnings"].append(f"STALE: last obs {age} days old (limit {limit})")

    # 3. extreme jumps (daily series)
    if series.freq == "D" and len(raw) > 100:
        changes = raw.set_index("date")["value"].diff().dropna()
        z = changes / changes.std()
        extreme = z[z.abs() > JUMP_THRESHOLD]
        row["n_extreme_jumps"] = len(extreme)
        if len(extreme):
            worst = z.abs().idxmax()
            row["largest_jump"] = f"{changes[worst]:+.3f} on {worst.date()}"

    # 4. release lags
    if series.availability == "first_release":
        lag = (raw["available"] - raw["date"]).dt.days
        row["release_lag_days"] = f"median {lag.median():.0f}, min {lag.min()}, max {lag.max()}"
        if lag.min() < 0:
            row["warnings"].append("negative release lag (published before reference date?)")
        if lag.median() > 60:
            row["warnings"].append("unusually long median release lag")
    return row


def cross_checks(panel: pd.DataFrame) -> list[str]:
    notes = []
    raw = {n: pd.read_csv(DATA_RAW / f"{n}.csv", parse_dates=["date"]).set_index("date")["value"]
           for n in ("US_2Y", "US_10Y", "US_2S10S_FRED") if (DATA_RAW / f"{n}.csv").exists()}
    if len(raw) == 3:
        # compare on dates where all three series were actually published (no forward-fill)
        ours = (raw["US_10Y"] - raw["US_2Y"]) * 100
        diff = (ours - raw["US_2S10S_FRED"] * 100).abs().dropna()
        flag = "OK" if diff.max() <= 1.01 else "WARNING"
        notes.append(f"[{flag}] U.S. 2s10s: ours vs FRED T10Y2Y on {len(diff)} common dates, "
                     f"max abs diff {diff.max():.2f} bp (rounding allows 1 bp)")
    if {"EUR_ESTR", "EUR_DFR"} <= set(panel):
        spread = ((panel["EUR_ESTR"] - panel["EUR_DFR"]) * 100).dropna()
        spread = spread[spread.index >= "2019-10-01"]
        flag = "OK" if spread.abs().max() < 50 else "WARNING"
        notes.append(f"[{flag}] €STR - DFR since Oct 2019: median {spread.median():.1f} bp, "
                     f"range {spread.min():.1f} to {spread.max():.1f} bp")
    if {"EUR_2Y", "EUR_10Y", "EUR_PAR_2Y", "EUR_PAR_10Y"} <= set(panel):
        spot = (panel["EUR_10Y"] - panel["EUR_2Y"]) * 100
        par = (panel["EUR_PAR_10Y"] - panel["EUR_PAR_2Y"]) * 100
        d = (spot - par).dropna()
        notes.append(f"[INFO] EUR 2s10s spot minus par: mean {d.mean():.1f} bp, "
                     f"max abs {d.abs().max():.1f} bp, correlation of 20-day changes "
                     f"{spot.diff(20).corr(par.diff(20)):.3f}")
    return notes


def main() -> None:
    today = pd.Timestamp.today().normalize()
    rows = [check_series(s, today) for s in CATALOGUE]
    report = pd.DataFrame(rows)
    report["warnings"] = report["warnings"].apply(lambda w: "; ".join(w))
    report.to_csv(DATA_PROCESSED / "data_quality_report.csv", index=False)

    print("\nData-quality report")
    print("=" * 19)
    cols = [c for c in ["name", "n_obs", "last", "age_days", "n_extreme_jumps", "largest_jump",
                        "release_lag_days"] if c in report]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(report[cols].fillna("").to_string(index=False))

    warned = report[report["warnings"] != ""]
    print(f"\nWarnings ({len(warned)}):" if len(warned) else "\nWarnings: none")
    for _, r in warned.iterrows():
        print(f"  - {r['name']}: {r['warnings']}")

    panel_path = DATA_PROCESSED / "panel_daily.csv"
    if panel_path.exists():
        panel = pd.read_csv(panel_path, index_col=0, parse_dates=True)
        print("\nCross-checks:")
        for note in cross_checks(panel):
            print("  " + note)
    print("\nFull report: data/processed/data_quality_report.csv")


if __name__ == "__main__":
    main()
