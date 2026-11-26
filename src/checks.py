"""
Step 3 of the pipeline: the data contract — automated checks run after every data update.

Principle: zero errors cannot be guaranteed (sources revise, move or discontinue series),
but no error may pass silently. Every check has a level:
    CRITICAL  the data cannot be trusted -> the pipeline stops, nothing is published
    WARNING   worth looking at, but not blocking
Problems on series used by the model (catalogue: use_in_model=True) are critical;
problems on other series are warnings.

Checks
1. Download      : series missing.
2. Bounds        : values outside the plausible range declared in the catalogue.
3. Staleness     : last observation too old for the series' frequency (e.g. a discontinued
                   series that would otherwise be carried forward forever).
4. Release lags  : first-release data must be published after, and not long after, its period.
5. Extreme jumps : daily moves above 8 standard deviations (warning: usually real events).
6. Cross-source  : the same quantity computed two independent ways must agree
                   (our U.S. 2s10s vs FRED's; our first-release CPI / IP 12-month changes vs
                   FRED's own computation; ECB vs Federal Reserve EURUSD; €STR vs ECB deposit
                   rate; EUR spot vs par slope).
7. Real-time share: how much of each model series is truly point-in-time (information).

Outputs: printed report, data/processed/data_quality_report.csv,
         data/processed/data_status.json (read by the website), exit status.

How to run (project root):
    .venv/bin/python -m src.checks
"""

import json
import sys

import pandas as pd

from src.catalogue import CATALOGUE
from src.config import DATA_PROCESSED, DATA_RAW
from src.panel import apply_transform

# Maximum acceptable age of the last observation, in calendar days.
MAX_AGE = {"D": 10, "W": 21, "M": {"first_release": 75, "month_end+1": 100, "month_end+2": 130}}
JUMP_THRESHOLD = 8   # a daily change larger than 8 standard deviations is reported


def load_raw(name: str) -> pd.DataFrame | None:
    path = DATA_RAW / f"{name}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["date", "available"])


def check_series(series, today: pd.Timestamp) -> tuple[dict, list]:
    """Checks 1-5 and 7 for one series. Returns a report row and a list of (level, message)."""
    level = "CRITICAL" if series.use_in_model else "WARNING"
    issues = []
    row = {"name": series.name, "family": series.family, "freq": series.freq,
           "use_in_model": series.use_in_model}
    raw = load_raw(series.name)
    if raw is None:
        return row, [(level, f"{series.name}: not downloaded")]
    # Bounds are stated for the quantity the model uses (e.g. a 12-month % change, not the
    # index level): apply the transform first, exactly as the panel does.
    if series.transform and series.availability != "first_release":
        raw = apply_transform(raw, series.transform)

    row.update(n_obs=len(raw), first=raw["date"].min().date(), last=raw["date"].max().date(),
               min=round(raw["value"].min(), 3), max=round(raw["value"].max(), 3))

    # 2. bounds
    if series.bounds:
        lo, hi = series.bounds
        bad = raw[(raw["value"] < lo) | (raw["value"] > hi)]
        if len(bad):
            first_bad = bad.iloc[0]
            issues.append((level, f"{series.name}: {len(bad)} values outside [{lo}, {hi}], "
                                  f"e.g. {first_bad['value']:.3f} on {first_bad['date']:%Y-%m-%d}"))

    # 3. staleness
    limit = MAX_AGE[series.freq]
    limit = limit[series.availability] if isinstance(limit, dict) else limit
    age = (today - raw["date"].max()).days
    row["age_days"] = age
    if age > limit:
        issues.append((level, f"{series.name}: last observation {age} days old (limit {limit})"))

    # 4. release lags (true first releases only)
    if series.availability == "first_release" and "real_time" in raw:
        rt = raw[raw["real_time"]]
        lag = (rt["available"] - rt["date"]).dt.days
        row["release_lag_days"] = f"median {lag.median():.0f}, min {lag.min()}, max {lag.max()}"
        if (lag < 0).any():
            issues.append((level, f"{series.name}: published before its reference period"))

    # 5. extreme jumps (information: usually genuine market events)
    if series.freq == "D" and len(raw) > 100:
        changes = raw.set_index("date")["value"].diff().dropna()
        z = changes / changes.std()
        row["n_extreme_jumps"] = int((z.abs() > JUMP_THRESHOLD).sum())
        worst = z.abs().idxmax()
        row["largest_jump"] = f"{changes[worst]:+.3f} on {worst.date()}"

    # 7. real-time share
    if "real_time" in raw:
        row["share_real_time"] = round(float(raw["real_time"].mean()), 3)
    return row, issues


def _aligned(a: str, b: str) -> pd.DataFrame | None:
    ra, rb = load_raw(a), load_raw(b)
    if ra is None or rb is None:
        return None
    return pd.concat([ra.set_index("date")["value"].rename(a),
                      rb.set_index("date")["value"].rename(b)], axis=1, join="inner").dropna()


def cross_checks() -> tuple[list, list]:
    """Check 6. Returns (notes for the report, list of (level, message))."""
    notes, issues = [], []

    def record(ok: bool, critical: bool, text: str):
        flag = "OK" if ok else ("CRITICAL" if critical else "WARNING")
        notes.append(f"[{flag}] {text}")
        if not ok:
            issues.append(("CRITICAL" if critical else "WARNING", text))

    # U.S. 2s10s: ours vs FRED's (raw series, common dates only)
    us = _aligned("US_2Y", "US_10Y")
    fred = load_raw("US_2S10S_FRED")
    if us is not None and fred is not None:
        ours = ((us["US_10Y"] - us["US_2Y"]) * 100).rename("ours")
        both = pd.concat([ours, fred.set_index("date")["value"] * 100], axis=1, join="inner").dropna()
        diff = (both["ours"] - both["value"]).abs()
        record(diff.max() <= 1.01, True,
               f"U.S. 2s10s ours vs FRED T10Y2Y: max abs diff {diff.max():.2f} bp on {len(diff)} dates "
               f"(rounding allows 1 bp)")

    # First-release 12-month changes vs FRED's own computation on the latest version.
    # Differences come only from revisions: they must stay small. A computation error
    # (e.g. mixing versions with different base years) produces gaps of several points.
    for ours, latest, med_max, abs_max in (("US_CPI_YOY", "US_CPI_YOY_LATEST", 0.15, 1.0),
                                           ("US_CORE_YOY", "US_CORE_YOY_LATEST", 0.15, 1.0),
                                           ("US_IP_YOY", "US_IP_YOY_LATEST", 1.0, 4.0)):
        both = _aligned(ours, latest)
        if both is None or both.empty:
            continue
        d = (both[ours] - both[latest]).abs()
        record(d.median() <= med_max and d.max() <= abs_max, True,
               f"{ours} (first release) vs FRED's latest computation: median abs diff {d.median():.2f} pp "
               f"(limit {med_max}), max {d.max():.2f} pp on {d.idxmax():%Y-%m} (limit {abs_max})")

    # EURUSD: ECB reference rate (14:15 CET) vs Federal Reserve noon buying rate (New York)
    fx = _aligned("EURUSD", "EURUSD_FRED")
    if fx is not None and not fx.empty:
        rel = ((fx["EURUSD"] / fx["EURUSD_FRED"] - 1).abs() * 100)
        record(rel.median() <= 0.3 and rel.max() <= 3.0, True,
               f"EURUSD ECB vs Federal Reserve: median abs diff {rel.median():.2f}%, max {rel.max():.2f}% "
               f"(different fixing times; limits 0.3% / 3%)")

    # €STR vs ECB deposit rate since Oct 2019 (excess liquidity: €STR a few bp below)
    es = _aligned("EUR_ESTR", "EUR_DFR")
    if es is not None and not es.empty:
        spread = (es["EUR_ESTR"] - es["EUR_DFR"]) * 100
        record(spread.between(-50, 10).all(), False,
               f"€STR minus deposit rate: median {spread.median():.1f} bp, range {spread.min():.1f} to "
               f"{spread.max():.1f} bp (expected within -50 / +10)")

    # EUR spot vs par 2s10s: same curve, two conventions
    sp = _aligned("EUR_2Y", "EUR_10Y")
    pa = _aligned("EUR_PAR_2Y", "EUR_PAR_10Y")
    if sp is not None and pa is not None:
        both = pd.concat([((sp["EUR_10Y"] - sp["EUR_2Y"]) * 100).rename("spot"),
                          ((pa["EUR_PAR_10Y"] - pa["EUR_PAR_2Y"]) * 100).rename("par")],
                         axis=1, join="inner").dropna()
        d = (both["spot"] - both["par"]).abs()
        record(d.max() <= 30, False,
               f"EUR 2s10s spot vs par: mean abs diff {d.mean():.1f} bp, max {d.max():.1f} bp (limit 30)")
    return notes, issues


def run_checks(verbose: bool = True, today: pd.Timestamp | None = None) -> dict:
    """today: reference date for the staleness checks (default: the real date). Pass the download
    date to re-check a frozen data snapshot later (python -m src.checks --as-of 2026-12-05)."""
    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    rows, issues = [], []
    for series in CATALOGUE:
        row, found = check_series(series, today)
        rows.append(row)
        issues += found
    notes, cross_issues = cross_checks()
    issues += cross_issues

    report = pd.DataFrame(rows)
    report.to_csv(DATA_PROCESSED / "data_quality_report.csv", index=False)
    critical = [m for lvl, m in issues if lvl == "CRITICAL"]
    warnings = [m for lvl, m in issues if lvl == "WARNING"]
    model_series = [s.name for s in CATALOGUE if s.use_in_model]
    rt = report.set_index("name").loc[model_series, "share_real_time"] if "share_real_time" in report else None
    status = {
        "checked_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "staleness_reference_date": str(today.date()),
        "status": "FAIL" if critical else "OK",
        "critical": critical,
        "warnings": warnings,
        "cross_checks": notes,
        "last_observation": {r["name"]: str(r.get("last")) for r in rows if r.get("last") is not None},
        "series_not_real_time": sorted(rt[rt < 1].index.tolist()) if rt is not None else [],
    }
    (DATA_PROCESSED / "data_status.json").write_text(json.dumps(status, indent=2, default=str))

    if verbose:
        print("\nData-quality report")
        print("=" * 19)
        cols = [c for c in ["name", "n_obs", "last", "age_days", "share_real_time", "n_extreme_jumps",
                            "largest_jump", "release_lag_days"] if c in report]
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            print(report[cols].fillna("").to_string(index=False))
        print("\nCross-source checks:")
        for n in notes:
            print("  " + n)
        print(f"\nCritical problems ({len(critical)}):" if critical else "\nCritical problems: none")
        for m in critical:
            print("  - " + m)
        print(f"Warnings ({len(warnings)}):" if warnings else "Warnings: none")
        for m in warnings:
            print("  - " + m)
        print(f"\nSTATUS: {status['status']}  (details: data/processed/data_status.json)")
    return status


def main() -> None:
    as_of = sys.argv[sys.argv.index("--as-of") + 1] if "--as-of" in sys.argv else None
    status = run_checks(today=as_of)
    if status["status"] != "OK":
        sys.exit(1)        # stops build_data and, later, the daily website update


if __name__ == "__main__":
    main()
