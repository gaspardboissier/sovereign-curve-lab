.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.build_site"""
Step 1 of the pipeline: download every series of the catalogue.

For each series, the candidate identifiers are tried in order until one works.
Each series is saved in its own file, data/raw/<NAME>.csv, with three columns:
    date, value, available, real_time   (see src/sources.py)
A summary of the download is saved in data/raw/_download_report.csv.

How to run (project root, PyCharm terminal):
    .venv/bin/python -m src.fetch
"""

import pandas as pd

from src.catalogue import CATALOGUE
from src.config import DATA_RAW, FRED_API_KEY, START_DATE
from src.sources import (MACRO_START, add_availability, fetch_ecb, fetch_eurostat, fetch_fred,
                         fetch_fred_first_release)


def download_one(series) -> tuple[pd.DataFrame, str]:
    """Try each candidate identifier; return the data and the identifier that worked."""
    start = START_DATE if series.freq == "D" else MACRO_START
    errors = []
    for identifier in series.ids:
        try:
            if series.source == "ecb":
                df = fetch_ecb(identifier, start)
            elif series.source == "eurostat":
                df = fetch_eurostat(identifier, start)
            elif series.availability == "first_release":
                df = fetch_fred_first_release(identifier, start, series.transform)
            else:
                df = fetch_fred(identifier, start, series.units)
            if df.empty:
                raise RuntimeError("no observations")
            if "real_time" not in df.columns:
                # Market prices are never revised; monthly macro from ECB / Eurostat is the
                # latest (possibly revised) version of the data.
                df["real_time"] = series.freq == "D"
            return add_availability(df, series.availability), identifier
        except Exception as exc:
            errors.append(f"{identifier.split('/')[-1]}: {exc}")
    raise RuntimeError(" | ".join(errors))


def main() -> None:
    if not FRED_API_KEY:
        print("Warning: no FRED API key in .env -> FRED series will fail.")

    report = []
    print(f"Downloading {len(CATALOGUE)} series...\n")
    for series in CATALOGUE:
        try:
            df, used = download_one(series)
            df.to_csv(DATA_RAW / f"{series.name}.csv", index=False)
            status = "ok"
            print(f"  ok      {series.name:<17} {len(df):>6} obs  "
                  f"{df['date'].min():%Y-%m-%d} -> {df['date'].max():%Y-%m-%d}")
            report.append({"name": series.name, "status": status, "id_used": used, "n_obs": len(df),
                           "first": df["date"].min().date(), "last": df["date"].max().date(),
                           "share_real_time": round(df["real_time"].mean(), 3), "error": ""})
        except Exception as exc:
            print(f"  FAILED  {series.name:<17} {exc}")
            report.append({"name": series.name, "status": "FAILED", "id_used": "", "n_obs": 0,
                           "first": None, "last": None, "error": str(exc)})

    report = pd.DataFrame(report)
    report.to_csv(DATA_RAW / "_download_report.csv", index=False)
    n_ok = (report["status"] == "ok").sum()
    print(f"\n{n_ok}/{len(report)} series downloaded. Report: data/raw/_download_report.csv")
    failed = report.loc[report["status"] != "ok", "name"].tolist()
    if failed:
        print("Failed series (the rest of the pipeline still works without them):", ", ".join(failed))


if __name__ == "__main__":
    main()
