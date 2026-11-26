"""
Writes the small files the website reads (site_data/), from the processed data.

    status.json            data contract result (copy of data/processed/data_status.json)
    today.json             latest date, slope levels, one-month direction forecast, risk forecast
    slopes_weekly.csv      2s10s history, both zones (chart)
    attribution_recent.csv last 26 weeks of move attribution, by family (the "Why" page)
    track_record.csv       out-of-sample backtest of the forecasts (2010-2022)

Hold-out discipline: until the single final evaluation on 2023-2026 has been run, the website is
built with data cut at the end of 2022 (AS_OF below), so that nobody — the author included —
looks at 2023-2026 model behaviour before that test. After it, AS_OF becomes None (live data).

How to run (project root):
    .venv/bin/python -m src.publish
"""

import json
import shutil

import numpy as np
import pandas as pd

from src import attribution, features, risk
from src.config import DATA_PROCESSED, PROJECT_ROOT
from src.models import PURGE, make_models

SITE = PROJECT_ROOT / "site_data"
SITE.mkdir(exist_ok=True)
AS_OF = pd.Timestamp("2022-12-30")      # None after the hold-out evaluation (live website)
DIRECTION_MODEL = "ridge"               # the best one-month model of phase D (no reliable signal)
RISK_MODEL = "har"                      # replaced by the track R winner if it beats HAR (DM t > 1.96)


def cut(df: pd.DataFrame) -> pd.DataFrame:
    return df if AS_OF is None else df.loc[:AS_OF]


def direction_forecast(zone: str) -> dict:
    """Model refitted on every row whose target is known, applied to the latest Friday."""
    table = cut(pd.read_csv(DATA_PROCESSED / f"features_{zone}.csv", index_col=0, parse_dates=True))
    last = table.index.max()
    train = table[table.index <= last - PURGE].dropna(subset=["target"])
    model = make_models()[DIRECTION_MODEL].fit(train[list(features.FAMILIES)], train["target"])
    f = float(model.predict(table.loc[[last], list(features.FAMILIES)])[0])
    return {"as_of": str(last.date()), "forecast_bp": round(f, 1),
            "historical_sd_bp": round(float(train["target"].std()), 1),
            "note": "No reliable directional signal out of sample (2010-2022): treat as indicative."}


def risk_forecast(zone: str) -> dict:
    """Expected volatility of daily slope moves over the next 20 business days (HAR)."""
    t = risk.risk_table(zone)
    t = cut(t)
    last = t.index.max()
    train = t[t.index <= last - PURGE].dropna(subset=["target_log_rv"] + risk.HAR)
    from sklearn.linear_model import LinearRegression
    m = LinearRegression().fit(train[risk.HAR], train["target_log_rv"])
    vol = float(np.exp(m.predict(t.loc[[last], risk.HAR])[0]))
    hist = np.exp(train["target_log_rv"])
    return {"as_of": str(last.date()), "model": RISK_MODEL, "expected_daily_vol_bp": round(vol, 2),
            "percentile_vs_history": round(float((hist < vol).mean() * 100)),
            "one_month_sd_bp": round(vol * np.sqrt(20), 1)}


def main() -> None:
    status = DATA_PROCESSED / "data_status.json"
    if status.exists():
        shutil.copy(status, SITE / "status.json")
    panel = cut(pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True))
    s = features.slopes(panel)
    weekly = s[s.index.dayofweek == 4].round(1)
    weekly.to_csv(SITE / "slopes_weekly.csv", index_label="date")

    today = {"as_of_data": str(panel.index.max().date()), "hold_out_mode": AS_OF is not None, "zones": {}}
    recent = []
    for zone in ("EUR", "US"):
        today["zones"][zone] = {"slope_bp": float(s[zone].iloc[-1].round(1)),
                                "direction": direction_forecast(zone), "risk": risk_forecast(zone)}
        att = attribution.rolling_attribution(attribution.weekly_changes(panel, zone)).tail(26)
        cols = ["actual", "fitted", "intercept"] + [f"family_{f}" for f in attribution.FAMILY]
        recent.append(att[cols].round(2).assign(zone=zone))
    (SITE / "today.json").write_text(json.dumps(today, indent=2))
    pd.concat(recent).to_csv(SITE / "attribution_recent.csv", index_label="week")

    track = []
    for zone in ("EUR", "US"):
        p = pd.read_csv(DATA_PROCESSED / f"predictions_{zone}.csv", index_col=0, parse_dates=True)
        track.append(p[["actual", "naive_zero", DIRECTION_MODEL]].assign(zone=zone))
    pd.concat(track).round(2).to_csv(SITE / "track_record.csv", index_label="date")
    print(f"Website data written to site_data/ (data up to {today['as_of_data']}, "
          f"hold-out mode: {today['hold_out_mode']})")


if __name__ == "__main__":
    main()
