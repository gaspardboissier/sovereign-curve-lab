"""
Writes the small files the website reads (site_data/), from the processed data.

    status.json            data contract result (copy of data/processed/data_status.json)
    monitor.json           the curve monitor, per zone: slope, the yield curve (today, a month ago,
                           priced for three months ahead), what the forwards price (and the
                           carry + roll-down of a steepener), calibrated 80% / 90% ranges for the
                           next month, risk, regime, last week's drivers, the model's direction
                           forecast (indicative); for the euro area, the read-across from the last
                           U.S. session; plus EUR - US
    slopes_weekly.csv      2s10s history, both zones (chart)
    attribution_recent.csv last 26 weeks of move attribution, by family (the "Why" page)
    track_record.csv       out-of-sample record: actual move, ridge, forward-implied; 2010-2022
                           (development) then 2023-2026 (the single hold-out test, reports/holdout/)

Hold-out discipline: until the single final test on 2023-2026 has been run, the website is built
with data cut at the end of 2022 (AS_OF), so that nobody — the author included — looks at
2023-2026 model behaviour before that test. After it, AS_OF = None (live data).

How to run (project root):
    .venv/bin/python -m src.publish
"""

import json
import shutil

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import attribution, features, ranges, risk, spillover
from src.config import DATA_PROCESSED, PROJECT_ROOT
from src.models import PURGE, make_models
from src.variants import MATURITIES, implied_slope_change, zero_rate

SITE = PROJECT_ROOT / "site_data"
SITE.mkdir(exist_ok=True)
AS_OF = None      # live data since the single hold-out test of 12 Dec 2026 (was 2022-12-30 before it)
DIRECTION_MODEL = "ridge"


def cut(df):
    return df if AS_OF is None else df.loc[:AS_OF]


def regime(panel: pd.DataFrame, zone: str) -> dict:
    """Same definitions as src/explain.py, at the last date (information available at t only)."""
    policy = panel["EUR_DFR" if zone == "EUR" else "US_FFR"] * 100
    chg = float(policy.diff(126).iloc[-1])
    cycle = "hiking" if chg >= 25 else "cutting" if chg <= -25 else "on hold"
    vix = panel["VIX"]
    stress = bool(vix.iloc[-1] > vix.expanding(min_periods=250).quantile(0.8).iloc[-1])
    return {"monetary_cycle": cycle, "policy_change_6m_bp": round(chg), "stress": stress,
            "vix": round(float(vix.iloc[-1]), 1),
            "curve": "inverted" if features.slopes(panel)[zone].iloc[-1] < 0 else "positive"}


def risk_block(zone: str) -> dict:
    """HAR forecast of next month's volatility and P(|move| > 15 bp) from past volatility."""
    t = cut(risk.risk_table(zone))
    last = t.index.max()
    train = t[t.index <= last - PURGE].dropna(subset=["target_log_rv", "target_big"] + risk.HAR)
    har = LinearRegression().fit(train[risk.HAR], train["target_log_rv"])
    vol = float(np.exp(har.predict(t.loc[[last], risk.HAR])[0]))
    logit = make_pipeline(StandardScaler(), LogisticRegression()).fit(train[["log_rv_20d"]], train["target_big"])
    p_big = float(logit.predict_proba(t.loc[[last], ["log_rv_20d"]])[0, 1])
    hist = np.exp(train["target_log_rv"])
    return {"expected_daily_vol_bp": round(vol, 2), "one_month_sd_bp": round(vol * np.sqrt(20), 1),
            "vol_percentile": round(float((hist < vol).mean() * 100)),
            "prob_move_over_15bp": round(100 * p_big), "base_rate_over_15bp": round(100 * train["target_big"].mean())}


def range_block(zone: str, centre: float, one_month_sd: float, last: pd.Timestamp) -> dict:
    """Calibrated 1-month ranges (src/ranges.py): forward-implied centre +/- q x HAR scale, with q
    from out-of-sample errors of weeks whose outcome was known at `last` (2010-2022 backtest)."""
    q = ranges.calibrate(ranges.inputs(zone), last)
    out = {"centre_bp": round(centre, 1)}
    for level, qq in q.items():
        k = int(level * 100)
        out[f"low_{k}_bp"], out[f"high_{k}_bp"] = round(centre - qq * one_month_sd, 1), round(centre + qq * one_month_sd, 1)
    return out


def overnight_block(panel: pd.DataFrame) -> dict:
    """Read-across from the last U.S. session to the next euro session (src/spillover.py)."""
    d = spillover.daily_table(panel)
    last = panel.index.max()
    beta = spillover.fit(d, last)
    s = features.slopes(panel)
    today = {"us_slope_chg": float(s["US"].diff().iloc[-1]), "us_10y_chg": float(panel["US_10Y"].diff().iloc[-1] * 100),
             "eur_slope_chg": float(s["EUR"].diff().iloc[-1])}
    forecast = beta[0] + sum(b * today[k] for b, k in zip(beta[1:], spillover.REGRESSORS, strict=True))
    return {"us_session": str(last.date()), "us_slope_chg_bp": round(today["us_slope_chg"], 1),
            "us_10y_chg_bp": round(today["us_10y_chg"], 1),
            "beta_us_slope": round(float(beta[1]), 3), "beta_us_10y": round(float(beta[2]), 3),
            "implied_eur_next_session_bp": round(float(forecast), 1)}


def curve_block(panel: pd.DataFrame, zone: str) -> dict:
    """Yield curve (% by maturity, years): today, one month ago, and the curve the forwards price
    for three months ahead, F(T, 0.25) = [(T + 0.25) z(T + 0.25) - 0.25 z(0.25)] / T.
    Euro area: ECB AAA spot (zero-coupon) curve; United States: constant-maturity yields."""
    curve = pd.DataFrame({m: panel[c] for m, c in MATURITIES[zone].items()})
    h = 0.25
    mats = list(curve.columns)
    fwd = {T: float(((T + h) * zero_rate(curve, T + h) - h * zero_rate(curve, h)).iloc[-1] / T) for T in mats}
    return {"maturities": mats,
            "today": [round(float(curve[m].iloc[-1]), 3) for m in mats],
            "week_ago": [round(float(curve[m].iloc[-6]), 3) for m in mats],
            "month_ago": [round(float(curve[m].iloc[-21]), 3) for m in mats],
            "forward_3m": [round(fwd[m], 3) for m in mats]}


def direction_block(zone: str) -> dict:
    table = cut(pd.read_csv(DATA_PROCESSED / f"features_{zone}.csv", index_col=0, parse_dates=True))
    last = table.index.max()
    train = table[table.index <= last - PURGE].dropna(subset=["target"])
    model = make_models()[DIRECTION_MODEL].fit(train[list(features.FAMILIES)], train["target"])
    return {"model_forecast_1m_bp": round(float(model.predict(table.loc[[last], list(features.FAMILIES)])[0]), 1),
            "typical_1m_move_bp": round(float(train["target"].std()), 1)}


def main() -> None:
    status = DATA_PROCESSED / "data_status.json"
    if status.exists():
        shutil.copy(status, SITE / "status.json")
        (SITE / "status.json").chmod(0o644)
    panel = cut(pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True))
    s = features.slopes(panel)
    fri = s[s.index.dayofweek == 4]
    fri.round(1).to_csv(SITE / "slopes_weekly.csv", index_label="date")

    monitor = {"as_of": str(panel.index.max().date()), "hold_out_mode": AS_OF is not None, "zones": {}}
    implied = {}
    recent = []
    for zone in ("EUR", "US"):
        f1 = float(implied_slope_change(panel, zone, 1 / 12).iloc[-1])
        f3 = float(implied_slope_change(panel, zone, 3 / 12).iloc[-1])
        implied[zone] = (f1, f3)
        att = attribution.rolling_attribution(attribution.weekly_changes(panel, zone))
        last = att.iloc[-1]
        monitor["zones"][zone] = {
            "slope_bp": round(float(s[zone].iloc[-1]), 1),
            "change_1w_bp": round(float(fri[zone].iloc[-1] - fri[zone].iloc[-2]), 1),
            "change_1m_bp": round(float(s[zone].iloc[-1] - s[zone].iloc[-21]), 1),
            "slope_percentile_since_2004": round(float((s[zone] < s[zone].iloc[-1]).mean() * 100)),
            "forwards": {"implied_change_1m_bp": round(f1, 1), "implied_change_3m_bp": round(f3, 1),
                         # P&L of a DV01-neutral steepener if the curve does not move = minus what is priced
                         "steepener_carry_roll_1m_bp": round(-f1, 1), "steepener_carry_roll_3m_bp": round(-f3, 1)},
            "curve": curve_block(panel, zone),
            "risk": (rb := risk_block(zone)),
            "ranges_1m": range_block(zone, f1, rb["one_month_sd_bp"], panel.index.max()),
            "regime": regime(panel, zone),
            "last_week": {"week": str(att.index[-1].date()), "actual_bp": round(float(last["actual"]), 1),
                          **{f: round(float(last[f"family_{f}"]), 1) for f in attribution.FAMILY},
                          "unexplained_bp": round(float(last["actual"] - last["fitted"] + last["intercept"]), 1)},
            "direction": direction_block(zone),
        }
        cols = ["actual", "fitted", "intercept"] + [f"family_{f}" for f in attribution.FAMILY]
        recent.append(att.tail(26)[cols].round(2).assign(zone=zone))
    monitor["zones"]["EUR"]["overnight"] = overnight_block(panel)
    monitor["eur_minus_us"] = {"spread_bp": round(float(s["EUR"].iloc[-1] - s["US"].iloc[-1]), 1),
                               "implied_change_3m_bp": round(implied["EUR"][1] - implied["US"][1], 1)}
    (SITE / "monitor.json").write_text(json.dumps(monitor, indent=2))
    pd.concat(recent).to_csv(SITE / "attribution_recent.csv", index_label="week")

    track = []
    holdout = PROJECT_ROOT / "reports" / "holdout"
    for zone in ("EUR", "US"):
        for folder, sample in ((DATA_PROCESSED, "development"), (holdout, "hold-out")):
            if not (folder / f"predictions_{zone}.csv").exists():
                continue
            p = pd.read_csv(folder / f"predictions_{zone}.csv", index_col=0, parse_dates=True)
            v = pd.read_csv(folder / f"variants_predictions_{zone}.csv", index_col=0, parse_dates=True)
            track.append(p[["actual", DIRECTION_MODEL]].join(v[["forward_implied"]]).assign(zone=zone, sample=sample))
    pd.concat(track).round(2).to_csv(SITE / "track_record.csv", index_label="date")
    old = SITE / "today.json"
    if old.exists():
        old.unlink()
    print(f"Website data written to site_data/ (data up to {monitor['as_of']}, hold-out mode: {monitor['hold_out_mode']})")


if __name__ == "__main__":
    main()
