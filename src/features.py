"""
Phase C — Features (the x) and target (the y) of the model, one table per zone.

Every row is a Friday t. All features only use information available on day t
(the panel is already point-in-time). The target is the change in the 2s10s slope
between t and t + 20 business days (about one month), in basis points.

Timing convention (audit F3): the EUR target starts from the ECB curve at the European
close (~17:30 CET). U.S. market data close in New York about 5 hours later, so for the EUR
model they are taken from the PREVIOUS business day: no post-European-close news enters.
(The ECB publishes its day-t curve around noon on t+1; we assume, as a trading desk would,
that the curve is observable in the market at the close of day t.)

Scaling (standardisation) is NOT done here: it is done inside each model,
using the training period only, to avoid leaking information from the test period.

Output: data/processed/features_EUR.csv and data/processed/features_US.csv
        (first column "target", then the features)

How to run (project root):
    .venv/bin/python -m src.features
"""

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED

HORIZON = 20   # business days (~1 month)
M1, M3 = 20, 60  # look-back windows: 1 month and 3 months of business days

# Each feature belongs to one economic family (used for grouped importance later).
FAMILIES = {
    "slope": "curve", "level_10y": "curve", "curvature": "curve",
    "slope_chg_1m": "curve", "slope_chg_3m": "curve", "vol_2y_3m": "curve", "vol_10y_3m": "curve",
    "y2_minus_policy": "policy", "policy_chg_3m": "policy",
    "infl_headline": "inflation", "infl_core": "inflation", "us_breakeven_10y": "inflation",
    "us_5y5y": "inflation", "breakeven_chg_1m": "inflation",
    "unemployment": "activity", "unemployment_chg_3m": "activity", "ip_yoy": "activity",
    "vix_log": "risk", "vix_chg_1m": "risk", "us_baa_spread": "risk", "us_nfci": "risk",
    "euro_sov_spread": "risk",
    "brent_chg_1m": "other", "eurusd_chg_1m": "other",
    "other_zone_slope": "other", "other_zone_slope_chg_1m": "other",
}


def slopes(panel: pd.DataFrame) -> pd.DataFrame:
    """2s10s slope in bp. EUR on ECB par yields (same convention as U.S. Treasury CMT yields)."""
    return pd.DataFrame({
        "EUR": (panel["EUR_PAR_10Y"] - panel["EUR_PAR_2Y"]) * 100,
        "US": (panel["US_10Y"] - panel["US_2Y"]) * 100,
    })


# Series that close in New York, after the European close (see timing convention above).
US_CLOSE = ["US_2Y", "US_5Y", "US_10Y", "VIX", "US_BE10", "US_5Y5Y", "US_BAA_SPREAD", "BRENT"]


def build_zone(panel: pd.DataFrame, zone: str) -> pd.DataFrame:
    s_own = slopes(panel)                               # the zone's own slope: never lagged
    if zone == "EUR":
        panel = panel.copy()
        panel[US_CLOSE] = panel[US_CLOSE].shift(1)      # previous business day
    s = slopes(panel)                                   # U.S. slope lagged for the EUR model
    s[zone] = s_own[zone]
    other = "US" if zone == "EUR" else "EUR"
    if zone == "EUR":
        y2, y5, y10 = panel["EUR_PAR_2Y"], panel["EUR_PAR_5Y"], panel["EUR_PAR_10Y"]
        policy = panel["EUR_DFR"]
        infl, core = panel["EA_HICP_YOY"], panel["EA_CORE_YOY"]
        unemp, ip = panel["EA_UNRATE"], panel["EA_IP_YOY"]
    else:
        y2, y5, y10 = panel["US_2Y"], panel["US_5Y"], panel["US_10Y"]
        policy = panel["US_FFR"]
        infl, core = panel["US_CPI_YOY"], panel["US_CORE_YOY"]
        unemp, ip = panel["US_UNRATE"], panel["US_IP_YOY"]

    x = pd.DataFrame(index=panel.index)
    # --- curve: where the curve is, and how it has been moving
    x["slope"] = s[zone]
    x["level_10y"] = y10
    x["curvature"] = (2 * y5 - y2 - y10) * 100            # "butterfly", bp
    x["slope_chg_1m"] = s[zone].diff(M1)
    x["slope_chg_3m"] = s[zone].diff(M3)
    x["vol_2y_3m"] = (y2.diff() * 100).rolling(M3).std()  # daily bp moves, 3-month std
    x["vol_10y_3m"] = (y10.diff() * 100).rolling(M3).std()
    # --- monetary policy: what the market expects from the central bank
    x["y2_minus_policy"] = (y2 - policy) * 100
    x["policy_chg_3m"] = policy.diff(M3) * 100
    # --- inflation
    x["infl_headline"] = infl
    x["infl_core"] = core
    x["us_breakeven_10y"] = panel["US_BE10"]
    x["us_5y5y"] = panel["US_5Y5Y"]
    x["breakeven_chg_1m"] = panel["US_BE10"].diff(M1) * 100
    # --- activity
    x["unemployment"] = unemp
    x["unemployment_chg_3m"] = unemp.diff(M3)
    x["ip_yoy"] = ip
    # --- risk and financial conditions
    x["vix_log"] = np.log(panel["VIX"])
    x["vix_chg_1m"] = np.log(panel["VIX"]).diff(M1)
    x["us_baa_spread"] = panel["US_BAA_SPREAD"]
    x["us_nfci"] = panel["US_NFCI"]
    x["euro_sov_spread"] = (panel["EUR_ALLGOV_10Y"] - panel["EUR_10Y"]) * 100
    # --- other
    x["brent_chg_1m"] = np.log(panel["BRENT"]).diff(M1) * 100
    x["eurusd_chg_1m"] = np.log(panel["EURUSD"]).diff(M1) * 100
    x["other_zone_slope"] = s[other]
    x["other_zone_slope_chg_1m"] = s[other].diff(M1)

    # --- target: FUTURE change of the slope (the only forward-looking column)
    target = s[zone].shift(-HORIZON) - s[zone]

    table = pd.concat([target.rename("target"), x], axis=1)
    table = table[table.index.dayofweek == 4]              # one observation per Friday
    # keep rows where all features exist; the target is missing for the last 4 weeks
    # (future not known yet): those rows are kept, they are the "live" rows to predict.
    return table.dropna(subset=list(FAMILIES))


def main() -> None:
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    assert set(FAMILIES) == set(build_zone(panel, "EUR").columns[1:]), "family map incomplete"
    for zone in ("EUR", "US"):
        table = build_zone(panel, zone)
        table.to_csv(DATA_PROCESSED / f"features_{zone}.csv")
        known = table["target"].notna().sum()
        print(f"{zone}: {len(table)} Fridays ({table.index.min():%Y-%m-%d} -> {table.index.max():%Y-%m-%d}), "
              f"{table.shape[1] - 1} features, {known} with known target, "
              f"{len(table) - known} live rows (target not yet known)")
    print("Saved: data/processed/features_EUR.csv, features_US.csv")


if __name__ == "__main__":
    main()
