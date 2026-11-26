"""
Tests for phase E (risk forecasting and attribution). Synthetic data only; run with pytest.

1. Risk: the HAR inputs use the past only, and the R-vol target is exactly the next 20 days.
2. Attribution: no driver contains the zone's own 2Y or 10Y yield (no mechanical fit).
3. Attribution: each week is explained with coefficients estimated on PAST weeks only.
4. Attribution: contributions add up to the fitted change.
"""

import numpy as np
import pandas as pd
import pytest

from src import attribution, risk
from src.catalogue import CATALOGUE


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2010-01-01", "2016-12-30")
    data = {s.name: 3 + np.cumsum(rng.normal(0, 0.05, len(days))) for s in CATALOGUE}
    for name, level in (("VIX", 20), ("BRENT", 80), ("EURUSD", 1.2)):
        data[name] = level * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    return pd.DataFrame(data, index=days)


def test_risk_volatility_columns():
    rng = np.random.default_rng(0)
    s = pd.Series(np.cumsum(rng.normal(0, 3, 400)), index=pd.bdate_range("2015-01-01", periods=400))
    v = risk.volatility_columns(s)
    ds = s.diff()
    t = 200
    assert np.isclose(v["log_rv_20d"].iloc[t], np.log(np.sqrt((ds.iloc[t - 19:t + 1] ** 2).mean())))
    assert np.isclose(v["target_log_rv"].iloc[t], np.log(np.sqrt((ds.iloc[t + 1:t + 21] ** 2).mean())))
    # past inputs unchanged when the future is cut off
    short = risk.volatility_columns(s.iloc[:t + 1])
    assert np.allclose(short[risk.HAR].iloc[-1], v[risk.HAR].iloc[t])
    assert v["target_log_rv"].iloc[-20:].isna().all()          # future unknown at the end


@pytest.mark.parametrize("zone", ["EUR", "US"])
def test_attribution_has_no_mechanical_driver(panel, zone):
    """Moving the zone's own 2Y and 10Y yields changes the target, not the drivers."""
    base = attribution.weekly_changes(panel, zone)
    shocked = panel.copy()
    own = ["EUR_PAR_2Y", "EUR_PAR_10Y", "EUR_2Y", "EUR_10Y"] if zone == "EUR" else ["US_2Y", "US_10Y"]
    shocked[own] += np.random.default_rng(1).normal(0, 0.2, (len(panel), len(own)))
    moved = attribution.weekly_changes(shocked, zone)
    pd.testing.assert_frame_equal(base[attribution.DRIVERS], moved[attribution.DRIVERS])
    assert not np.allclose(base["slope_change"], moved["slope_change"])


def test_attribution_uses_past_weeks_only(panel):
    weekly = attribution.weekly_changes(panel, "US")
    full = attribution.rolling_attribution(weekly)
    cut = attribution.rolling_attribution(weekly.iloc[:200])
    pd.testing.assert_frame_equal(cut, full.loc[cut.index])


def test_contributions_add_up(panel):
    t = attribution.rolling_attribution(attribution.weekly_changes(panel, "EUR"))
    total = t["intercept"] + t[[f"c_{d}" for d in attribution.DRIVERS]].sum(axis=1)
    assert np.allclose(total, t["fitted"])
    fam = t[[f"family_{f}" for f in attribution.FAMILY]].sum(axis=1)
    assert np.allclose(fam + t["intercept"], t["fitted"])


def test_attribution_week_not_in_its_own_estimation(panel):
    """Changing a week's own slope move must not change how that week is explained."""
    weekly = attribution.weekly_changes(panel, "US")
    t1 = attribution.rolling_attribution(weekly)
    w2 = weekly.copy()
    w2.iloc[-1, w2.columns.get_loc("slope_change")] += 50.0
    t2 = attribution.rolling_attribution(w2)
    assert np.isclose(t1["fitted"].iloc[-1], t2["fitted"].iloc[-1])


def test_forward_implied_change(panel):
    """Flat curve: nothing priced. Any curve: the value at t uses data up to t only."""
    from src import variants
    flat = panel.copy()
    for cols in variants.MATURITIES.values():
        flat[list(cols.values())] = 2.0
    assert np.allclose(variants.implied_slope_change(flat, "US", 1 / 12), 0)
    full = variants.implied_slope_change(panel, "EUR", 3 / 12)
    cut = variants.implied_slope_change(panel.loc[:"2014-06-30"], "EUR", 3 / 12)
    assert np.isclose(cut.iloc[-1], full.loc[cut.index[-1]])


def test_strategy_pnl_and_costs():
    from src import strategy
    idx = pd.date_range("2020-01-03", periods=4, freq="W-FRI")
    pos = pd.DataFrame({"s": [1.0, 1.0, -1.0, -1.0]}, index=idx)
    move = pd.Series([2.0, -1.0, 3.0, 0.0], index=idx)
    p = strategy.pnl(pos, move, cost=0.5)["s"]
    # week 1: open 1 unit (cost 0.5); week 3: flip from +1 to -1 (2 units traded, cost 1.0)
    assert np.allclose(p.values, [2.0 - 0.5, -1.0, -3.0 - 1.0, 0.0])


def test_ols_hac_matches_plain_ols_without_lags():
    from src.expectations import ols_hac
    rng = np.random.default_rng(5)
    x = rng.normal(size=400)
    y = 1.0 + 0.5 * x + rng.normal(size=400)
    r = ols_hac(y, x, lags=0)
    X = np.column_stack([np.ones(400), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    white = np.sqrt(np.diag(np.linalg.inv(X.T @ X) @ (X * e[:, None]).T @ (X * e[:, None]) @ np.linalg.inv(X.T @ X)))
    assert np.isclose(r["beta"], b[1]) and np.isclose(r["se_beta"], white[1])


def test_spillover_target_is_next_day(panel):
    from src import spillover
    from src.features import slopes
    d = spillover.daily_table(panel)
    eur = slopes(panel)["EUR"]
    t = d.index[50]
    nxt = eur.index[eur.index.get_loc(t) + 1]
    assert np.isclose(d.loc[t, "target"], eur.loc[nxt] - eur.loc[t])
    assert np.isclose(d.loc[t, "eur_slope_chg"], eur.loc[t] - eur.iloc[eur.index.get_loc(t) - 1])


def test_range_calibration_uses_only_known_outcomes():
    """Website ranges: errors of weeks whose outcome is not yet known at the cutoff are ignored."""
    from src import ranges
    from src.models import PURGE
    days = pd.date_range("2010-01-01", periods=300, freq="W-FRI")
    d = pd.DataFrame({"norm_err": np.where(days <= days[200] - PURGE, 1.0, 100.0)}, index=days)
    q = ranges.calibrate(d, days[200])
    assert all(abs(v - 1.0) < 1e-12 for v in q.values())


def test_overnight_fit_ignores_future_days():
    """Read-across coefficients: days whose next-day move is after the cutoff do not enter the fit."""
    from src import spillover
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2015-01-01", periods=600)
    d = pd.DataFrame(rng.normal(size=(600, 3)), index=days, columns=spillover.REGRESSORS)
    d["target"] = 0.5 * d["us_slope_chg"]
    cutoff = days[400]
    d.loc[d.index >= cutoff, "target"] = 1e6                     # poisoned future
    beta = spillover.fit(d, cutoff)
    assert abs(beta[1] - 0.5) < 1e-9


def test_spillover_development_rows_stop_before_hold_out():
    """The last development day's target (next-day move) must not reach 2023 (fixed 26 Nov)."""
    from src import spillover
    cal = pd.bdate_range("2022-12-01", "2023-01-10")
    d = pd.DataFrame({"target": 1.0}, index=cal[:-1])
    dev = spillover.development_rows(d, cal)
    next_day = cal[cal.get_indexer(dev.index) + 1]
    assert next_day.max() <= pd.Timestamp("2022-12-31")
    assert dev.index.max() == pd.Timestamp("2022-12-29")
