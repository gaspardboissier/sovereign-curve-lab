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
