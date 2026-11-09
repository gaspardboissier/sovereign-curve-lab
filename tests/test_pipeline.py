"""
Automated tests: they protect the properties that make the results trustworthy.
Run from the project root:   .venv/bin/python -m pytest
Every test uses small synthetic data, so the suite runs in seconds, without internet.

What is tested
1. First releases: 12-month changes are computed inside ONE published version (audit F1).
2. Point-in-time merge: a value is never visible before its publication date.
3. Transforms: 12-month % change and 1-month difference on reference dates.
4. Features: no look-ahead — cutting the data at any date leaves earlier features unchanged.
5. Target: it is exactly the slope change over the next 20 business days.
6. Timing: the EUR model sees U.S. closes of the previous business day (audit F3).
7. Walk-forward: purging and the 2023-2026 hold-out.
8. Statistics: R2_oos and Newey-West t-stat behave as expected on known cases.
"""

import numpy as np
import pandas as pd
import pytest

from src import features, models, panel, sources
from src.catalogue import CATALOGUE


# ---------------------------------------------------------------------------------------
# 1. First releases computed inside one vintage
# ---------------------------------------------------------------------------------------
def test_first_release_yoy_inside_one_vintage(monkeypatch):
    """A series is re-based in mid-2001 (index halved for the whole history). True growth is
    1% per month every month, so every 12-month change must be 12.68%, whatever the base."""
    months = pd.date_range("2000-01-01", "2001-12-01", freq="MS")
    publication = {d: d + pd.Timedelta(days=45) for d in months}
    rebase_day = publication[pd.Timestamp("2001-06-01")]
    end_of_time = pd.Timestamp("2262-04-11")
    rows = []
    for i, d in enumerate(months):
        if publication[d] < rebase_day:          # published in the old base, valid until the rebase
            rows.append({"date": d, "value": 100 * 1.01 ** i, "rs": publication[d],
                         "re": rebase_day - pd.Timedelta(days=1)})
        rows.append({"date": d, "value": 50 * 1.01 ** i,
                     "rs": max(publication[d], rebase_day), "re": end_of_time})
    vintages = pd.DataFrame(rows)
    monkeypatch.setattr(sources, "fetch_fred_vintages", lambda series_id, start: vintages)

    out = sources.fetch_fred_first_release("TEST", "2000-01-01", transform="yoy")
    assert len(out) == 12                                      # 2001-01 ... 2001-12
    assert np.allclose(out["value"], 100 * (1.01 ** 12 - 1))   # never mixes the two bases
    assert out["real_time"].all()
    assert (out["available"] == out["date"] + pd.Timedelta(days=45)).all()

    # Levels: each month must carry the value AS FIRST PUBLISHED (old base before the rebase),
    # not today's revised value.
    levels = sources.fetch_fred_first_release("TEST", "2000-01-01").set_index("date")["value"]
    assert np.isclose(levels["2000-03-01"], 100 * 1.01 ** 2)       # published in the old base
    assert np.isclose(levels["2001-06-01"], 50 * 1.01 ** 17)       # published after the rebase


# ---------------------------------------------------------------------------------------
# 2-3. Point-in-time merge and transforms
# ---------------------------------------------------------------------------------------
def test_as_of_never_shows_a_value_before_publication():
    calendar = pd.bdate_range("2024-01-01", "2024-03-29")
    df = pd.DataFrame({"date": pd.to_datetime(["2023-12-01", "2024-01-01", "2024-02-01"]),
                       "value": [1.0, 2.0, 3.0],
                       "available": pd.to_datetime(["2024-01-12", "2024-02-14", "2024-03-13"])})
    s = panel.as_of(calendar, df)
    assert s[:"2024-01-11"].isna().all()                       # nothing published yet
    assert (s["2024-01-12":"2024-02-13"] == 1.0).all()
    assert s["2024-02-14"] == 2.0 and s["2024-03-12"] == 2.0
    assert s["2024-03-13"] == 3.0                              # visible ON its publication day


def test_transforms():
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=25, freq="MS"),
                       "value": 100 * 1.01 ** np.arange(25)})
    yoy = panel.apply_transform(df, "yoy")
    assert len(yoy) == 13 and np.allclose(yoy["value"], 100 * (1.01 ** 12 - 1))
    diff = panel.apply_transform(df, "diff")
    assert len(diff) == 24 and np.allclose(diff["value"], df["value"].diff().dropna())


# ---------------------------------------------------------------------------------------
# 4-6. Features, target, timing — on a synthetic random-walk panel
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2010-01-01", "2013-12-31")
    data = {s.name: 3 + np.cumsum(rng.normal(0, 0.05, len(days))) for s in CATALOGUE}
    data["VIX"] = np.exp(np.log(20) + np.cumsum(rng.normal(0, 0.03, len(days))))
    data["BRENT"] = np.exp(np.log(80) + np.cumsum(rng.normal(0, 0.02, len(days))))
    data["EURUSD"] = np.exp(np.cumsum(rng.normal(0, 0.005, len(days))))
    return pd.DataFrame(data, index=days)


@pytest.mark.parametrize("zone", ["EUR", "US"])
def test_features_do_not_look_ahead(synthetic_panel, zone):
    """Cut the panel at a date: features up to that date must be identical."""
    full = features.build_zone(synthetic_panel, zone)
    for cut in ("2011-06-30", "2012-03-15", "2013-01-31"):
        short = features.build_zone(synthetic_panel.loc[:cut], zone)
        cols = list(features.FAMILIES)
        pd.testing.assert_frame_equal(short[cols], full.loc[short.index, cols])


@pytest.mark.parametrize("zone", ["EUR", "US"])
def test_target_is_next_20_day_slope_change(synthetic_panel, zone):
    table = features.build_zone(synthetic_panel, zone)
    slope = features.slopes(synthetic_panel)[zone]
    positions = synthetic_panel.index.get_indexer(table.index)
    known = table["target"].notna().values
    expected = slope.values[positions[known] + features.HORIZON] - slope.values[positions[known]]
    assert np.allclose(table["target"].values[known], expected)
    # the last 4 Fridays have no target yet (future unknown) and are kept as live rows
    assert table["target"].isna().sum() == 4


def test_eur_model_uses_previous_day_us_closes(synthetic_panel):
    eur = features.build_zone(synthetic_panel, "EUR")
    us_slope = features.slopes(synthetic_panel)["US"]
    previous_day = us_slope.shift(1).loc[eur.index]
    assert np.allclose(eur["other_zone_slope"], previous_day)
    assert np.allclose(eur["vix_log"], np.log(synthetic_panel["VIX"].shift(1).loc[eur.index]))
    # ...but its own (EUR) slope is never lagged
    eur_slope = features.slopes(synthetic_panel)["EUR"].loc[eur.index]
    assert np.allclose(eur["slope"], eur_slope)


# ---------------------------------------------------------------------------------------
# 7. Walk-forward: purging and hold-out
# ---------------------------------------------------------------------------------------
def test_walk_forward_purging_and_holdout():
    fridays = pd.date_range("2004-12-03", "2026-10-30", freq="W-FRI")
    data = pd.DataFrame({"target": 0.0}, index=fridays)
    dev = data[data.index <= models.DEV_END - models.PURGE]   # same rule as load_dev
    assert dev.index.max() + pd.Timedelta(days=28) <= models.DEV_END   # no 2023 target
    for year in models.TEST_YEARS:
        train, test = models.split(dev, year)
        assert train.index.max() + pd.Timedelta(days=28) < pd.Timestamp(f"{year}-01-01")
        assert (test.index.year == year).all() and len(test) >= 48


# ---------------------------------------------------------------------------------------
# 8. Statistics
# ---------------------------------------------------------------------------------------
def test_r2_oos_and_newey_west():
    y = pd.Series([1.0, -2.0, 3.0, -1.0])
    assert models.r2_oos(y, y * 0) == 0                        # naive benchmark: 0 by definition
    assert models.r2_oos(y, y) == 100                          # perfect forecast
    rng = np.random.default_rng(1)
    x = rng.normal(0.5, 1, 5000)
    classical_t = x.mean() / (x.std() / np.sqrt(len(x)))
    assert abs(models.newey_west_t(x, lags=0) - classical_t) < 1e-6
    assert np.isnan(models.hac_slope_t(rng.normal(size=100), np.ones(100)))   # constant forecast
    signal = rng.normal(size=2000)
    assert models.hac_slope_t(signal + rng.normal(size=2000), signal) > 10     # informative x
