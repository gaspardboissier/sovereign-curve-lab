"""
Strategy backtest (phase-e-plan.md, addendum of 26 Nov 2026, written before running):
a DV01-neutral 2s10s steepener / flattener, decided every Friday and held one week.

    P&L(t) = position(t) x [S(t+1w) - S(t)]        bp per unit of DV01 (+1 = steepener)
    "excess" version: position(t) x [S(t+1w) - S(t) - forward-implied 1-week change]
              (carry and roll-down included, approximately)
    costs: 0.5 bp per unit of position change (sensitivity: 0 and 1 bp)

Strategies per zone: always flatten, always steepen, sign of the ridge forecast, sign of the
direction logistic — each also "volatility-managed": position x (target / HAR forecast of
volatility), target = median of past HAR forecasts, capped at 2.

Only out-of-sample signals are used (walk-forward 2010-2022). Hold-out untouched.

Outputs: reports/tables/strategy.csv, strategy_costs.csv, reports/figures/strategy.png

How to run (project root):
    .venv/bin/python -m src.strategy
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED
from src.features import slopes
from src.models import FIGURES, TABLES, newey_west_t
from src.variants import implied_slope_change

COST = 0.5                  # bp per unit of position change
CAP = 2.0


def weekly_inputs(zone: str) -> pd.DataFrame:
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    s = slopes(panel)[zone]
    fwd = implied_slope_change(panel, zone, 1 / 52)
    fri = pd.DataFrame({"slope": s, "implied_1w": fwd})
    fri = fri[fri.index.dayofweek == 4]
    fri["next_change"] = fri["slope"].shift(-1) - fri["slope"]       # realised over the next week
    p = pd.read_csv(DATA_PROCESSED / f"predictions_{zone}.csv", index_col=0, parse_dates=True)
    d = pd.read_csv(DATA_PROCESSED / f"trees_predictions_{zone}.csv", index_col=0, parse_dates=True)
    r = pd.read_csv(DATA_PROCESSED / f"risk_predictions_{zone}.csv", index_col=0, parse_dates=True)
    out = p[["ridge"]].join(d[["direction_prob_up"]]).join(np.exp(r["vol_har"]).rename("har_vol")).join(fri)
    return out.dropna(subset=["next_change"])


def positions(w: pd.DataFrame) -> pd.DataFrame:
    base = pd.DataFrame({
        "always flatten": -1.0,
        "always steepen": 1.0,
        "ridge sign": np.sign(w["ridge"]),
        "direction logistic": np.where(w["direction_prob_up"] > 0.5, 1.0, -1.0),
    }, index=w.index)
    target = w["har_vol"].expanding().median().shift(1).fillna(w["har_vol"])   # past forecasts only
    scale = (target / w["har_vol"]).clip(upper=CAP)
    managed = base.mul(scale, axis=0).add_suffix(", vol-managed")
    return pd.concat([base, managed], axis=1)


def pnl(pos: pd.DataFrame, move: pd.Series, cost: float) -> pd.DataFrame:
    trade = pos.diff().abs().fillna(pos.abs())
    return pos.mul(move, axis=0) - cost * trade


def stats(x: pd.Series, pos: pd.Series) -> dict:
    cum = x.cumsum()
    return {"P&L per year (bp)": 52 * x.mean(), "volatility per year (bp)": np.sqrt(52) * x.std(),
            "Sharpe": np.sqrt(52) * x.mean() / x.std() if x.std() > 0 else np.nan,
            "max drawdown (bp)": (cum - cum.cummax()).min(),
            "turnover per year": 52 * pos.diff().abs().mean(),
            "winning weeks (%)": 100 * (x > 0).mean(),
            "t-stat (NW)": newey_west_t(x.values, 4)}


def main() -> None:
    rows, costs, curves = [], [], {}
    for zone in ("EUR", "US"):
        w = weekly_inputs(zone)
        pos = positions(w)
        for label, move in (("slope change", w["next_change"]), ("excess of forward", w["next_change"] - w["implied_1w"])):
            p = pnl(pos, move, COST)
            for strat in pos:
                rows.append({"zone": zone, "P&L": label, "strategy": strat, **stats(p[strat], pos[strat])})
            if label == "slope change":
                curves[zone] = p.cumsum()
        for c in (0.0, 0.5, 1.0):
            p = pnl(pos, w["next_change"], c)
            costs.append({"zone": zone, "cost (bp)": c,
                          **{s: np.sqrt(52) * p[s].mean() / p[s].std() for s in pos}})
        print(f"{zone}: {len(w)} weeks, {w.index.min():%Y-%m-%d} -> {w.index.max():%Y-%m-%d}")
    table = pd.DataFrame(rows)
    table.round(2).to_csv(TABLES / "strategy.csv", index=False)
    pd.DataFrame(costs).round(2).to_csv(TABLES / "strategy_costs.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = {"always flatten": "#8A94A6", "always flatten, vol-managed": "#0F2147",
              "ridge sign": "#E0A526", "direction logistic": "#C8434F"}
    for ax, (zone, c) in zip(axes, curves.items(), strict=True):
        for s, col in colors.items():
            ax.plot(c.index, c[s], color=col, lw=1.3, label=s)
        ax.axhline(0, color="#1C2B4A", lw=0.6)
        ax.set_title(f"{zone}: cumulative P&L, DV01-neutral 2s10s (bp per unit DV01)", loc="left",
                     fontsize=10.5, color="#0F2147", fontweight="bold")
        ax.grid(True, color="#E3E8EF")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.99, 0.01, "Weekly rebalancing, 0.5 bp cost per unit traded, out-of-sample signals 2010-2022; "
             "slope change only (carry excluded).", ha="right", fontsize=8, color="#8A94A6")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "strategy.png", dpi=200)
    plt.close(fig)

    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\nStrategies, out of sample 2010-2022, cost 0.5 bp per unit traded:")
        print(table.round(2).to_string(index=False))
        print("\nSharpe ratio by cost (slope change P&L):")
        print(pd.DataFrame(costs).round(2).to_string(index=False))
    print("\nSaved: reports/tables/strategy.csv, strategy_costs.csv, reports/figures/strategy.png")


if __name__ == "__main__":
    main()
