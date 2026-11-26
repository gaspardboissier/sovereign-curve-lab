"""
Phase E, track X — Explaining slope moves: why did the 2s10s move this week?

Pre-registered plan (project doc phase-e-plan.md, fixed 9 Nov 2026 before any computation).
This is an EXPLANATORY (contemporaneous) model, not a forecast: it splits each week's move into
the contributions of drivers observed over the same week, the way a desk explains the curve
every morning.

Target   : weekly (Friday-to-Friday) change in the zone's 2s10s, in bp.
Drivers  : changes over the same week. Rule: no driver contains the zone's own 2Y or 10Y yield,
           otherwise the fit would be mechanical.
    policy     change in the zone's 3-month yield (front end, policy expectations)
    inflation  change in U.S. 10Y breakeven and U.S. 5y5y; log change in Brent
    risk       change in log VIX, in U.S. Baa spread, in NFCI
    global     change in the other zone's slope; log change in EURUSD
    For EUR, U.S.-close drivers are taken one business day earlier (same convention as the
    forecasting model). The euro sovereign spread is excluded: it contains the AAA 10Y yield.
Estimation: OLS on standardised drivers over a rolling 3-year window (156 weeks) ending the
           week BEFORE; applied to the current week's driver changes -> out-of-sample fitted
           change and contributions (coefficient x standardised change), grouped by family.
Sample   : development period only (to end-2022); case studies of 2023-2026 come after the
           hold-out evaluation.

Outputs: reports/tables/attribution_summary.csv, data/processed/attribution_<zone>.csv,
         reports/figures/attribution.png

How to run (project root):
    .venv/bin/python -m src.attribution
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED
from src.features import slopes
from src.models import DEV_END, FIGURES, TABLES, long_run_variance

WINDOW = 156                       # weeks (3 years)
US_CLOSE = ["US_3M", "US_BE10", "US_5Y5Y", "VIX", "US_BAA_SPREAD", "BRENT"]
FAMILY = {"policy": ["front_end_3m"],
          "inflation": ["us_breakeven_10y", "us_5y5y", "brent"],
          "risk": ["vix", "us_baa_spread", "us_nfci"],
          "global": ["other_zone_slope", "eurusd"]}
DRIVERS = [d for ds in FAMILY.values() for d in ds]


def weekly_changes(panel: pd.DataFrame, zone: str) -> pd.DataFrame:
    """Friday-to-Friday changes of the slope and of the drivers (bp, or log changes x 100)."""
    panel = panel.copy()
    s_own = slopes(panel)[zone]                            # the zone's own slope: never lagged
    if zone == "EUR":
        panel[US_CLOSE] = panel[US_CLOSE].shift(1)         # U.S. closes after the European close
    s = slopes(panel)
    other = "US" if zone == "EUR" else "EUR"
    front = "EUR_3M" if zone == "EUR" else "US_3M"
    levels = pd.DataFrame({
        "slope_change": s_own,
        "front_end_3m": panel[front] * 100,
        "us_breakeven_10y": panel["US_BE10"] * 100,
        "us_5y5y": panel["US_5Y5Y"] * 100,
        "brent": np.log(panel["BRENT"]) * 100,
        "vix": np.log(panel["VIX"]) * 100,
        "us_baa_spread": panel["US_BAA_SPREAD"] * 100,
        "us_nfci": panel["US_NFCI"],
        "other_zone_slope": s[other],
        "eurusd": np.log(panel["EURUSD"]) * 100,
    })
    fridays = levels[levels.index.dayofweek == 4]
    return fridays.diff().dropna()


def rolling_attribution(weekly: pd.DataFrame) -> pd.DataFrame:
    """For each week: OLS on the previous WINDOW weeks only, then contributions of this week."""
    out = []
    for i in range(WINDOW, len(weekly)):
        past, now = weekly.iloc[i - WINDOW:i], weekly.iloc[i]
        mu, sd = past[DRIVERS].mean(), past[DRIVERS].std()
        Z = ((past[DRIVERS] - mu) / sd).values
        X = np.column_stack([np.ones(len(Z)), Z])
        beta, *_ = np.linalg.lstsq(X, past["slope_change"].values, rcond=None)
        z_now = ((now[DRIVERS] - mu) / sd).values
        contrib = beta[1:] * z_now
        row = {"actual": now["slope_change"], "intercept": beta[0], "fitted": beta[0] + contrib.sum()}
        row.update({f"c_{d}": c for d, c in zip(DRIVERS, contrib, strict=True)})
        row.update({f"b_{d}": b for d, b in zip(DRIVERS, beta[1:], strict=True)})
        out.append(pd.Series(row, name=weekly.index[i]))
    table = pd.DataFrame(out)
    for fam, ds in FAMILY.items():
        table[f"family_{fam}"] = table[[f"c_{d}" for d in ds]].sum(axis=1)
    return table


def explained_share(t: pd.DataFrame) -> tuple[float, float, float]:
    """Out-of-sample explained share 1 - SSE/sum(actual^2), with a Newey-West 95% band."""
    y2, e2 = t["actual"] ** 2, (t["actual"] - t["fitted"]) ** 2
    d = (y2 - e2).values
    share = d.mean() / y2.mean()
    se = np.sqrt(long_run_variance(d - d.mean(), 8) / len(d)) / y2.mean()
    return 100 * share, 100 * (share - 1.96 * se), 100 * (share + 1.96 * se)


def summary(results: dict) -> pd.DataFrame:
    rows = []
    periods = {"all": (2000, 2022), "2008-12": (2008, 2012), "2013-19": (2013, 2019), "2020-22": (2020, 2022)}
    for zone, t in results.items():
        for label, (a, b) in periods.items():
            sub = t[(t.index.year >= a) & (t.index.year <= b)]
            share, lo, hi = explained_share(sub)
            row = {"zone": zone, "period": label, "weeks": len(sub),
                   "explained share (%)": share, "95% band low": lo, "95% band high": hi}
            total = sum(sub[f"family_{f}"].abs().mean() for f in FAMILY)
            for f in FAMILY:      # share of the average absolute contribution, by family
                row[f"{f} (% of contributions)"] = 100 * sub[f"family_{f}"].abs().mean() / total
            rows.append(row)
    return pd.DataFrame(rows)


def plot(results: dict) -> None:
    colors = {"policy": "#0F2147", "inflation": "#E0A526", "risk": "#C8434F", "global": "#1FA2C9"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ax, (zone, t) in zip(axes, results.items(), strict=True):
        m = t.resample("QE").mean()                         # quarterly average contribution per week
        bottom_pos, bottom_neg = np.zeros(len(m)), np.zeros(len(m))
        for f, c in colors.items():
            v = m[f"family_{f}"].values
            ax.bar(m.index, np.where(v > 0, v, 0), width=80, bottom=bottom_pos, color=c, label=f)
            ax.bar(m.index, np.where(v < 0, v, 0), width=80, bottom=bottom_neg, color=c)
            bottom_pos += np.where(v > 0, v, 0)
            bottom_neg += np.where(v < 0, v, 0)
        ax.plot(m.index, m["actual"], color="#1C2B4A", lw=1.2, marker="o", ms=2, label="actual change")
        ax.axhline(0, color="#1C2B4A", lw=0.6)
        ax.set_title(f"{zone}: what moved the 2s10s (average weekly change per quarter, bp)", loc="left",
                     fontsize=11, color="#0F2147", fontweight="bold")
        ax.grid(True, axis="y", color="#E3E8EF")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, ncol=5)
    fig.text(0.99, 0.01, "Contributions from a rolling 3-year regression estimated on past weeks only.",
             ha="right", fontsize=8, color="#8A94A6")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES / "attribution.png", dpi=200)
    plt.close(fig)


def main() -> None:
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    panel = panel.loc[:DEV_END]                             # development period only
    results = {}
    for zone in ("EUR", "US"):
        t = rolling_attribution(weekly_changes(panel, zone))
        t.to_csv(DATA_PROCESSED / f"attribution_{zone}.csv")
        results[zone] = t
    table = summary(results)
    table.round(2).to_csv(TABLES / "attribution_summary.csv", index=False)
    plot(results)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("Weekly 2s10s moves explained by same-week drivers (out-of-sample, rolling 3 years):")
        print(table.round(1).to_string(index=False))
    print("\nSaved: reports/tables/attribution_summary.csv, data/processed/attribution_*.csv, "
          "reports/figures/attribution.png")


if __name__ == "__main__":
    main()
