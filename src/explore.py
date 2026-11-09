"""
Phase B — Exploration: descriptive charts and statistics, before any modelling.

Produces (in reports/figures/):
    1. slope_history.png      2s10s slope, EUR vs US, 2004-today, with annotated market events
    2. target_distribution.png distribution of the target: 20-day change in the 2s10s (weekly sample)
    3. factor_correlations.png correlation of candidate factors with the FUTURE 20-day slope change

IMPORTANT (hold-out rule): relationships between factors and the target are only explored on
2004-2022. The 2023-2026 period is kept untouched for the final evaluation of the model.

How to run (project root):
    .venv/bin/python -m src.explore
"""

import matplotlib
matplotlib.use("Agg")                       # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, PROJECT_ROOT
from src.features import HORIZON

FIGURES = PROJECT_ROOT / "reports" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

DEV_END = pd.Timestamp("2022-12-31")      # end of the development sample (hold-out starts in 2023)
# Last Friday whose 20-day target window still ends in 2022: anything later would show
# 2023 slope moves, i.e. hold-out information (audit F11).
LAST_DEV_FRIDAY = DEV_END - pd.Timedelta(days=29)

EUR_COLOR, US_COLOR, INK, GREY = "#1F5FBF", "#D1495B", "#0F2147", "#8A94A6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E3E8EF", "grid.linewidth": 0.6,
                     "legend.frameon": False, "axes.edgecolor": GREY})

EVENTS = [("2008-09-15", "Lehman"), ("2011-11-01", "Euro debt\ncrisis"),
          ("2014-06-11", "ECB negative\nrates"), ("2020-03-15", "Covid"),
          ("2022-07-01", "2022\nhikes"), ("2026-10-01", "2026 oil\nshock")]


def load_slopes() -> pd.DataFrame:
    """2s10s slopes in bp. EUR uses ECB par yields: same convention as U.S. Treasury CMT yields."""
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    slopes = pd.DataFrame({
        "EUR": (panel["EUR_PAR_10Y"] - panel["EUR_PAR_2Y"]) * 100,
        "US": (panel["US_10Y"] - panel["US_2Y"]) * 100,
    })
    return panel, slopes


def plot_history(slopes: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axhline(0, color=INK, lw=0.8)
    for zone, color in (("US", US_COLOR), ("EUR", EUR_COLOR)):
        s = slopes[zone].dropna()
        ax.fill_between(s.index, s, 0, where=s < 0, color=color, alpha=0.15, lw=0)
        label = "Euro area (ECB AAA curve, par yields)" if zone == "EUR" else "United States (Treasuries)"
        ax.plot(s.index, s, color=color, lw=1.2, label=label)
    for date, text in EVENTS:
        x = pd.Timestamp(date)
        ax.axvline(x, color=GREY, lw=0.7, ls=":")
        ax.text(x, 305, text, fontsize=8, color="#4A5568", ha="center", va="bottom")
    last = slopes.dropna().iloc[-1]
    ax.set_title(f"2s10s slope (10Y minus 2Y yield), 2004–{slopes.index[-1]:%Y}  ·  latest: "
                 f"EUR {last['EUR']:+.0f} bp, US {last['US']:+.0f} bp",
                 loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_ylabel("basis points")
    ax.set_ylim(-130, 350)
    ax.legend(loc="lower left")
    ax.text(1.0, -0.12, "Shaded areas: inverted curve. Sources: ECB Data Portal, FRED.",
            transform=ax.transAxes, ha="right", fontsize=8, color=GREY)
    fig.tight_layout()
    fig.savefig(FIGURES / "slope_history.png", dpi=200)
    plt.close(fig)


def weekly_target(slopes: pd.DataFrame) -> pd.DataFrame:
    """Future 20-day change of the slope, sampled every Friday."""
    future_change = slopes.shift(-HORIZON) - slopes
    weekly = future_change[future_change.index.dayofweek == 4].dropna()
    return weekly.loc[:LAST_DEV_FRIDAY]          # development sample only


def plot_target(target: pd.DataFrame) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    stats = {}
    for ax, zone, color in ((axes[0], "EUR", EUR_COLOR), (axes[1], "US", US_COLOR)):
        y = target[zone]
        ax.hist(y, bins=np.arange(-80, 81, 4), color=color, alpha=0.85)
        ax.axvline(0, color=INK, lw=0.8)
        stats[zone] = {"weeks": len(y), "mean (bp)": y.mean(), "std (bp)": y.std(),
                       "share steepening": (y > 0).mean(), "share |change| > 15 bp": (y.abs() > 15).mean()}
        ax.set_title(f"{zone}: 20-day change in 2s10s", loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.text(0.98, 0.95, f"steepening: {(y > 0).mean():.0%}\nstd: {y.std():.1f} bp\nn = {len(y)} weeks",
                transform=ax.transAxes, ha="right", va="top", fontsize=9)
        ax.set_xlabel("basis points")
    axes[0].set_ylabel("number of weeks")
    fig.tight_layout()
    fig.savefig(FIGURES / "target_distribution.png", dpi=200)
    plt.close(fig)
    return pd.DataFrame(stats)


def candidate_factors(panel: pd.DataFrame, slopes: pd.DataFrame, zone: str) -> pd.DataFrame:
    """A first, simple version of the factors (the full feature set comes in src/features.py)."""
    other = "US" if zone == "EUR" else "EUR"
    if zone == "EUR":
        y2, y10, policy = panel["EUR_PAR_2Y"], panel["EUR_PAR_10Y"], panel["EUR_DFR"]
        infl, unemp = panel["EA_HICP_YOY"], panel["EA_UNRATE"]
    else:
        y2, y10, policy = panel["US_2Y"], panel["US_10Y"], panel["US_FFR"]
        infl, unemp = panel["US_CPI_YOY"], panel["US_UNRATE"]
    f = pd.DataFrame({
        ("Curve", "Slope level"): slopes[zone],
        ("Curve", "Slope change, past month"): slopes[zone].diff(HORIZON),
        ("Curve", "10Y yield level"): y10,
        ("Curve", "2Y yield volatility (3M)"): (y2.diff() * 100).rolling(60).std(),
        ("Policy", "2Y minus policy rate"): (y2 - policy) * 100,
        ("Inflation", "Headline inflation (YoY)"): infl,
        ("Inflation", "U.S. 10Y breakeven"): panel["US_BE10"],
        ("Activity", "Unemployment rate"): unemp,
        ("Risk", "VIX"): panel["VIX"],
        ("Risk", "U.S. Baa credit spread"): panel["US_BAA_SPREAD"],
        ("Risk", "Euro sovereign spread (all vs AAA, 10Y)"):
            (panel["EUR_ALLGOV_10Y"] - panel["EUR_10Y"]) * 100,
        ("Other", "Brent, % change past month"): panel["BRENT"].pct_change(HORIZON) * 100,
        ("Other", "EURUSD, % change past month"): panel["EURUSD"].pct_change(HORIZON) * 100,
        ("Other", f"{other} slope level"): slopes[other],
    })
    return f


def plot_correlations(panel: pd.DataFrame, slopes: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """Correlation between each factor (known on Friday t) and the slope change from t to t+20."""
    results, sizes = {}, []
    for zone in ("EUR", "US"):
        f = candidate_factors(panel, slopes, zone)
        f.columns = [f"{family} · {name}" for family, name in f.columns]
        # The "other zone slope" factor gets the same label in both zones, for the chart.
        f.columns = [c.replace("EUR slope level", "Other-zone slope level")
                      .replace("US slope level", "Other-zone slope level") for c in f.columns]
        data = f.join(target[zone].rename("target"), how="inner").dropna()
        results[zone] = data.drop(columns="target").corrwith(data["target"])
        sizes.append(len(data))
    corr = pd.DataFrame(results)

    # Overlapping 20-day targets: weekly observations are not independent. The number of
    # non-overlapping months is a fair count of independent observations; a correlation
    # inside +/- 2/sqrt(n) cannot be distinguished from zero at the usual 5% level.
    # (Smaller of the two zones' samples: the band is conservative for both.)
    n_independent = min(sizes) * 5 // HORIZON
    noise_band = 2 / np.sqrt(n_independent)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axvspan(-noise_band, noise_band, color="#EEF0F4", zorder=0)
    ax.text(0, -0.9, f"grey band: |r| < {noise_band:.2f}, not distinguishable from zero "
                     f"(~{n_independent} independent months)",
            ha="center", fontsize=8, color=GREY)
    pos = np.arange(len(corr))
    ax.barh(pos - 0.2, corr["EUR"], height=0.4, color=EUR_COLOR, label="EUR")
    ax.barh(pos + 0.2, corr["US"], height=0.4, color=US_COLOR, label="US")
    ax.set_yticks(pos, corr.index, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("correlation with the future 20-day change in the 2s10s slope")
    ax.set_title("Univariate correlations, weekly data, 2004–2022 (hold-out 2023–2026 excluded)",
                 loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "factor_correlations.png", dpi=200)
    plt.close(fig)
    return corr


def main() -> None:
    panel, slopes = load_slopes()
    plot_history(slopes)
    target = weekly_target(slopes)
    stats = plot_target(target)
    corr = plot_correlations(panel, slopes, target)

    print(f"Target statistics (20-day change in 2s10s, weekly, development sample "
          f"up to {LAST_DEV_FRIDAY:%Y-%m-%d}; hold-out excluded):")
    print(stats.round(3).to_string())
    print("\nCorrelation of each factor with the future 20-day slope change (2004-2022):")
    print(corr.round(3).to_string())
    print(f"\nFigures saved in {FIGURES}")


if __name__ == "__main__":
    main()
