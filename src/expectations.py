"""
Research addendum R1 + R2 (phase-e-plan.md, addendum 2, written before running):
what does the yield curve already know about its own future slope?

R1  Expectations-hypothesis regression on the 2s10s, per zone and horizon:
        realised change = alpha + beta x forward-implied change + error
    beta = 1 under the expectations hypothesis; beta < 1 points to a time-varying term premium.
    Also leg by leg (2-year and 10-year yields), and out of sample: "beta-scaled forwards"
    (alpha, beta re-estimated every year on past data only).
R2  The same for other curve segments: 2s5s, 5s10s, 10s30s (and 2s10s on the same curve).

Euro area: target 2s10s on par yields (as everywhere in the project); legs and segments on the
ECB spot curve. United States: constant-maturity yields (used as zero rates: approximation).

Outputs: reports/tables/expectations_insample.csv, expectations_oos.csv,
         reports/figures/expectations.png

How to run (project root):
    .venv/bin/python -m src.expectations
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED
from src.features import slopes
from src.models import DEV_END, FIGURES, TABLES, TEST_YEARS, long_run_variance, newey_west_t, r2_oos
from src.variants import MATURITIES, zero_rate

HORIZONS = {"1 week": (5, 1 / 52), "1 month": (20, 1 / 12), "3 months": (60, 3 / 12), "6 months": (126, 6 / 12)}
SEGMENTS = {"2s5s": (2, 5), "5s10s": (5, 10), "10s30s": (10, 30), "2s10s": (2, 10)}


# --- building blocks ---------------------------------------------------------------------
def curve(panel: pd.DataFrame, zone: str) -> pd.DataFrame:
    return pd.DataFrame({m: panel[c] for m, c in MATURITIES[zone].items()})


def forward(c: pd.DataFrame, T: float, h: float) -> pd.Series:
    """Forward rate for maturity T starting in h years: [(T+h) z(T+h) - h z(h)] / T."""
    return ((T + h) * zero_rate(c, T + h) - h * zero_rate(c, h)) / T


def implied_leg(c: pd.DataFrame, T: float, h: float) -> pd.Series:
    """Change in the T-year rate priced by the forwards over h years, in bp."""
    return (forward(c, T, h) - zero_rate(c, T)) * 100


def implied_segment(c: pd.DataFrame, a: float, b: float, h: float) -> pd.Series:
    return implied_leg(c, b, h) - implied_leg(c, a, h)


def ols_hac(y: np.ndarray, x: np.ndarray, lags: int) -> dict:
    """OLS of y on [1, x] with Newey-West standard errors."""
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        G = u[k:].T @ u[:-k]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(cov))
    return {"alpha": beta[0], "beta": beta[1], "se_beta": se[1],
            "t(beta=0)": beta[1] / se[1], "t(beta=1)": (beta[1] - 1) / se[1],
            "R2 (%)": 100 * (1 - e.var() / y.var()), "n": len(y)}


def fridays(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.index.dayofweek == 4]


def dev_cut(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rows whose n-business-day target window ends before 2023."""
    return df[df.index <= DEV_END - pd.Timedelta(days=int(np.ceil(n * 7 / 5)) + 1)]


# --- R1 / R2 -----------------------------------------------------------------------------
def series_for(panel: pd.DataFrame, zone: str) -> dict:
    """{name: (level in bp, implied-change function of h)} for the 2s10s target, the legs and segments."""
    c = curve(panel, zone)
    out = {"2s10s (target)": (slopes(panel)[zone],
                              lambda h: implied_segment(c, 2, 10, h))}
    for T in (2, 10):
        out[f"{T}-year leg"] = (zero_rate(c, T) * 100, lambda h, T=T: implied_leg(c, T, h))
    for name, (a, b) in SEGMENTS.items():
        out[f"{name} (spot)" if zone == "EUR" else name] = (
            (zero_rate(c, b) - zero_rate(c, a)) * 100, lambda h, a=a, b=b: implied_segment(c, a, b, h))
    return out


def in_sample(panel: pd.DataFrame, zone: str) -> list:
    rows = []
    for name, (level, implied) in series_for(panel, zone).items():
        for hname, (n, h) in HORIZONS.items():
            df = fridays(pd.DataFrame({"y": level.shift(-n) - level, "x": implied(h)})).dropna()
            df = dev_cut(df, n)
            res = ols_hac(df["y"].values, df["x"].values, lags=int(np.ceil(n / 5)) + 1)
            rows.append({"zone": zone, "series": name, "horizon": hname, **res})
    return rows


def out_of_sample(panel: pd.DataFrame, zone: str) -> list:
    rows = []
    for name, (level, implied) in series_for(panel, zone).items():
        if "leg" in name:
            continue
        for hname in ("1 month", "3 months"):
            n, h = HORIZONS[hname]
            df = dev_cut(fridays(pd.DataFrame({"y": level.shift(-n) - level, "x": implied(h)})).dropna(), n)
            purge = pd.Timedelta(days=int(np.ceil(n * 7 / 5)) + 1)
            preds = []
            for year in TEST_YEARS:
                start = pd.Timestamp(f"{year}-01-01")
                tr = df[df.index < start - purge]
                te = df[(df.index >= start) & (df.index < pd.Timestamp(f"{year + 1}-01-01"))]
                X = np.column_stack([np.ones(len(tr)), tr["x"]])
                a, b = np.linalg.lstsq(X, tr["y"].values, rcond=None)[0]
                preds.append(pd.DataFrame({"y": te["y"], "raw": te["x"], "scaled": a + b * te["x"]}))
            p = pd.concat(preds)
            lags = 2 * int(np.ceil(n / 5))
            rows.append({"zone": zone, "series": name, "horizon": hname, "weeks": len(p),
                         "raw forwards R2oos (%)": r2_oos(p["y"], p["raw"]),
                         "raw DM t": newey_west_t(p["y"] ** 2 - (p["y"] - p["raw"]) ** 2, lags),
                         "beta-scaled R2oos (%)": r2_oos(p["y"], p["scaled"]),
                         "beta-scaled DM t": newey_west_t(p["y"] ** 2 - (p["y"] - p["scaled"]) ** 2, lags),
                         "scaled vs raw DM t": newey_west_t((p["y"] - p["raw"]) ** 2 - (p["y"] - p["scaled"]) ** 2, lags)})
    return rows


def plot(ins: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    order = list(HORIZONS)
    colors = {"2s10s (target)": "#0F2147", "2-year leg": "#1FA2C9", "10-year leg": "#C8434F"}
    for ax, zone in zip(axes, ("EUR", "US")):
        for s, col in colors.items():
            d = ins[(ins.zone == zone) & (ins.series == s)].set_index("horizon").loc[order]
            x = np.arange(len(order))
            ax.errorbar(x, d["beta"], yerr=1.96 * d["se_beta"], color=col, marker="o", capsize=3, lw=1.3, label=s)
        ax.axhline(1, color="#8A94A6", ls="--", lw=1)
        ax.axhline(0, color="#1C2B4A", lw=0.6)
        ax.set_xticks(np.arange(len(order)), order)
        ax.set_title(f"{zone}: realised change on forward-implied change (beta, 95% band)", loc="left",
                     fontsize=10.5, color="#0F2147", fontweight="bold")
        ax.grid(True, color="#E3E8EF")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.99, 0.01, "beta = 1: the forwards are unbiased forecasts (expectations hypothesis). 2004-2022 Fridays, "
             "Newey-West bands.", ha="right", fontsize=8, color="#8A94A6")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "expectations.png", dpi=200)
    plt.close(fig)


def main() -> None:
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    ins = pd.DataFrame([r for z in ("EUR", "US") for r in in_sample(panel, z)])
    oos = pd.DataFrame([r for z in ("EUR", "US") for r in out_of_sample(panel, z)])
    ins.round(3).to_csv(TABLES / "expectations_insample.csv", index=False)
    oos.round(3).to_csv(TABLES / "expectations_oos.csv", index=False)
    plot(ins)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 200):
        print("R1/R2 in sample 2004-2022: realised = alpha + beta x forward-implied")
        print(ins.round(2).to_string(index=False))
        print("\nOut of sample 2010-2022: raw and beta-scaled forwards vs no change")
        print(oos.round(2).to_string(index=False))
    print("\nSaved: reports/tables/expectations_insample.csv, expectations_oos.csv, reports/figures/expectations.png")


if __name__ == "__main__":
    main()
