"""
Research addendum R3 (phase-e-plan.md, addendum 2, written before running), United States:
are 2s10s moves about expected policy rates or about the term premium?

Kim-Wright model of the Federal Reserve Board (FRED: THREEFY2, THREEFY10 fitted zero-coupon
yields; THREEFYTP2, THREEFYTP10 term premia). Expected-rate component = fitted yield - term premium.
    slope (fitted)        = y10 - y2
    term-premium slope    = tp10 - tp2
    expectations slope    = (y10 - tp10) - (y2 - tp2)
(a) Variance decomposition of weekly and monthly changes of the fitted slope.
(b) The expectations-hypothesis regression of R1 with the level of the term-premium slope added.
Caveat: the Kim-Wright series are re-estimated by the Fed (latest vintage): descriptive use only.

Output: reports/tables/term_premium.csv

How to run (project root):
    .venv/bin/python -m src.term_premium              # downloads the four series if missing
    .venv/bin/python -m src.term_premium --download   # forces a fresh download
"""

import sys

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, DATA_RAW
from src.expectations import dev_cut, fridays, ols_hac
from src.features import slopes
from src.models import TABLES
from src.variants import implied_slope_change


KW_SERIES = ("THREEFY2", "THREEFY10", "THREEFYTP2", "THREEFYTP10")


def download_kw(force: bool = False) -> None:
    """Kim-Wright series from FRED (latest vintage) -> data/raw/KW_<id>.csv (date, value)."""
    from src.sources import fetch_fred                       # needs the FRED key only when used
    for sid in KW_SERIES:
        path = DATA_RAW / f"KW_{sid}.csv"
        if force or not path.exists():
            fetch_fred(sid, "2004-01-01").to_csv(path, index=False)
            print(f"  downloaded {sid}")


def load_kw() -> pd.DataFrame:
    s = {sid: pd.read_csv(DATA_RAW / f"KW_{sid}.csv", parse_dates=["date"]).set_index("date")["value"]
         for sid in KW_SERIES}
    kw = pd.DataFrame(s).dropna() * 100                          # bp
    out = pd.DataFrame({"slope": kw["THREEFY10"] - kw["THREEFY2"],
                        "tp_slope": kw["THREEFYTP10"] - kw["THREEFYTP2"]})
    out["exp_slope"] = out["slope"] - out["tp_slope"]
    return out


def decomposition(kw: pd.DataFrame, n: int, label: str) -> dict:
    k = kw[kw.index.dayofweek == 4]
    step = max(n // 5, 1)                                         # weeks between observations
    ch = (k - k.shift(step)).iloc[::step].dropna()
    ch = ch[(ch.index.year >= 2004) & (ch.index.year <= 2022)]
    v = ch["slope"].var()
    return {"horizon": label, "observations": len(ch),
            "expectations share (%)": 100 * ch["exp_slope"].var() / v,
            "term-premium share (%)": 100 * ch["tp_slope"].var() / v,
            "covariance share (%)": 100 * 2 * ch[["exp_slope", "tp_slope"]].cov().iloc[0, 1] / v,
            "corr(expectations, term premium)": ch["exp_slope"].corr(ch["tp_slope"])}


def regression_with_tp(panel: pd.DataFrame, kw: pd.DataFrame) -> list:
    s = slopes(panel)["US"]
    rows = []
    for label, n, h in (("1 month", 20, 1 / 12), ("3 months", 60, 3 / 12)):
        df = pd.DataFrame({"y": s.shift(-n) - s, "x": implied_slope_change(panel, "US", h),
                           "tp": kw["tp_slope"].reindex(s.index).ffill()})
        df = dev_cut(fridays(df).dropna(), n)
        lags = int(np.ceil(n / 5)) + 1
        base = ols_hac(df["y"].values, df["x"].values, lags)
        X = np.column_stack([np.ones(len(df)), df[["x", "tp"]].values])
        b, *_ = np.linalg.lstsq(X, df["y"].values, rcond=None)
        e = df["y"].values - X @ b
        u = X * e[:, None]
        S = u.T @ u
        for k in range(1, lags + 1):
            G = u[k:].T @ u[:-k]
            S += (1 - k / (lags + 1)) * (G + G.T)
        inv = np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(inv @ S @ inv))
        rows.append({"horizon": label, "beta forwards alone": base["beta"], "t": base["t(beta=0)"],
                     "R2 alone (%)": base["R2 (%)"], "beta forwards (with TP)": b[1], "t (with TP)": b[1] / se[1],
                     "gamma term-premium slope": b[2], "t gamma": b[2] / se[2],
                     "R2 with TP (%)": 100 * (1 - e.var() / df["y"].var())})
    return rows


def main() -> None:
    download_kw(force="--download" in sys.argv)
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    kw = load_kw()
    cmt = slopes(panel)["US"]
    corr = (kw["slope"].diff().reindex(cmt.index).corr(cmt.diff()))
    dec = pd.DataFrame([decomposition(kw, n, l) for l, n in (("1 week", 5), ("1 month", 20), ("3 months", 60))])
    reg = pd.DataFrame(regression_with_tp(panel, kw))
    with open(TABLES / "term_premium.csv", "w") as f:
        f.write(f"# daily-change correlation, Kim-Wright fitted 2s10s vs CMT 2s10s: {corr:.3f}\n")
        dec.round(3).to_csv(f, index=False)
        f.write("\n")
        reg.round(3).to_csv(f, index=False)
    print(f"Kim-Wright fitted 2s10s vs constant-maturity 2s10s, daily changes: correlation {corr:.3f}")
    print("\n(a) Where do U.S. 2s10s moves come from? Variance shares, 2004-2022")
    print(dec.round(2).to_string(index=False))
    print("\n(b) Expectations-hypothesis regression with the term-premium slope added (descriptive)")
    print(reg.round(2).to_string(index=False))
    print("\nSaved: reports/tables/term_premium.csv")


if __name__ == "__main__":
    main()
