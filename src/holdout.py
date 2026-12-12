"""
Single hold-out test on 2023-2026 (phase-e-plan.md, finalists 1-11, confirmed 26 Nov 2026
before the hold-out was opened).

Rules (written before running):
- Same code as the development runs: every model is called through the functions of its own
  module; only the test years change (2023, 2024, 2025, 2026 instead of 2010-2022).
- Models refitted once a year on an expanding window (all earlier data, purged), no re-tuning,
  no new model, same metrics. Grids, features, benchmarks and thresholds are unchanged.
- The test is run ONCE, on the frozen data snapshot. Whatever comes out is reported.

Finalists:
     1. Ridge, 1 month, both zones, vs "no change"
     2. Forward-implied change, 1 and 3 months, both zones, vs "no change"
     3. U.S. direction logistic vs the base rate (Brier); EUR shown for information
     4. HAR vs random walk, and past-volatility logistic vs base rate (risk), both zones
     5. Attribution: out-of-sample explained share, both zones
     6. Strategies: always flatten / always steepen / ridge sign / direction logistic (and their
        volatility-managed versions), and the forward-sign position
     7. Beta-scaled forwards, 2s10s, 1 and 3 months, both zones
     8. Raw forwards on 2s5s, 5s10s, 10s30s, 1 and 3 months, both zones
     9. MLP, 1 month, both zones
    10. Next-day spillover U.S. -> euro area
    11. Conformal ranges: coverage of the 80% / 90% intervals

Check mode (--check): the same script with the DEVELOPMENT test years (2010-2022) must reproduce
the development tables. This verifies the script before the hold-out is opened; it reads nothing
after 2022.

Outputs (hold-out run): reports/holdout/*.csv, reports/holdout/holdout_summary.txt

How to run (project root):
    .venv/bin/python -m src.holdout --check     # verification on 2010-2022 (about 15 min)
    .venv/bin/python -m src.holdout             # THE hold-out test, run once (about 10 min)
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd

from src import attribution, expectations, models, neural, ranges, risk, spillover, strategy, trees, variants
from src.config import DATA_PROCESSED, PROJECT_ROOT
from src.features import slopes

warnings.filterwarnings("ignore")

CHECK = "--check" in sys.argv
YEARS = range(2010, 2023) if CHECK else range(2023, 2027)
END = models.DEV_END if CHECK else pd.Timestamp("2099-12-31")      # hold-out: all known targets
OUT = PROJECT_ROOT / "reports" / ("holdout_check" if CHECK else "holdout")
OUT.mkdir(parents=True, exist_ok=True)
LABEL = "2010-2022 (check of the script)" if CHECK else "2023-2026 (HOLD-OUT)"

# Same code, other test years: the modules read these globals when their functions are called.
for module in (models, risk, trees, variants, expectations, spillover, neural):
    module.TEST_YEARS = YEARS
    if hasattr(module, "DEV_END"):
        module.DEV_END = END

LOG = []


def show(title: str, table: pd.DataFrame, name: str) -> None:
    table.round(3).to_csv(OUT / f"{name}.csv", index=False)
    text = f"\n=== {title} ===\n" + table.round(2).to_string(index=False)
    print(text, flush=True)
    LOG.append(text)


def in_years(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df.index.year >= YEARS[0]) & (df.index.year <= YEARS[-1])]


def main() -> None:
    t0 = time.time()
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    LOG.append(f"Hold-out evaluation, test years {LABEL}\nData: panel_daily.csv, last date "
               f"{panel.index.max():%Y-%m-%d}; run {pd.Timestamp.now():%Y-%m-%d %H:%M}")

    preds = {}
    # --- 1 and 9. Ridge and MLP, 1 month -----------------------------------------------
    rows = []
    for zone in ("EUR", "US"):
        data = models.load_dev(zone)
        p, _, _ = models.walk_forward(data, only=("ridge",))
        p["mlp"] = neural.walk_forward(data)["mlp"]
        preds[zone] = {"main": p}
        p.to_csv(OUT / f"predictions_{zone}.csv")
        for m in ("hist_mean", "momentum", "ridge", "mlp"):
            r = models.evaluate(p, m)
            rows.append({"zone": zone, "model": m, "weeks": len(p),
                         **{k: r.get(k) for k in ("R2_oos vs naive (%)", "DM t-stat", "hit ratio (%)",
                                                  "base rate (%)", "PT t-stat")}})
    show("1 / 9. One-month 2s10s change vs 'no change' (ridge, MLP; benchmarks for context)",
         pd.DataFrame(rows), "1_9_ridge_mlp")

    # --- 2, 7, 8. Forwards: raw (2s10s, other segments) and beta-scaled ------------------
    rows = []
    for zone in ("EUR", "US"):
        data = variants.load(zone)
        p1, p3 = variants.walk_forward_1m(data), variants.walk_forward_3m(data)
        preds[zone]["variants"] = p1
        p1.join(p3.add_suffix("_3m"), how="outer").to_csv(OUT / f"variants_predictions_{zone}.csv")
        for h, p, lags in (("1 month", p1, 8), ("3 months", p3, 16)):
            rows.append({"zone": zone, "horizon": h, "model": "forward_implied", "weeks": len(p),
                         **variants.evaluate(p, "forward_implied", lags)})
    t2 = pd.DataFrame(rows).drop(columns=["R2_oos 2012-22 (%)"])
    show("2. Forward-implied 2s10s change vs 'no change'", t2, "2_forwards")
    seg = pd.DataFrame([r for z in ("EUR", "US") for r in expectations.out_of_sample(panel, z)])
    show("7 / 8. Raw and beta-scaled forwards by curve segment", seg, "7_8_segments")

    # --- 3. Direction logistic -----------------------------------------------------------
    rows = []
    for zone in ("EUR", "US"):
        p = trees.walk_forward(models.load_dev(zone), direction_only=True)
        preds[zone]["direction"] = p
        rows.append({"zone": zone, "finalist": zone == "US", "weeks": len(p), **trees.evaluate_direction(p)})
    show("3. Direction logistic vs base rate (finalist: U.S.)", pd.DataFrame(rows), "3_direction")

    # --- 4. Risk: HAR vs random walk, past-vol logistic vs base rate ---------------------
    rows = []
    for zone in ("EUR", "US"):
        p = risk.walk_forward(risk.load_dev(zone), only=("benchmarks only",))
        preds[zone]["risk"] = p
        p.to_csv(OUT / f"risk_predictions_{zone}.csv")
        y = p["vol_actual"]
        se = {m: (y - p[m]) ** 2 for m in ("vol_har", "vol_random_walk")}
        hist = pd.Series(np.nan, index=p.index)            # historical mean of log RV, past only
        full = risk.risk_table(zone).dropna(subset=["target_log_rv"])
        for year in YEARS:
            train, _ = models.split(full, year)
            hist[hist.index.year == year] = train["target_log_rv"].mean()
        se_hist = (y - hist) ** 2
        b = (p["big_actual"] - p["big_past_vol"]) ** 2
        b_base = (p["big_actual"] - p["big_base_rate"]) ** 2
        rows.append({"zone": zone, "weeks": len(p),
                     "HAR vs random walk (%)": 100 * (1 - se["vol_har"].sum() / se["vol_random_walk"].sum()),
                     "DM t (HAR vs RW)": models.newey_west_t(se["vol_random_walk"] - se["vol_har"]),
                     "HAR vs historical mean (%)": 100 * (1 - se["vol_har"].sum() / se_hist.sum()),
                     "DM t (HAR vs hist. mean)": models.newey_west_t(se_hist - se["vol_har"]),
                     "corr(HAR, realised)": np.corrcoef(p["vol_har"], y)[0, 1],
                     "past-vol logistic vs base rate, Brier (%)": 100 * (1 - b.sum() / b_base.sum()),
                     "DM t (Brier)": models.newey_west_t(b_base - b),
                     "AUC past-vol logistic": risk.roc_auc_score(p["big_actual"], p["big_past_vol"]),
                     "share of big moves (%)": 100 * p["big_actual"].mean()})
    show("4. Risk forecasts", pd.DataFrame(rows), "4_risk")

    # --- 5. Attribution ------------------------------------------------------------------
    results = {}
    for zone in ("EUR", "US"):
        t = attribution.rolling_attribution(attribution.weekly_changes(panel.loc[:END], zone))
        results[zone] = t if CHECK else in_years(t)     # check: all weeks, as in development
    rows = []
    for zone, t in results.items():
        share, lo, hi = attribution.explained_share(t)
        total = sum(t[f"family_{f}"].abs().mean() for f in attribution.FAMILY)
        rows.append({"zone": zone, "weeks": len(t), "explained share (%)": share, "95% band low": lo,
                     "95% band high": hi, **{f"{f} (% of contributions)": 100 * t[f"family_{f}"].abs().mean() / total
                                            for f in attribution.FAMILY}})
    show("5. Attribution of weekly moves (out of sample, rolling 3 years)", pd.DataFrame(rows), "5_attribution")

    # --- 6. Strategies -------------------------------------------------------------------
    rows = []
    for zone in ("EUR", "US"):
        s = slopes(panel)[zone]
        fri = pd.DataFrame({"slope": s, "implied_1w": variants.implied_slope_change(panel, zone, 1 / 52)})
        fri = fri[fri.index.dayofweek == 4]
        fri["next_change"] = fri["slope"].shift(-1) - fri["slope"]
        har = np.exp(preds[zone]["risk"]["vol_har"]).rename("har_vol")
        if not CHECK:   # past HAR forecasts (development out-of-sample) feed the expanding median
            dev_har = np.exp(pd.read_csv(DATA_PROCESSED / f"risk_predictions_{zone}.csv", index_col=0,
                                         parse_dates=True)["vol_har"])
            har = pd.concat([dev_har[dev_har.index < har.index.min()], har]).rename("har_vol")
        w = (preds[zone]["main"][["ridge"]].join(preds[zone]["direction"][["direction_prob_up"]])
             .join(har, how="left").join(fri).dropna(subset=["next_change", "ridge"]))
        pos = strategy.positions(w)
        if not CHECK:
            hist_scale = har.expanding().median().shift(1).fillna(har) / har
            scale = hist_scale.reindex(w.index).clip(upper=strategy.CAP)
            base = pos[[c for c in pos if not c.endswith("vol-managed")]]
            pos = pd.concat([base, base.mul(scale, axis=0).add_suffix(", vol-managed")], axis=1)
        pos["forward sign"] = np.sign(w["implied_1w"])
        for label, move in (("slope change", w["next_change"]), ("excess of forward", w["next_change"] - w["implied_1w"])):
            pl = strategy.pnl(pos, move, strategy.COST)
            for strat in pos:
                rows.append({"zone": zone, "P&L": label, "strategy": strat, "weeks": len(pl),
                             **strategy.stats(pl[strat], pos[strat])})
    show("6. Strategies, DV01-neutral 2s10s, 0.5 bp cost", pd.DataFrame(rows), "6_strategies")

    # --- 10. Spillover -------------------------------------------------------------------
    d = spillover.daily_table(panel)
    d = spillover.development_rows(d, panel.index)
    out = []
    for year in YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        tr = d[d.index < start - pd.Timedelta(days=3)]
        te = d[(d.index >= start) & (d.index < pd.Timestamp(f"{year + 1}-01-01"))]
        X = np.column_stack([np.ones(len(tr)), tr[spillover.REGRESSORS]])
        beta = np.linalg.lstsq(X, tr["target"].values, rcond=None)[0]
        f = np.column_stack([np.ones(len(te)), te[spillover.REGRESSORS]]) @ beta
        out.append(pd.DataFrame({"actual": te["target"], "forecast": f}, index=te.index))
    p = pd.concat(out)
    mv = p["actual"] != 0
    show("10. Next-day spillover U.S. -> euro area 2s10s", pd.DataFrame([{
        "days": len(p), "R2oos vs no change (%)": models.r2_oos(p["actual"], p["forecast"]),
        "DM t": models.newey_west_t(p["actual"] ** 2 - (p["actual"] - p["forecast"]) ** 2, 5),
        "hit ratio (%)": 100 * (np.sign(p.loc[mv, "forecast"]) == np.sign(p.loc[mv, "actual"])).mean(),
        "base rate (%)": 100 * max((p.loc[mv, "actual"] > 0).mean(), (p.loc[mv, "actual"] < 0).mean())}]),
        "10_spillover")

    # --- 11. Conformal ranges ------------------------------------------------------------
    rows = []
    for zone in ("EUR", "US"):
        new = preds[zone]["variants"][["actual", "forward_implied"]].join(
            np.exp(preds[zone]["risk"]["vol_har"]).rename("vol"), how="inner")
        if not CHECK:   # calibration history = development out-of-sample weeks (2010-2022)
            old = ranges.inputs(zone)[["actual", "forward_implied", "vol"]]
            new = pd.concat([old[old.index < new.index.min()], new])
        dd = new.dropna().copy()
        dd["scale"] = dd["vol"] * np.sqrt(20)
        dd["err"] = dd["actual"] - dd["forward_implied"]
        dd["norm_err"] = dd["err"] / dd["scale"]
        years = range(2011, 2023) if CHECK else YEARS
        for level in ranges.LEVELS:
            parts = []
            for year in years:
                start = pd.Timestamp(f"{year}-01-01")
                past, test = dd[dd.index < start - models.PURGE], dd[dd.index.year == year].copy()
                if test.empty:
                    continue
                q_a, q_c = np.quantile(past["norm_err"].abs(), level), np.quantile(past["err"].abs(), level)
                test["in_adaptive"] = test["err"].abs() <= q_a * test["scale"]
                test["in_constant"] = test["err"].abs() <= q_c
                test["width_adaptive"], test["width_constant"] = 2 * q_a * test["scale"], 2 * q_c
                test["volatile"] = test["vol"] > past["vol"].quantile(2 / 3)
                parts.append(test)
            t = pd.concat(parts)
            for regime, g in (("all weeks", t), ("calm weeks", t[~t["volatile"]]), ("volatile weeks", t[t["volatile"]])):
                rows.append({"zone": zone, "level (%)": int(level * 100), "weeks": regime, "n": len(g),
                             "coverage adaptive (%)": 100 * g["in_adaptive"].mean(),
                             "coverage constant (%)": 100 * g["in_constant"].mean(),
                             "avg width adaptive (bp)": g["width_adaptive"].mean(),
                             "avg width constant (bp)": g["width_constant"].mean()})
    show("11. Calibrated 1-month ranges (centre = forwards, scale = HAR)", pd.DataFrame(rows), "11_ranges")

    LOG.append(f"\nRun time: {(time.time() - t0) / 60:.1f} min")
    (OUT / "holdout_summary.txt").write_text("\n".join(LOG) + "\n")
    print(f"\nSaved: {OUT.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
