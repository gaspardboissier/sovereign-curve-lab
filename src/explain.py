"""
Explainability and regimes (phase-e-plan.md, addendum of 26 Nov 2026, written before running).

1. Grouped permutation importance, out of sample: for each test year, the year's fitted model is
   applied to test data in which all features of one family are shuffled together; importance =
   increase in MSE (ridge) or Brier score (direction logistic), in %. 20 repetitions.
2. Exact SHAP for the linear model (ridge): contribution = coefficient x standardised deviation
   from the training mean, in bp, summed by family.
3. Regimes, from information available at t only: monetary cycle (policy-rate change over 6
   months), stress (VIX above the 80th percentile of its past), curve shape (inverted or not).
   Per regime: R2oos of ridge, hit ratio vs base rate, Brier skill of the direction logistic,
   HAR score vs random walk. Descriptive only.

Outputs: reports/tables/importance.csv, shap_by_family.csv, regimes.csv

How to run (project root):
    .venv/bin/python -m src.explain
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.config import DATA_PROCESSED
from src.features import FAMILIES, slopes
from src.models import SEED, TABLES, TEST_YEARS, load_dev, make_models, r2_oos, split
from src.trees import GRID_LOGIT, tuned

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # small-penalty fits
warnings.filterwarnings("ignore", category=UserWarning)          # library notices (xgboost, joblib)
N_REPEATS = 20
MIN_WEEKS = 26


def family_columns() -> dict:
    fam = {}
    for feature, family in FAMILIES.items():
        fam.setdefault(family, []).append(feature)
    return fam


def importance_and_shap(zone: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_dev(zone)
    X = list(FAMILIES)
    fams = family_columns()
    rng = np.random.default_rng(SEED)
    sse = {"ridge": {"base": 0.0, **{f: np.zeros(N_REPEATS) for f in fams}},
           "direction": {"base": 0.0, **{f: np.zeros(N_REPEATS) for f in fams}}}
    shap_rows = []
    for year in TEST_YEARS:
        tr, te = split(data, year)
        y_tr, y_te = tr["target"].values, te["target"].values
        up_te = (y_te > 0).astype(float)
        ridge = make_models()["ridge"].fit(tr[X], y_tr)
        logit = tuned(LogisticRegression(max_iter=5000), GRID_LOGIT, "neg_brier_score").fit(tr[X], (y_tr > 0).astype(int))
        sse["ridge"]["base"] += ((y_te - ridge.predict(te[X])) ** 2).sum()
        sse["direction"]["base"] += ((up_te - logit.predict_proba(te[X])[:, 1]) ** 2).sum()
        for f, cols in fams.items():
            for r in range(N_REPEATS):
                perm = rng.permutation(len(te))
                Xp = te[X].copy()
                Xp[cols] = te[cols].values[perm]
                sse["ridge"][f][r] += ((y_te - ridge.predict(Xp)) ** 2).sum()
                sse["direction"][f][r] += ((up_te - logit.predict_proba(Xp)[:, 1]) ** 2).sum()
        # exact SHAP of the linear model: coefficient x standardised deviation from the training mean
        pipe = ridge.best_estimator_
        scaler, model = pipe.named_steps["scale"], pipe.named_steps["model"]
        contrib = model.coef_ * (te[X].values - scaler.mean_) / scaler.scale_
        c = pd.DataFrame(contrib, index=te.index, columns=X)
        shap_rows.append(pd.DataFrame({f: c[cols].sum(axis=1) for f, cols in fams.items()}))
    imp = pd.DataFrame([{"zone": zone, "model": m, "family": f,
                         "importance (% increase in loss)": 100 * (sse[m][f].mean() / sse[m]["base"] - 1),
                         "sd over repeats": 100 * sse[m][f].std() / sse[m]["base"]}
                        for m in sse for f in fams])
    shap = pd.concat(shap_rows)
    shap_summary = pd.DataFrame({"zone": zone, "family": shap.columns,
                                 "mean |contribution| (bp)": shap.abs().mean().values,
                                 "share (%)": 100 * shap.abs().mean().values / shap.abs().mean().sum()})
    return imp, shap_summary


def regimes(zone: str) -> pd.DataFrame:
    panel = pd.read_csv(DATA_PROCESSED / "panel_daily.csv", index_col=0, parse_dates=True)
    policy = panel["EUR_DFR" if zone == "EUR" else "US_FFR"] * 100
    cycle = np.select([policy.diff(126) >= 25, policy.diff(126) <= -25], ["hiking", "cutting"], "on hold")
    vix = panel["VIX"]
    stress = np.where(vix > vix.expanding(min_periods=250).quantile(0.8), "stress", "calm")
    shape = np.where(slopes(panel)[zone] < 0, "inverted", "positive")
    lab = pd.DataFrame({"monetary cycle": cycle, "stress": stress, "curve": shape}, index=panel.index)

    p = pd.read_csv(DATA_PROCESSED / f"predictions_{zone}.csv", index_col=0, parse_dates=True)
    d = pd.read_csv(DATA_PROCESSED / f"trees_predictions_{zone}.csv", index_col=0, parse_dates=True)
    r = pd.read_csv(DATA_PROCESSED / f"risk_predictions_{zone}.csv", index_col=0, parse_dates=True)
    df = p[["actual", "ridge"]].join(d[["direction_prob_up", "base_rate_up"]]).join(
        r[["vol_actual", "vol_har", "vol_random_walk"]]).join(lab)
    rows = []
    for dim in ("monetary cycle", "stress", "curve"):
        for regime, g in df.groupby(dim):
            if len(g) < MIN_WEEKS:
                continue
            moving = g["actual"] != 0
            y_up = (g.loc[moving, "actual"] > 0).astype(float)
            hit = (np.sign(g.loc[moving, "ridge"]) == np.sign(g.loc[moving, "actual"])).mean()
            b = ((g.loc[moving, "direction_prob_up"] - y_up) ** 2).sum()
            b0 = ((g.loc[moving, "base_rate_up"] - y_up) ** 2).sum()
            se_h = ((g["vol_actual"] - g["vol_har"]) ** 2).sum()
            se_rw = ((g["vol_actual"] - g["vol_random_walk"]) ** 2).sum()
            rows.append({"zone": zone, "dimension": dim, "regime": regime, "weeks": len(g),
                         "ridge R2oos (%)": r2_oos(g["actual"], g["ridge"]),
                         "ridge hit (%)": 100 * hit,
                         "flattening share (%)": 100 * (g.loc[moving, "actual"] < 0).mean(),
                         "direction Brier skill (%)": 100 * (1 - b / b0),
                         "HAR vs random walk (%)": 100 * (1 - se_h / se_rw)})
    return pd.DataFrame(rows)


def main() -> None:
    imps, shaps, regs = [], [], []
    for zone in ("EUR", "US"):
        imp, shap = importance_and_shap(zone)
        imps.append(imp)
        shaps.append(shap)
        regs.append(regimes(zone))
        print(f"{zone} done", flush=True)
    imp, shap, reg = pd.concat(imps), pd.concat(shaps), pd.concat(regs)
    imp.round(2).to_csv(TABLES / "importance.csv", index=False)
    shap.round(2).to_csv(TABLES / "shap_by_family.csv", index=False)
    reg.round(2).to_csv(TABLES / "regimes.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\nGrouped permutation importance (out of sample, 2010-2022):")
        print(imp.pivot_table(index="family", columns=["zone", "model"],
                              values="importance (% increase in loss)").round(1).to_string())
        print("\nRidge forecast explained by family (exact SHAP, mean |contribution|):")
        print(shap.pivot_table(index="family", columns="zone", values="share (%)").round(1).to_string())
        print("\nRegimes (descriptive):")
        print(reg.round(1).to_string(index=False))
    print("\nSaved: reports/tables/importance.csv, shap_by_family.csv, regimes.csv")


if __name__ == "__main__":
    main()
