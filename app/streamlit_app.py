"""
Sovereign Curve Lab — website (Streamlit).

Reads only the small files in site_data/, written every business day by src/publish.py
(GitHub Actions, .github/workflows/daily.yml). No model is trained when a page loads.

Run locally (project root):
    .venv/bin/streamlit run app/streamlit_app.py
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site_data"
NAVY, BLUE, RED, MUTED = "#0F2147", "#1F5FBF", "#C8434F", "#5A6478"

st.set_page_config(page_title="Sovereign Curve Lab", page_icon="📈", layout="wide")


def load_json(name: str) -> dict | None:
    path = SITE / name
    return json.loads(path.read_text()) if path.exists() else None


def load_csv(name: str, **kw) -> pd.DataFrame | None:
    path = SITE / name
    return pd.read_csv(path, **kw) if path.exists() else None


FAMILY_COLORS = {"policy": NAVY, "inflation": "#E0A526", "risk": RED, "global": "#1FA2C9"}


def hold_out_banner(data: dict) -> None:
    if data.get("hold_out_mode"):
        st.warning(f"Development mode: data shown up to {data['as_of']}. Live data are switched on "
                   "after the single final test on 2023–2026.")


def fmt(x: float, unit: str = " bp") -> str:
    return f"{x + 0.0:+.1f}{unit}"          # + 0.0 turns -0.0 into +0.0


def zone_card(zone: str, z: dict) -> None:
    name = "Euro area — ECB AAA curve (par)" if zone == "EUR" else "United States — Treasuries"
    st.subheader(name)
    r, f, g, lw, d, rg = z["risk"], z["forwards"], z["regime"], z["last_week"], z["direction"], z["ranges_1m"]
    c1, c2, c3 = st.columns(3)
    c1.metric("2s10s", f"{z['slope_bp']:+.0f} bp", fmt(z["change_1w_bp"]) + " on the week")
    c2.metric("Priced by the forwards, 3 months", fmt(f["implied_change_3m_bp"]),
              help="Slope change already priced in today's curve (expectations hypothesis).")
    c3.metric("Expected volatility, next month", f"±{r['one_month_sd_bp']:.0f} bp",
              help="HAR forecast from past volatility of the slope (the best risk model out of sample).")
    st.markdown(
        f"- **What is priced.** The forwards price **{fmt(f['implied_change_1m_bp'])}** over 1 month and "
        f"**{fmt(f['implied_change_3m_bp'])}** over 3 months. A DV01-neutral **steepener** therefore earns "
        f"**{fmt(f['steepener_carry_roll_3m_bp'])}** of carry and roll-down over 3 months if the curve does not move "
        f"(a flattener the opposite).\n"
        f"- **Range.** Over the next month the 2s10s change should fall between **{fmt(rg['low_80_bp'])}** and "
        f"**{fmt(rg['high_80_bp'])}** with 80% probability (**{fmt(rg['low_90_bp'])}** to **{fmt(rg['high_90_bp'])}** at 90%): "
        f"centred on the forwards, wider when volatility is high. Calibrated on 2011–2022, where these ranges held "
        f"their coverage in volatile weeks as well as in calm ones.\n"
        f"- **Risk.** Expected volatility is higher than in {r['vol_percentile']}% of past months; probability of a move larger "
        f"than 15 bp within a month: **{r['prob_move_over_15bp']}%** (on average: {r['base_rate_over_15bp']}%).\n"
        f"- **Regime.** Central bank **{g['monetary_cycle']}** ({g['policy_change_6m_bp']:+d} bp in 6 months); "
        f"{'**stress** (VIX ' + str(g['vix']) + ')' if g['stress'] else 'no market stress (VIX ' + str(g['vix']) + ')'}; "
        f"curve **{g['curve']}**.\n"
        f"- **Last week** ({lw['week']}): {fmt(lw['actual_bp'])} — policy {fmt(lw['policy'], '')}, inflation "
        f"{fmt(lw['inflation'], '')}, risk {fmt(lw['risk'], '')}, other zone and FX {fmt(lw['global'], '')}, "
        f"unexplained {fmt(lw['unexplained_bp'], '')} bp.\n"
        f"- **Direction.** The 26-factor model says {fmt(d['model_forecast_1m_bp'])} over a month (typical move "
        f"±{d['typical_1m_move_bp']:.0f} bp). Out of sample it has no reliable skill, and in the U.S. the forwards "
        f"do better: treat it as indicative."
    )
    if "overnight" in z:
        o = z["overnight"]
        st.markdown(
            f"- **Read-across from New York.** The U.S. 2s10s moved {fmt(o['us_slope_chg_bp'])} on {o['us_session']} "
            f"(10-year {fmt(o['us_10y_chg_bp'])}). The U.S. market closes about five hours after Europe, and part of its "
            f"move shows up in the next euro session: about **{o['beta_us_slope']:.2f} bp** of euro 2s10s per bp of U.S. "
            f"2s10s, i.e. **{fmt(o['implied_eur_next_session_bp'])}** for the next session. Small but significant out of "
            f"sample (2010–2022); a rule of thumb to apply to the live U.S. close, not a trading signal."
        )


def page_today() -> None:
    st.title("Curve monitor")
    m = load_json("monitor.json")
    if m is None:
        st.info("No monitor published yet.")
        return
    hold_out_banner(m)
    st.caption(f"Data as of {m['as_of']}. 2s10s = 10-year minus 2-year government yield.")
    for zone in ("EUR", "US"):
        zone_card(zone, m["zones"][zone])
    e = m["eur_minus_us"]
    st.subheader("Euro area vs United States")
    st.markdown(f"EUR 2s10s minus US 2s10s: **{e['spread_bp']:+.0f} bp**; the forwards price a change of "
                f"**{e['implied_change_3m_bp']:+.1f} bp** in this gap over 3 months.")
    slopes = load_csv("slopes_weekly.csv", index_col=0, parse_dates=True)
    if slopes is not None:
        st.subheader("2s10s since 2004 (bp)")
        st.line_chart(slopes, color=[BLUE, RED])


def page_why() -> None:
    st.title("Why did the curve move?")
    st.markdown("Each week's change in the 2s10s is split into the contributions of drivers observed over the "
                "same week (rolling 3-year regression estimated on past weeks only). This explains moves after "
                "the fact; it is not a forecast.")
    att = load_csv("attribution_recent.csv", parse_dates=["week"])
    if att is None:
        st.info("No attribution published yet.")
        return
    zone = st.radio("Zone", ["EUR", "US"], horizontal=True)
    a = att[att.zone == zone].set_index("week")
    fam = {f: a[f"family_{f}"] for f in FAMILY_COLORS}
    chart = pd.DataFrame(fam)
    chart["unexplained"] = a["actual"] - a["fitted"] + a["intercept"]
    st.bar_chart(chart, color=list(FAMILY_COLORS.values()) + ["#C9CED8"])
    last = a.iloc[-1]
    st.markdown(f"**Last week ({a.index[-1]:%d %b %Y}):** the slope moved **{last['actual']:+.1f} bp**; "
                + ", ".join(f"{f} {last[f'family_{f}']:+.1f}" for f in FAMILY_COLORS) + " bp.")


def page_track_record() -> None:
    st.title("Track record")
    st.markdown("Out-of-sample backtest, 2010–2022: every forecast was made with data available at the time, "
                "by a model trained only on earlier years. The benchmark is \"no change\".")
    tr = load_csv("track_record.csv", parse_dates=["date"])
    if tr is None:
        st.info("No track record published yet.")
        return
    zone = st.radio("Zone", ["EUR", "US"], horizontal=True, key="tr_zone")
    t = tr[tr.zone == zone].set_index("date")
    gains = pd.DataFrame({
        "26-factor ridge model": (t["actual"] ** 2 - (t["actual"] - t["ridge"]) ** 2).cumsum() / 1000,
        "forward-implied change": (t["actual"] ** 2 - (t["actual"] - t["forward_implied"]) ** 2).cumsum() / 1000})
    st.line_chart(gains, color=[MUTED, NAVY])
    r2 = {c: 100 * (1 - ((t["actual"] - t[k]) ** 2).sum() / (t["actual"] ** 2).sum())
          for c, k in (("ridge", "ridge"), ("forwards", "forward_implied"))}
    st.caption(f"Cumulative reduction in squared error vs \"no change\" (thousand bp²): a rising line beats it. "
               f"Out-of-sample R²: ridge {r2['ridge']:+.1f}%, forwards {r2['forwards']:+.1f}%.")


# ---------------------------------------------------------------------------------------
def page_methodology() -> None:
    st.title("Methodology")
    st.markdown("""
**Question.** Can machine learning forecast the one-month change in the 2s10s slope (10-year minus
2-year government yield) of the euro area and U.S. curves — and explain what drives it?
One model per zone. Euro area: ECB AAA government curve, par yields (same convention as U.S.
constant-maturity Treasury yields).

**Data.** 37 series from the ECB Data Portal, FRED / ALFRED (St. Louis Fed) and Eurostat, since
September 2004, downloaded every business day by API.

**Point-in-time.** Every value is dated the day it became public. U.S. macro data are taken as
first released (ALFRED vintages), with 12-month changes computed inside one published version.
Limits stated openly: euro-area macro data are the latest revised version, dated with a
conservative publication lag; the NFCI is real-time from 2011 only. For the euro model, U.S.
market data (which close later in New York) are those of the previous business day.

**Evaluation.** Expanding walk-forward: train on the past, forecast the next calendar year,
2010 to 2022; yearly refits; a 29-day purge because one-month targets overlap; hyper-parameters
chosen by time-ordered cross-validation inside the training data. 2023–2026 is a hold-out used
once, at the end.

**Benchmarks and tests.** "No change" (the R² benchmark) and "always flattening" (the base rate
for directions); Diebold-Mariano and Pesaran-Timmermann-type tests with Newey-West errors;
a placebo that re-runs everything on time-shifted targets (50 draws).

**What the curve already prices.** The forward curve implies a slope change over any horizon
(expectations hypothesis); a DV01-neutral steepener earns minus that change in carry and roll-down if
nothing moves. Out of sample, this forward-implied change beats "no change" in the U.S. (R² +6% at
1 month, +16% at 3 months) and every estimated model; its predictability sits at the front end of the
curve (2s5s). The monitor's ranges are centred on it and scaled by the HAR volatility forecast
(split conformal prediction, calibrated on out-of-sample errors).

**Models tried.** OLS, ridge, LASSO, random forests, XGBoost, logistic direction models,
sign-restricted and reduced models, a neural network (multi-layer perceptron), at 1 and 3 months.
None beats the forwards; the most flexible ones do worst. Risk (how much the slope will move) is
predictable from its own past volatility (HAR model); macro-financial factors add nothing to it.

**Pre-registration.** Every model variant, benchmark and success criterion of the second phase
was written down before it was run, and every variant is reported, whether it works or not.

**Safeguards.** A data contract runs after every download (plausible bounds, staleness,
cross-checks of the same quantity from two sources); a critical failure stops the update and the
site keeps the last valid data. Automated tests check the absence of look-ahead, the purge and
the hold-out on every code change. The pipeline was audited independently.

**Use of AI.** The code was written with Claude (Anthropic) under the author's direction; design
choices, evaluation rules and interpretation are the author's; an independent AI review audited
the pipeline. The full prompt log is part of the project report.
""")


def page_data_status() -> None:
    st.title("Data status")
    status = load_json("status.json")
    if status is None:
        st.info("No data status published yet.")
        return
    ok = status.get("status") == "OK"
    (st.success if ok else st.error)(
        f"Data contract: **{status.get('status')}** — checked {status.get('checked_at', '?')}")
    if status.get("critical"):
        st.markdown("**Critical problems** (the update was stopped; the site shows the last valid data):")
        for m in status["critical"]:
            st.markdown(f"- {m}")
    st.subheader("Cross-source checks")
    for n in status.get("cross_checks", []):
        st.markdown(f"- {n}")
    if status.get("warnings"):
        st.subheader("Warnings")
        for m in status["warnings"]:
            st.markdown(f"- {m}")
    last = status.get("last_observation", {})
    if last:
        st.subheader("Last observation per series")
        st.dataframe(pd.DataFrame(sorted(last.items()), columns=["series", "last observation"]),
                     hide_index=True, use_container_width=True)
    if status.get("series_not_real_time"):
        st.caption("Model inputs not fully point-in-time (latest revised data): "
                   + ", ".join(status["series_not_real_time"]))


PAGES = {"Curve monitor": page_today, "Why": page_why, "Track record": page_track_record,
         "Methodology": page_methodology, "Data status": page_data_status}

with st.sidebar:
    st.markdown(f"<h2 style='color:{NAVY};margin-bottom:0'>Sovereign Curve Lab</h2>", unsafe_allow_html=True)
    st.caption("Euro area vs U.S. 2s10s — forecasts, risk and drivers")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.caption("Gaspard Boissier · MSc in Finance, emlyon business school · ML for Finance (Prof. G. Coqueret)")

PAGES[choice]()
