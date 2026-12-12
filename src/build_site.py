"""
Builds the public website: static HTML pages in _site/, from the small files in site_data/
(written by src/publish.py) and the result tables in reports/tables/.

Nothing is computed when a visitor opens a page: GitHub Actions runs the data pipeline, then
src.publish, then this script, every business day, and publishes _site/ on GitHub Pages.

    site/templates/   page templates (Jinja2)
    site/static/      stylesheet, chart script, Archivo font (self-hosted), Plotly (self-hosted)

Charts are Plotly figures written here as plain dictionaries (data + layout) and drawn in the
browser by site/static/charts.js.

How to run (project root):
    .venv/bin/python -m src.build_site          then open _site/index.html
"""

import html
import json
import shutil
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader

from src.config import PROJECT_ROOT

SITE_DATA = PROJECT_ROOT / "site_data"
TABLES = PROJECT_ROOT / "reports" / "tables"
HOLDOUT = PROJECT_ROOT / "reports" / "holdout"          # the single hold-out test (src/holdout.py)
SOURCE = PROJECT_ROOT / "site"
OUT = PROJECT_ROOT / "_site"

INK, INK2, INK3, RULE, GRID = "#14202f", "#4e5a6b", "#7a8594", "#d5dce5", "#e6ebf1"
ZONE = {"EUR": "#2456d6", "US": "#e0691f"}
ZONE_LIGHT = {"EUR": "#a9bdf0", "US": "#f3c3a3"}
ZONE_TINT = {"EUR": "#eef3ff", "US": "#fff3ea"}
ZONE_BRIGHT = {"EUR": "#5b8cff", "US": "#ff8a3d"}             # on the dark home-page hero
FAMILY = {"policy": "#6a4ce2", "inflation": "#f2a600", "risk": "#ec4647", "global": "#00b894"}
FAMILY_LABEL = {"policy": "Policy front end", "inflation": "Inflation", "risk": "Risk",
                "global": "Other zone and FX"}
UNEXPLAINED = "#c5ccd6"
ZONE_NAME = {"EUR": "Euro area", "US": "United States"}
NAV = [("index.html", "Monitor"), ("dashboard.html", "Dashboard"), ("why.html", "Why it moved"), ("research.html", "Research"),
       ("track.html", "Track record"), ("method.html", "Method"), ("data.html", "Data")]
MINUS = "−"


# --- formatting --------------------------------------------------------------------------
def rnd(x: float, digits: int) -> float:
    """Round half away from zero (0.25 -> 0.3, as on the slides), not Python's round-half-to-even."""
    q = Decimal(1).scaleb(-digits)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)) + 0.0


def signed(x: float, unit: str = " bp", digits: int = 1) -> str:
    """+1.5 bp / −2.0 bp, with a real minus sign; −0.0 shown as 0.0."""
    v = rnd(x, digits)
    s = f"{abs(v):.{digits}f}{unit}"
    return ("+" if v > 0 else MINUS if v < 0 else "") + s


def plain(x: float, digits: int = 1) -> str:
    v = rnd(x, digits)
    return (MINUS if v < 0 else "") + f"{abs(v):.{digits}f}"


def long_date(d: str) -> str:
    return pd.Timestamp(d).strftime("%-d %B %Y")


def html_table(df: pd.DataFrame, digits: int = 1) -> str:
    fmt = lambda v: html.escape(plain(v, digits) if isinstance(v, (int, float, np.floating)) and not pd.isna(v)
                                else ("" if pd.isna(v) else str(v)))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


# --- charts ------------------------------------------------------------------------------
def layout(**kw) -> dict:
    base = {
        "font": {"family": "Archivo, Helvetica Neue, Arial, sans-serif", "size": 13, "color": INK2},
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 52, "r": 16, "t": 12, "b": 44},
        "hovermode": "x unified",
        "hoverlabel": {"bgcolor": "#ffffff", "bordercolor": RULE, "font": {"color": INK, "size": 13}},
        "legend": {"orientation": "h", "x": 0, "y": 1.08, "font": {"size": 12}},
        "xaxis": {"gridcolor": GRID, "linecolor": RULE, "zeroline": False, "ticks": "outside", "tickcolor": RULE},
        "yaxis": {"gridcolor": GRID, "linecolor": RULE, "zeroline": True, "zerolinecolor": RULE},
    }
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return base


def curves_chart(m: dict, dark: bool = False) -> dict:
    labels = {0.25: "3M", 1.0: "1Y", 2.0: "2Y", 5.0: "5Y", 10.0: "10Y", 30.0: "30Y"}
    colour = ZONE_BRIGHT if dark else ZONE
    ring, txt, grid = ("#0e1b33", "#9fb0cc", "#24365a") if dark else ("#ffffff", INK2, GRID)
    data = []
    for zone in ("EUR", "US"):
        c = m["zones"][zone]["curve"]
        x = [labels[t] for t in c["maturities"]]
        name = ZONE_NAME[zone]
        data += [
            {"x": x, "y": c["month_ago"], "name": f"{name}, a month ago", "mode": "lines", "opacity": 0.45 if dark else 1,
             "line": {"color": colour[zone] if dark else ZONE_LIGHT[zone], "width": 1.6}, "hovertemplate": "%{y:.2f}%"},
            {"x": x, "y": c["forward_3m"], "name": f"{name}, priced in 3 months", "mode": "lines",
             "line": {"color": colour[zone], "width": 2, "dash": "dash"}, "hovertemplate": "%{y:.2f}%"},
            {"x": x, "y": c["today"], "name": f"{name}, today", "mode": "lines+markers",
             "line": {"color": colour[zone], "width": 3.2}, "marker": {"size": 9, "color": colour[zone],
                                                                       "line": {"color": ring, "width": 2}},
             "hovertemplate": "%{y:.2f}%"},
        ]
    notes = [{"x": "30Y", "y": m["zones"][z]["curve"]["today"][-1], "text": f"<b>{ZONE_NAME[z]}</b>", "showarrow": False,
              "xanchor": "left", "xshift": 12, "font": {"color": colour[z], "size": 14}} for z in ("EUR", "US")]
    compact = {"margin": {"l": 44, "r": 12, "t": 16, "b": 36},
               "annotations": [{**a, "xanchor": "right", "xshift": 0, "yshift": 18, "font": {**a["font"], "size": 12}} for a in notes]}
    return {"compact": compact, "data": data, "layout": layout(
        margin={"l": 48, "r": 120, "t": 16, "b": 40}, showlegend=False, annotations=notes,
        font={"color": txt},
        hoverlabel={"bgcolor": "#13244a" if dark else "#ffffff", "bordercolor": grid,
                    "font": {"color": "#ffffff" if dark else INK, "size": 13}},
        yaxis={"ticksuffix": "%", "zeroline": False, "tickformat": ".1f", "gridcolor": grid, "linecolor": grid},
        xaxis={"type": "category", "showgrid": False, "linecolor": grid, "tickcolor": grid})}


def history_chart(slopes: pd.DataFrame) -> dict:
    data = [{"x": slopes.index.strftime("%Y-%m-%d").tolist(), "y": slopes[z].round(1).tolist(), "name": ZONE_NAME[z],
             "mode": "lines", "line": {"color": ZONE[z], "width": 2}, "hovertemplate": "%{y:.0f} bp"}
            for z in ("EUR", "US")]
    return {"data": data, "layout": layout(
        yaxis={"ticksuffix": " bp"},
        xaxis={"type": "date", "rangeselector": {
            "buttons": [{"count": 1, "label": "1 year", "step": "year", "stepmode": "backward"},
                        {"count": 5, "label": "5 years", "step": "year", "stepmode": "backward"},
                        {"step": "all", "label": "Since 2004"}],
            "x": 1, "xanchor": "right", "y": 1.1, "bgcolor": "#f3f5f8", "activecolor": RULE, "font": {"size": 12}}},
        legend={"y": 1.1})}


def why_chart(a: pd.DataFrame) -> dict:
    x = a.index.strftime("%Y-%m-%d").tolist()
    data = [{"type": "bar", "x": x, "y": a[f"family_{f}"].round(2).tolist(), "name": FAMILY_LABEL[f],
             "marker": {"color": FAMILY[f], "line": {"color": "#ffffff", "width": 1}}, "hovertemplate": "%{y:+.1f} bp"}
            for f in FAMILY]
    unexplained = a["actual"] - a["fitted"] + a["intercept"]
    data.append({"type": "bar", "x": x, "y": unexplained.round(2).tolist(), "name": "Unexplained",
                 "marker": {"color": UNEXPLAINED, "line": {"color": "#ffffff", "width": 1}}, "hovertemplate": "%{y:+.1f} bp"})
    data.append({"type": "scatter", "mode": "markers", "x": x, "y": a["actual"].round(2).tolist(), "name": "Actual change",
                 "marker": {"color": INK, "size": 8, "line": {"color": "#ffffff", "width": 2}}, "hovertemplate": "%{y:+.1f} bp"})
    return {"data": data, "layout": layout(barmode="relative", bargap=0.25, showlegend=False,
                                           yaxis={"ticksuffix": " bp"}, xaxis={"type": "date"})}


def track_chart(t: pd.DataFrame) -> dict:
    gain = lambda f: ((t["actual"] ** 2 - (t["actual"] - t[f]) ** 2).cumsum() / 1000).round(3).tolist()
    x = t.index.strftime("%Y-%m-%d").tolist()
    data = [{"x": x, "y": gain("forward_implied"), "name": "Forward-implied change", "mode": "lines",
             "line": {"color": INK, "width": 2.2}, "hovertemplate": "%{y:.1f}"},
            {"x": x, "y": gain("ridge"), "name": "26-factor ridge model", "mode": "lines",
             "line": {"color": INK3, "width": 2}, "hovertemplate": "%{y:.1f}"}]
    hold = t[t["sample"] == "hold-out"].index if "sample" in t else []
    shapes, notes = [], []
    if len(hold):                                       # shade the single hold-out test
        start = hold.min().strftime("%Y-%m-%d")
        shapes = [{"type": "rect", "xref": "x", "yref": "paper", "x0": start, "x1": x[-1], "y0": 0, "y1": 1,
                   "fillcolor": "rgba(0,163,131,0.08)", "line": {"width": 0}, "layer": "below"}]
        notes = [{"xref": "x", "yref": "paper", "x": start, "y": 1, "xanchor": "left", "yanchor": "top",
                  "text": " hold-out test", "showarrow": False, "font": {"size": 11, "color": "#00a383"}}]
    return {"data": data, "layout": layout(yaxis={"title": {"text": "thousand bp²", "font": {"size": 12}}},
                                           shapes=shapes, annotations=notes)}


def hbar(rows: list, xtitle: str, clip: tuple | None = None, height_per_row: int = 30) -> dict:
    """Horizontal bars; rows = [(label, value, colour)]. Values outside `clip` are drawn at the edge
    and labelled with their true value."""
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    cols = [r[2] for r in rows][::-1]
    shown = [min(max(v, clip[0]), clip[1]) if clip else v for v in vals]
    text = [plain(v) + ("%" if "%" in xtitle else "") for v in vals]
    # long negative bars carry their label inside (white), the others just outside the bar end
    inside = [bool(clip) and v < clip[0] * 0.5 for v in vals]
    trace = {"type": "bar", "orientation": "h", "y": labels, "x": shown, "marker": {"color": cols},
             "text": text, "textposition": ["inside" if i else "outside" for i in inside],
             "insidetextanchor": "start", "cliponaxis": False, "hoverinfo": "skip",
             "textfont": {"color": ["#ffffff" if i else INK for i in inside], "size": 12}}
    xr = [clip[0] * 1.08, clip[1] * 1.25] if clip else None
    return {"data": [trace], "layout": layout(
        hovermode=False, showlegend=False, bargap=0.35, margin={"l": 190, "r": 40, "t": 8, "b": 44},
        xaxis={"title": {"text": xtitle, "font": {"size": 12}}, "zeroline": True, "zerolinecolor": INK3,
               **({"range": xr} if xr else {})},
        yaxis={"gridcolor": "rgba(0,0,0,0)", "zeroline": False, "automargin": True}),
        }


def grouped_bars(categories: list, series: dict, title: str, fmt: str = ".1f") -> dict:
    """Horizontal grouped bars (labels stay readable); series = {name: (values, colour)}, first
    category at the top. Values are written at the end of each bar."""
    data = [{"type": "bar", "orientation": "h", "y": categories, "x": [round(v, 2) for v in vals], "name": name,
             "marker": {"color": col}, "text": [plain(v, 2 if fmt == ".2f" else 1) for v in vals],
             "textposition": "outside", "cliponaxis": False, "textfont": {"size": 11, "color": INK},
             "hovertemplate": f"%{{x:{fmt}}}"} for name, (vals, col) in series.items()]
    return {"data": data, "layout": layout(
        barmode="group", bargap=0.28, bargroupgap=0.06, hovermode="closest",
        margin={"l": 10, "r": 40, "t": 12, "b": 44},
        xaxis={"title": {"text": title, "font": {"size": 12}}, "zeroline": True, "zerolinecolor": INK3},
        yaxis={"type": "category", "autorange": "reversed", "gridcolor": "rgba(0,0,0,0)", "automargin": True},
        legend={"orientation": "h", "x": 0, "y": 1.12, "traceorder": "normal"})}


# --- small inline SVG figures (monitor) --------------------------------------------------
def range_svg(r: dict, zone: str, span: float = 40.0) -> str:
    """Horizontal scale in bp, 90% band (light), 80% band (zone colour), centre and zero ticks."""
    span = max(span, abs(r["low_90_bp"]) + 5, abs(r["high_90_bp"]) + 5)
    w, h, pad = 340, 58, 12
    x = lambda v: pad + (v + span) / (2 * span) * (w - 2 * pad)
    ticks = "".join(
        f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="34" y2="38" stroke="{INK3}"/>'
        f'<text x="{x(t):.1f}" y="53" font-size="12" text-anchor="middle" fill="{INK3}">{plain(t, 0)}</text>'
        for t in range(-int(span // 10) * 10, int(span // 10) * 10 + 1, 10))
    return (f'<svg class="range-svg" viewBox="0 0 {w} {h}" role="img" aria-label="80% range {plain(r["low_80_bp"])} to '
            f'{plain(r["high_80_bp"])} bp, 90% range {plain(r["low_90_bp"])} to {plain(r["high_90_bp"])} bp">'
            f'<rect x="{x(r["low_90_bp"]):.1f}" y="10" width="{x(r["high_90_bp"]) - x(r["low_90_bp"]):.1f}" height="20" rx="4" fill="{ZONE_LIGHT[zone]}"/>'
            f'<rect x="{x(r["low_80_bp"]):.1f}" y="10" width="{x(r["high_80_bp"]) - x(r["low_80_bp"]):.1f}" height="20" rx="4" fill="{ZONE[zone]}"/>'
            f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="4" y2="36" stroke="{INK}" stroke-width="1"/>'
            f'<line x1="{x(r["centre_bp"]):.1f}" x2="{x(r["centre_bp"]):.1f}" y1="6" y2="34" stroke="#ffffff" stroke-width="2.5"/>'
            f'<line x1="{pad}" x2="{w - pad}" y1="36" y2="36" stroke="{RULE}"/>{ticks}</svg>')


def drivers_svg(lw: dict) -> str:
    """Diverging bars: contribution of each family and the unexplained part, in bp."""
    items = [(FAMILY_LABEL[f], lw[f], FAMILY[f]) for f in FAMILY] + [("Unexplained", lw["unexplained_bp"], UNEXPLAINED)]
    span = max(3.0, max(abs(v) for _, v, _ in items) * 1.15)
    w, row, label_w = 340, 23, 128
    mid = label_w + (w - label_w - 50) / 2
    scale = (w - label_w - 50) / 2 / span
    parts = []
    for i, (name, v, col) in enumerate(items):
        y = 4 + i * row
        x0, x1 = sorted((mid, mid + v * scale))
        parts.append(f'<text x="0" y="{y + 14}" font-size="13" fill="{INK2}">{html.escape(name)}</text>'
                     f'<rect x="{x0:.1f}" y="{y + 4}" width="{max(x1 - x0, 1):.1f}" height="13" rx="3" fill="{col}"/>'
                     f'<text x="{(x1 + 5) if v >= 0 else (x0 - 5):.1f}" y="{y + 14}" font-size="13" fill="{INK}" '
                     f'text-anchor="{"start" if v >= 0 else "end"}">{signed(v, "")}</text>')
    hgt = 8 + row * len(items)
    return (f'<svg class="drivers-svg" viewBox="0 0 {w} {hgt}" role="img" aria-label="Contributions to last week\'s move">'
            f'<line x1="{mid:.1f}" x2="{mid:.1f}" y1="2" y2="{hgt - 2}" stroke="{INK3}"/>' + "".join(parts) + "</svg>")


def hist_svg(series: pd.Series, now: float, zone: str) -> str:
    """Histogram of the weekly 2s10s since 2004 (20 bp bins) with today's level marked."""
    vals = series.dropna().values
    lo, hi = min(-100.0, np.floor(vals.min() / 20) * 20), max(300.0, np.ceil(vals.max() / 20) * 20)
    nb = int((hi - lo) / 20)
    counts = np.histogram(vals, bins=nb, range=(lo, hi))[0]
    w, pad = 380, 18
    X = lambda v: pad + (v - lo) / (hi - lo) * (w - 2 * pad)
    bw = X(lo + 20) - X(lo)
    bars = "".join(f'<rect x="{X(lo + 20 * k) + 1:.1f}" y="{40 - 30 * c / counts.max():.1f}" width="{bw - 2:.1f}" '
                   f'height="{30 * c / counts.max():.1f}" rx="2" fill="#c5ccd6"/>' for k, c in enumerate(counts))
    ticks = "".join(f'<text x="{X(v):.1f}" y="58" font-size="11" fill="{INK3}" text-anchor="middle">{plain(v, 0)}</text>'
                    for v in range(int(lo), int(hi) + 1, 100))
    xn = X(min(max(now, lo), hi))
    return (f'<svg class="hist-svg" viewBox="0 0 {w} 62" role="img" aria-label="Distribution of the 2s10s since 2004; '
            f'today {plain(now, 0)} bp">{bars}<line x1="{pad}" x2="{w - pad}" y1="40.5" y2="40.5" stroke="{RULE}"/>'
            f'<line x1="{xn:.1f}" x2="{xn:.1f}" y1="4" y2="44" stroke="{ZONE[zone]}" stroke-width="4" stroke-linecap="round"/>'
            f'<text x="{xn + (7 if xn < w - 60 else -7):.1f}" y="12" font-size="12" font-weight="700" fill="{ZONE[zone]}" '
            f'text-anchor="{"start" if xn < w - 60 else "end"}">today</text>{ticks}</svg>')


def gauge_svg(pct: int, zone: str) -> str:
    """Semicircle: share of past months with lower expected volatility."""
    r, cx, cy = 70, 90, 86
    a = np.pi * (1 - pct / 100)
    x, y = cx + r * np.cos(a), cy - r * np.sin(a)
    return (f'<svg class="gauge-svg" viewBox="0 0 180 104" role="img" aria-label="Expected volatility above {pct}% of past months">'
            f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="{GRID}" stroke-width="14" stroke-linecap="round"/>'
            f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {x:.1f} {y:.1f}" fill="none" stroke="{ZONE[zone]}" stroke-width="14" stroke-linecap="round"/>'
            f'<text x="{cx}" y="{cy - 10}" font-size="30" font-weight="700" fill="{INK}" text-anchor="middle">{pct}%</text>'
            f'<text x="{cx - r}" y="{cy + 16}" font-size="11" fill="{INK3}" text-anchor="middle">calm</text>'
            f'<text x="{cx + r}" y="{cy + 16}" font-size="11" fill="{INK3}" text-anchor="middle">stormy</text></svg>')


ICONS = {"policy": '<path d="M4 13 L9 8 L12 11 L16 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><path d="M12 6 H16 V10" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
         "policy_down": '<path d="M4 7 L9 12 L12 9 L16 14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><path d="M12 14 H16 V10" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
         "flat": '<path d="M4 10 H16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
         "calm": '<path d="M3 11 C6 8 9 14 12 11 S16 8 17 10" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
         "stress": '<path d="M3 12 L6 7 L9 14 L12 5 L15 12 L17 9" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
         "inverted": '<path d="M3 7 C8 7 12 14 17 14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
         "positive": '<path d="M3 14 C8 14 12 7 17 7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>'}


def chips_html(g: dict) -> str:
    chip = lambda cls, icon, text: (f'<span class="chip {cls}"><svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">'
                                    f'{ICONS[icon]}</svg>{html.escape(text)}</span>')
    cyc = g["monetary_cycle"]
    return ('<div class="chips">'
            + chip("policy", {"hiking": "policy", "cutting": "policy_down"}.get(cyc, "flat"),
                   f"{cyc.capitalize()}, {signed(g['policy_change_6m_bp'], ' bp', 0)} in 6 months")
            + (chip("stress", "stress", f"Market stress, VIX {g['vix']}") if g["stress"] else chip("calm", "calm", f"No stress, VIX {g['vix']}"))
            + chip("shape", g["curve"], f"Curve {g['curve']}") + "</div>")


def priced_svg(m: dict) -> str:
    """Diverging bars: 2s10s change priced by the forwards, 1 and 3 months, both zones."""
    rows = [(z, h, m["zones"][z]["forwards"][f"implied_change_{h}_bp"]) for z in ("EUR", "US") for h in ("1m", "3m")]
    span = max(5.0, max(abs(v) for *_, v in rows) * 1.25)
    w, lw_, row = 520, 150, 32
    mid = lw_ + (w - lw_ - 40) / 2
    sc = (w - lw_ - 40) / 2 / span
    parts = [f'<text x="{mid - 8}" y="12" font-size="11" fill="{INK3}" text-anchor="end">flattening</text>'
             f'<text x="{mid + 8}" y="12" font-size="11" fill="{INK3}">steepening</text>'
             f'<line x1="{mid}" x2="{mid}" y1="18" y2="{row * 4 + 22}" stroke="{INK}"/>']
    for i, (z, h, v) in enumerate(rows):
        y = 22 + i * row
        x0, x1 = sorted((mid, mid + v * sc))
        parts.append(f'<text x="0" y="{y + 17}" font-size="13" fill="{INK2}">{ZONE_NAME[z]}, {"1 month" if h == "1m" else "3 months"}</text>'
                     f'<rect x="{x0:.1f}" y="{y + 5}" width="{max(x1 - x0, 2):.1f}" height="17" rx="5" fill="{ZONE[z] if h == "3m" else ZONE_LIGHT[z]}"/>'
                     f'<text x="{(x1 + 6) if v >= 0 else (x0 - 6):.1f}" y="{y + 17}" font-size="13" font-weight="700" fill="{INK}" '
                     f'text-anchor="{"start" if v >= 0 else "end"}">{signed(v)}</text>')
    return (f'<svg viewBox="0 0 {w} {row * 4 + 26}" style="width:100%;height:auto;display:block" role="img" '
            f'aria-label="2s10s change priced by the forwards">' + "".join(parts) + "</svg>")


# --- page contexts -----------------------------------------------------------------------
def headline(m: dict) -> str:
    z = m["zones"]
    shape = lambda s: "inverted" if s < -5 else "flat" if s < 15 else "positively sloped"
    move = lambda f: (f"{abs(f):.1f} bp flatter" if f < 0 else f"{abs(f):.1f} bp steeper") if abs(f) >= 1 else "roughly unchanged"
    se, su = z["EUR"]["slope_bp"], z["US"]["slope_bp"]
    if shape(se) == shape(su):
        first = f"Both 2s10s curves are {shape(se)}."
    else:
        first = f"The euro curve is {shape(se)}, the U.S. curve {shape(su)}."
    fe, fu = z["EUR"]["forwards"]["implied_change_3m_bp"], z["US"]["forwards"]["implied_change_3m_bp"]
    return (f"{first} Over three months, the forwards price the euro 2s10s {move(fe)} "
            f"and the U.S. 2s10s {move(fu)}.")


def zone_context(code: str, z: dict) -> dict:
    g, r, f, rg, lw = z["regime"], z["risk"], z["forwards"], z["ranges_1m"], z["last_week"]
    pct = z["slope_percentile_since_2004"]
    ctx = {
        "code": code, "name": ZONE_NAME[code],
        "source": "ECB AAA curve, par yields" if code == "EUR" else "Treasury constant-maturity yields",
        "slope": plain(z["slope_bp"], 0), "change_1w": signed(z["change_1w_bp"]), "change_1m": signed(z["change_1m_bp"]),
        "percentile_text": ("Lowest level since 2004." if pct == 0 else "Highest level since 2004." if pct >= 100
                            else f"Higher than on {pct}% of days since 2004."),
        "f1": signed(f["implied_change_1m_bp"]), "f3": signed(f["implied_change_3m_bp"]),
        "carry3": signed(f["steepener_carry_roll_3m_bp"]),
        "range_svg": range_svg(rg, code),
        "r80": f"{plain(rg['low_80_bp'])} to {signed(rg['high_80_bp'])}",
        "r90": f"{plain(rg['low_90_bp'])} to {signed(rg['high_90_bp'])}",
        "sd": f"{r['one_month_sd_bp']:.0f}", "vol_pct": r["vol_percentile"], "p_big": r["prob_move_over_15bp"],
        "p_big_base": r["base_rate_over_15bp"],
        "regime_title": {"hiking": "Central bank hiking", "cutting": "Central bank cutting",
                         "on hold": "Central bank on hold"}[g["monetary_cycle"]] + f", curve {g['curve']}",
        "regime_note": (f"Policy rate {signed(g['policy_change_6m_bp'], ' bp', 0)} over six months. "
                        + (f"Market stress: VIX at {g['vix']}, above the 80th percentile of its history."
                           if g["stress"] else f"No market stress: VIX at {g['vix']}.")),
        "lw_actual": signed(lw["actual_bp"]), "lw_week": pd.Timestamp(lw["week"]).strftime("%-d %b %Y"), "drivers_svg": drivers_svg(lw),
        "model": signed(z["direction"]["model_forecast_1m_bp"]),
        "overnight": None,
        "color": ZONE[code], "light": ZONE_LIGHT[code], "tint": ZONE_TINT[code],
        "chips": chips_html(g), "gauge": gauge_svg(r["vol_percentile"], code),
    }
    if "overnight" in z:
        o = z["overnight"]
        ctx["overnight"] = {"implied": signed(o["implied_eur_next_session_bp"]), "us_move": signed(o["us_slope_chg_bp"]),
                            "session": long_date(o["us_session"]), "beta": f"{o['beta_us_slope']:.2f}"}
    return ctx


def holdout_finding(charts: dict) -> dict | None:
    """The single out-of-sample test on 2023-2026 (src/holdout.py): development vs hold-out scores."""
    if not (HOLDOUT / "4_risk.csv").exists():
        return None
    rk_h = pd.read_csv(HOLDOUT / "4_risk.csv").set_index("zone")
    fw_h = pd.read_csv(HOLDOUT / "2_forwards.csv")
    mm_h = pd.read_csv(HOLDOUT / "1_9_ridge_mlp.csv")
    rg_h = pd.read_csv(HOLDOUT / "11_ranges.csv")
    rk = pd.read_csv(TABLES / "risk_comparison.csv")
    va = pd.read_csv(TABLES / "variants_comparison.csv")
    mc = pd.read_csv(TABLES / "model_comparison.csv")
    dev_har = lambda z: float(rk[(rk.zone == z) & (rk.model == "har") & rk.target.str.startswith("R-vol")]["score vs random walk (%)"].iloc[0])
    dev_fwd = lambda z: float(va[(va.zone == z) & (va.horizon == "1 month") & (va.model == "forward_implied")]["R2_oos vs naive (%)"].iloc[0])
    dev_ridge = lambda z: float(mc[(mc.zone == z) & (mc.model == "ridge")]["R2_oos vs naive (%)"].iloc[0])
    h_fwd = lambda z, h="1 month", col="R2_oos vs naive (%)": float(fw_h[(fw_h.zone == z) & (fw_h.horizon == h)][col].iloc[0])
    h_ridge = lambda z, col="R2_oos vs naive (%)": float(mm_h[(mm_h.zone == z) & (mm_h.model == "ridge")][col].iloc[0])
    cov = lambda z, regime, col="coverage adaptive (%)": float(
        rg_h[(rg_h.zone == z) & (rg_h["level (%)"] == 80) & (rg_h.weeks == regime)][col].iloc[0])

    labels = {"EUR": "Euro", "US": "U.S."}
    cats = [f"{labels[z]}: {n}" for z in ("EUR", "US") for n in ("volatility (HAR)", "forwards, 1 month", "ridge, 1 month")]
    dev = [v for z in ("EUR", "US") for v in (dev_har(z), dev_fwd(z), dev_ridge(z))]
    held = [v for z in ("EUR", "US") for v in (float(rk_h.loc[z, "HAR vs random walk (%)"]), h_fwd(z), h_ridge(z))]
    charts["holdout"] = grouped_bars(cats, {"Development 2010–2022": (dev, "#9aa4b2"),
                                            "Hold-out 2023–2026": (held, "#00a383")}, "reduction in squared error, %")
    tbl = pd.DataFrame([
        {"Test": "Volatility: HAR vs last month", **{f"{ZONE_NAME[z]}": f"{signed(float(rk_h.loc[z, 'HAR vs random walk (%)']), '%')} (t {plain(float(rk_h.loc[z, 'DM t (HAR vs RW)']))})" for z in ("EUR", "US")}},
        {"Test": "Forwards, 1 month", **{ZONE_NAME[z]: f"{signed(h_fwd(z), '%')} (t {plain(h_fwd(z, col='DM t-stat'))})" for z in ("EUR", "US")}},
        {"Test": "Forwards, 3 months", **{ZONE_NAME[z]: f"{signed(h_fwd(z, '3 months'), '%')} (t {plain(h_fwd(z, '3 months', 'DM t-stat'))})" for z in ("EUR", "US")}},
        {"Test": "Ridge, 1 month", **{ZONE_NAME[z]: f"{signed(h_ridge(z), '%')} (t {plain(h_ridge(z, 'DM t-stat'))})" for z in ("EUR", "US")}},
        {"Test": "80% range, coverage in volatile weeks", **{ZONE_NAME[z]: f"{plain(cov(z, 'volatile weeks'), 0)}% (fixed width: {plain(cov(z, 'volatile weeks', 'coverage constant (%)'), 0)}%)" for z in ("EUR", "US")}},
    ])
    return {
        "id": "holdout", "size": "", "two": True,
        "claim": "The single test on 2023–2026 confirms it: risk is predictable, direction is not.",
        "text": (f"<p>Four years kept aside since the start, opened once on 12 December 2026, on models and criteria fixed "
                 f"beforehand. Next month's slope volatility is again forecast far better than by last month's: "
                 f"{signed(float(rk_h.loc['EUR', 'HAR vs random walk (%)']), '%', 0)} in the euro area (t = "
                 f"{plain(float(rk_h.loc['EUR', 'DM t (HAR vs RW)']))}) and {signed(float(rk_h.loc['US', 'HAR vs random walk (%)']), '%', 0)} "
                 f"in the United States (t = {plain(float(rk_h.loc['US', 'DM t (HAR vs RW)']))}). Ranges scaled by it still held their "
                 f"coverage in turbulent weeks ({plain(cov('EUR', 'volatile weeks'), 0)}% and {plain(cov('US', 'volatile weeks'), 0)}% for an 80% "
                 "target), where fixed-width ranges broke.</p>"
                 f"<p>The 26-factor ridge model again does worse than no change ({signed(h_ridge('EUR'), '%')} and {signed(h_ridge('US'), '%')}). "
                 f"The forwards point the right way ({signed(h_fwd('EUR'), '%')} and {signed(h_fwd('US'), '%')} at one month, "
                 f"{signed(h_fwd('EUR', '3 months'), '%', 0)} and {signed(h_fwd('US', '3 months'), '%', 0)} at three), but about fifty "
                 "independent months are too few for these gains to be statistically significant.</p>"),
        "alt": "Development and hold-out scores of the volatility forecast, the forwards and the ridge model.",
        "caption": "Reduction in squared error against the benchmark (volatility: last month's; slope change: no change). "
                   "Grey: out of sample 2010–2022; colour: hold-out 2023–2026.",
        "table": html_table(tbl)}


def hold_strategy_text() -> str:
    path = HOLDOUT / "6_strategies.csv"
    if not path.exists():
        return ""
    st = pd.read_csv(path)
    sh = lambda z, s: float(st[(st.zone == z) & (st["P&L"] == "slope change") & (st.strategy == s)]["Sharpe"].iloc[0])
    return (f"<p>The hold-out settles it: from 2023 to 2026 the curves re-steepened, and \"always flatten\" lost money "
            f"(Sharpe {plain(sh('EUR', 'always flatten'), 2)} euro area, {plain(sh('US', 'always flatten'), 2)} United States).</p>")


def research(charts: dict) -> tuple[list, list]:
    mc = pd.read_csv(TABLES / "model_comparison.csv")
    tr = pd.read_csv(TABLES / "trees_comparison.csv")
    va = pd.read_csv(TABLES / "variants_comparison.csv")
    nn = pd.read_csv(TABLES / "neural.csv")
    r2 = lambda df, zone, model, col="R2_oos vs naive (%)": float(df[(df.zone == zone) & (df.model == model)][col].iloc[0])
    va1 = va[va.horizon == "1 month"]
    models = [("Forward-implied change", lambda z: r2(va1, z, "forward_implied")),
              ("Ridge, 26 factors", lambda z: r2(mc, z, "ridge")),
              ("LASSO, 26 factors", lambda z: r2(mc, z, "lasso")),
              ("Ridge, 8 factors", lambda z: r2(va1, z, "reduced_ridge")),
              ("Sign-restricted ridge", lambda z: r2(va1, z, "sign_restricted")),
              ("Momentum", lambda z: r2(mc, z, "momentum")),
              ("Random forest", lambda z: r2(tr, z, "random_forest")),
              ("XGBoost", lambda z: r2(tr, z, "xgboost")),
              ("Neural network", lambda z: r2(nn, z, "mlp")),
              ("OLS, 26 factors", lambda z: r2(mc, z, "ols"))]
    findings = []

    # 1. horse race
    tbl = pd.DataFrame([{"Forecast": n, "Euro area R² (%)": f("EUR"), "United States R² (%)": f("US")} for n, f in models])
    for zone in ("EUR", "US"):
        rows = [(n, f(zone), INK if n.startswith("Forward") else "#9aa4b2") for n, f in models]
        charts[f"race_{zone}"] = hbar(rows, "R² against no change, %", clip=(-30, 20))
    us_f, eur_f = r2(va1, "US", "forward_implied"), r2(va1, "EUR", "forward_implied")
    findings.append({
        "id": "race", "two": True, "size": "",
        "claim": "No model beats the forward curve. The more flexible the model, the worse it does.",
        "text": (f"<p>Out of sample, 2010 to 2022, one-month horizon. The forward-implied change, which needs no estimation, "
                 f"reduces the squared error of \"no change\" by {plain(us_f)}% in the United States (Diebold-Mariano t = "
                 f"{plain(r2(va1, 'US', 'forward_implied', 'DM t-stat'))}) and by {plain(eur_f)}% in the euro area (not significant).</p>"
                 f"<p>Of the models fed with the 26 macro-financial factors, the best in the United States (random forest, "
                 f"{signed(r2(tr, 'US', 'random_forest'), '%')}) is not significantly better than no change, and none comes "
                 "close to the forwards. Penalised regressions shrink towards the average and lose little; boosting and the "
                 "neural network fit noise and lose a lot. Bars are cut at −30% and labelled with their true value.</p>"),
        "alt": "Out-of-sample R² of each forecast against no change, by zone.",
        "caption": "R² against \"no change\", out of sample 2010–2022, weekly forecasts of the one-month change.",
        "table": html_table(tbl)})

    # 2. expectations hypothesis
    ex = pd.read_csv(TABLES / "expectations_insample.csv")
    hz = ["1 week", "1 month", "3 months", "6 months"]
    data = []
    offsets = iter((-0.12, -0.04, 0.04, 0.12))
    for zone in ("EUR", "US"):
        for series, dash in (("2s10s (target)", "solid"), ("10-year leg", "dot")):
            d = ex[(ex.zone == zone) & (ex.series == series)].set_index("horizon").loc[hz]
            off = next(offsets)
            data.append({"x": [i + off for i in range(len(hz))], "y": d["beta"].round(2).tolist(), "name": f"{ZONE_NAME[zone]}, {series.replace(' (target)', '')}",
                         "mode": "lines+markers", "line": {"color": ZONE[zone], "width": 2, "dash": dash},
                         "marker": {"size": 8}, "error_y": {"type": "data", "array": (1.96 * d["se_beta"]).round(2).tolist(),
                                                            "color": ZONE_LIGHT[zone], "thickness": 1.5, "width": 4},
                         "hovertemplate": "β %{y:.2f}"})
    charts["expectations"] = {"data": data, "layout": layout(
        hovermode="closest", xaxis={"tickvals": list(range(len(hz))), "ticktext": hz, "showgrid": False},
        yaxis={"title": {"text": "β, realised on priced", "font": {"size": 12}}},
        shapes=[{"type": "line", "xref": "paper", "x0": 0, "x1": 1, "y0": 1, "y1": 1, "line": {"color": INK3, "dash": "dash", "width": 1}}],
        legend={"y": 1.16})}
    g = lambda zone, s, h, c="beta": float(ex[(ex.zone == zone) & (ex.series == s) & (ex.horizon == h)][c].iloc[0])
    findings.append({
        "id": "expectations", "size": "tall",
        "claim": "U.S. forwards point the right way. The long end carries a term premium.",
        "text": (f"<p>Regressing the realised change on the change the forwards priced gives β = 1 if forwards are unbiased "
                 f"forecasts (the expectations hypothesis). For the U.S. 2s10s, β is about {plain(g('US', '2s10s (target)', '1 month'))} "
                 f"at one month (t = {plain(g('US', '2s10s (target)', '1 month', 't(beta=0)'))}): the slope moves in the direction "
                 "priced, if anything by more.</p>"
                 f"<p>For the 10-year leg, β is negative in both zones (euro area {plain(g('EUR', '10-year leg', '1 month'))} at one month): "
                 "when the long forward rises, the long yield tends to fall afterwards. This is the classic Campbell-Shiller result, "
                 "the footprint of a term premium that varies over time. In the euro area the 2s10s β is positive but not significant.</p>"
                 "<p>Estimating β to correct the forwards does not help out of sample: the raw forwards forecast better.</p>"),
        "alt": "Expectations-hypothesis betas by horizon for the 2s10s and the 10-year leg, both zones, with 95% bands.",
        "caption": "β of the realised change on the forward-implied change, Fridays 2004–2022, 95% Newey-West bands. Dashed line: β = 1."})

    # 3. segments
    eo = pd.read_csv(TABLES / "expectations_oos.csv")
    segs = {"EUR": ["2s5s (spot)", "5s10s (spot)", "10s30s (spot)", "2s10s (target)"], "US": ["2s5s", "5s10s", "10s30s", "2s10s (target)"]}
    cats = ["2s5s", "5s10s", "10s30s", "2s10s"]
    series = {}
    for zone in ("EUR", "US"):
        for hzn, light in (("1 month", True), ("3 months", False)):
            d = eo[(eo.zone == zone) & (eo.horizon == hzn)].set_index("series")
            series[f"{ZONE_NAME[zone]}, {hzn}"] = ([float(d.loc[s, "raw forwards R2oos (%)"]) for s in segs[zone]],
                                                    ZONE_LIGHT[zone] if light else ZONE[zone])
    charts["segments"] = grouped_bars(cats, series, "R² against no change, %")
    us25 = eo[(eo.zone == "US") & (eo.series == "2s5s")].set_index("horizon")
    findings.append({
        "id": "segments", "size": "tall",
        "claim": "What the forwards anticipate sits at the front end: policy expectations.",
        "text": (f"<p>Applied to other segments of the curve, the forwards' skill concentrates in the U.S. 2s5s "
                 f"({plain(us25.loc['1 month', 'raw forwards R2oos (%)'])}% at one month, {plain(us25.loc['3 months', 'raw forwards R2oos (%)'])}% at three, "
                 f"Diebold-Mariano t = {plain(us25.loc['3 months', 'raw DM t'])}), fades on the 5s10s and disappears beyond ten years.</p>"
                 "<p>The front end moves with the expected path of the policy rate, which the market prices with some accuracy. "
                 "The long end moves with the term premium, which nobody prices in advance.</p>"),
        "alt": "Out-of-sample R² of the forwards by curve segment, one and three months, both zones.",
        "caption": "Raw forward-implied change against no change, out of sample 2010–2022. Light bars: one month; dark bars: three months."})

    # 4. risk
    rk = pd.read_csv(TABLES / "risk_comparison.csv")
    vol = rk[rk.target.str.startswith("R-vol")]
    names = {"har": "HAR (past volatility)", "ridge": "Ridge, + 26 factors", "random_forest": "Random forest, + 26 factors",
             "xgboost": "XGBoost, + 26 factors"}
    series = {ZONE_NAME[z]: ([float(vol[(vol.zone == z) & (vol.model == m)]["score vs random walk (%)"].iloc[0]) for m in names],
                             ZONE[z]) for z in ("EUR", "US")}
    charts["risk"] = grouped_bars(list(names.values()), series, "Gain against last month's volatility, %")
    har = lambda z: float(vol[(vol.zone == z) & (vol.model == "har")]["score vs random walk (%)"].iloc[0])
    findings.append({
        "id": "risk", "size": "",
        "claim": "How much the slope will move is predictable. Which way, much less.",
        "text": (f"<p>Next month's volatility of the 2s10s is well forecast by its own past at one week, one month and three "
                 f"months (the HAR model): {plain(har('EUR'), 0)}% better than last month's volatility in the euro area, "
                 f"{plain(har('US'), 0)}% in the United States, with Diebold-Mariano t-statistics of 3 to 4.</p>"
                 "<p>Adding the 26 macro-financial factors to past volatility makes forecasts worse, whatever the model. "
                 "The monitor's risk figures therefore use HAR, and its ranges are scaled by it.</p>"),
        "alt": "Gain in forecasting next month's slope volatility against last month's volatility, by model and zone.",
        "caption": "Out of sample 2010–2022. Score: reduction in squared error of log volatility against the random walk (last month's volatility)."})

    # 5. ranges
    rg = pd.read_csv(TABLES / "ranges.csv")
    r80 = rg[rg["level (%)"] == 80]
    cats = [f"{ZONE_NAME[z]}, {w}" for z in ("EUR", "US") for w in ("calm weeks", "volatile weeks")]
    look = lambda z, w, c: float(r80[(r80.zone == z) & (r80.weeks == w)][c].iloc[0])
    charts["ranges"] = grouped_bars(cats, {
        "Scaled by expected volatility": ([look(z, w, "coverage adaptive (%)") for z in ("EUR", "US") for w in ("calm weeks", "volatile weeks")], INK),
        "Constant width": ([look(z, w, "coverage constant (%)") for z in ("EUR", "US") for w in ("calm weeks", "volatile weeks")], "#9aa4b2")},
        "Share of outcomes inside the 80% range, %")
    charts["ranges"]["layout"]["xaxis"]["range"] = [50, 100]
    charts["ranges"]["layout"]["shapes"] = [{"type": "line", "yref": "paper", "y0": 0, "y1": 1, "x0": 80, "x1": 80,
                                             "line": {"color": INK3, "dash": "dash", "width": 1}}]
    findings.append({
        "id": "ranges", "size": "",
        "claim": "A range that widens with volatility keeps its promise when it matters.",
        "text": (f"<p>The monitor's one-month ranges are centred on the forwards and scaled by the HAR volatility forecast; "
                 "their width comes from past forecast errors only (split conformal prediction).</p>"
                 f"<p>The 80% range contained the outcome in {plain(look('EUR', 'volatile weeks', 'coverage adaptive (%)'), 0)}% of volatile "
                 f"weeks in the euro area and {plain(look('US', 'volatile weeks', 'coverage adaptive (%)'), 0)}% in the United States. "
                 f"A constant-width range of similar average size falls to {plain(look('EUR', 'volatile weeks', 'coverage constant (%)'), 0)}% "
                 f"and {plain(look('US', 'volatile weeks', 'coverage constant (%)'), 0)}%: too wide in calm weeks, too narrow in turbulent ones.</p>"),
        "alt": "Coverage of 80% ranges in calm and volatile weeks, volatility-scaled versus constant width.",
        "caption": "Out of sample 2011–2022. Dashed line: the 80% target. Volatile weeks: top third of expected volatility, threshold from past data only."})

    # 6. attribution
    at = pd.read_csv(TABLES / "attribution_summary.csv")
    at_all = at[at.period == "all"].set_index("zone")
    data = []
    for f in FAMILY:
        data.append({"type": "bar", "orientation": "h", "y": [ZONE_NAME[z] for z in ("EUR", "US")],
                     "x": [float(at_all.loc[z, f"{f} (% of contributions)"]) for z in ("EUR", "US")],
                     "name": FAMILY_LABEL[f], "marker": {"color": FAMILY[f], "line": {"color": "#ffffff", "width": 2}},
                     "hovertemplate": "%{x:.0f}%"})
    charts["attribution"] = {"data": data, "layout": layout(barmode="stack", hovermode="closest", bargap=0.45,
                                                            margin={"l": 110, "r": 16, "t": 12, "b": 44},
                                                            xaxis={"ticksuffix": "%", "range": [0, 100]},
                                                            yaxis={"gridcolor": "rgba(0,0,0,0)", "autorange": "reversed"},
                                                            legend={"y": 1.22, "traceorder": "normal"})}
    findings.append({
        "id": "attribution", "size": "short",
        "claim": "Week to week, the other side of the Atlantic moves the curve most.",
        "text": (f"<p>Explaining each week's move after the fact with same-week drivers, estimated on the previous three years only, "
                 f"accounts for about a fifth of weekly moves ({plain(at_all.loc['EUR', 'explained share (%)'], 0)}% in the euro area, "
                 f"{plain(at_all.loc['US', 'explained share (%)'], 0)}% in the United States).</p>"
                 f"<p>Of what is explained, the other zone's curve and the euro-dollar rate carry the largest share in both zones; "
                 f"inflation compensation matters more for the U.S. curve, the policy front end more for the euro curve.</p>"),
        "alt": "Average share of explained weekly moves by family of drivers, both zones.",
        "caption": "Average share of the absolute contributions, weekly, 2008–2022, out of sample."})

    # 7. strategy
    st = pd.read_csv(TABLES / "strategy.csv")
    names = ["always flatten", "always steepen", "ridge sign", "direction logistic", "always flatten, vol-managed"]
    pretty = {"always flatten": "Always flatten", "always steepen": "Always steepen", "ridge sign": "Sign of the ridge forecast",
              "direction logistic": "Direction model", "always flatten, vol-managed": "Always flatten, volatility-managed"}
    sh = lambda z, pnl, s: float(st[(st.zone == z) & (st["P&L"] == pnl) & (st.strategy == s)]["Sharpe"].iloc[0])
    series = {ZONE_NAME[z]: ([sh(z, "slope change", s) for s in names], ZONE[z]) for z in ("EUR", "US")}
    charts["strategy"] = grouped_bars([pretty[s] for s in names], series, "Sharpe ratio", ".2f")
    findings.append({
        "id": "strategy", "size": "tall",
        "claim": "Predictable is not profitable: what the forwards price is what a position pays in carry.",
        "text": (f"<p>A DV01-neutral steepener or flattener, held a week, 0.5 bp of cost per unit traded. The best result is "
                 f"\"always flatten\" (Sharpe {plain(sh('EUR', 'slope change', 'always flatten'), 2)} euro area, "
                 f"{plain(sh('US', 'slope change', 'always flatten'), 2)} United States): the 2010–2022 flattening, not skill. "
                 "The direction model mostly says \"flatten\" and earns the same; the ridge model earns nothing.</p>"
                 f"<p>Measured against what the forwards already priced (carry and roll-down), \"always flatten\" falls to "
                 f"{plain(sh('EUR', 'excess of forward', 'always flatten'), 2)} and {plain(sh('US', 'excess of forward', 'always flatten'), 2)}. "
                 "Sizing positions by expected volatility, which helps equity portfolios, does not help here.</p>"
                 + hold_strategy_text()),
        "alt": "Sharpe ratios of simple steepener and flattener strategies, both zones.",
        "caption": "Weekly rebalancing, out-of-sample signals 2010–2022, 0.5 bp cost per unit traded. P&L in bp of slope per unit of DV01."})

    sp = pd.read_csv(TABLES / "spillover.csv").iloc[0]
    desk = [
        f"<strong>Start from the forwards.</strong> In the U.S., the slope change they price is the best one-month forecast "
        f"tested here, and the edge sits in the 2s5s, where policy expectations live.",
        "<strong>Size with volatility, not with views.</strong> Next month's slope volatility is predictable from its own past; "
        "ranges scaled by it held up in turbulent weeks.",
        f"<strong>Watch the New York close.</strong> About {plain(sp['in-sample beta on U.S. slope change alone'], 2)} bp of the U.S. 2s10s move "
        f"shows up in the next euro session (out of sample: R² +{plain(sp['R2oos vs no change (%)'])}%, right direction "
        f"{plain(sp['hit ratio (%)'], 0)}% of days against {plain(sp['base rate (%)'], 0)}%).",
        "<strong>Distrust one-month macro stories.</strong> Inflation, activity and risk factors do not forecast the 2s10s "
        "beyond what the curve already prices, whatever the model.",
    ]
    return findings, desk


# --- build -------------------------------------------------------------------------------
def main() -> None:
    m = json.loads((SITE_DATA / "monitor.json").read_text())
    status = json.loads((SITE_DATA / "status.json").read_text())
    slopes = pd.read_csv(SITE_DATA / "slopes_weekly.csv", index_col=0, parse_dates=True)
    att = pd.read_csv(SITE_DATA / "attribution_recent.csv", parse_dates=["week"])
    track = pd.read_csv(SITE_DATA / "track_record.csv", parse_dates=["date"])
    summary = pd.read_csv(TABLES / "attribution_summary.csv")

    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(SOURCE / "static", OUT / "static")
    env = Environment(loader=FileSystemLoader(SOURCE / "templates"), autoescape=True)
    common = {"nav": NAV, "hold_out_mode": m["hold_out_mode"], "as_of_long": long_date(m["as_of"]),
              "built_at": datetime.now(timezone.utc).strftime("%-d %B %Y, %H:%M UTC"),
              "version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M"), "year": datetime.now(timezone.utc).year}

    def render(template: str, title: str, charts: dict, body_class: str = "", **ctx) -> None:
        page = env.get_template(template).render(page=template, title=title, charts_json=json.dumps(charts),
                                                 body_class=body_class, **common, **ctx)
        (OUT / template).write_text(page)

    # monitor (home page) and dashboard share the zone contexts
    zones = [zone_context(z, m["zones"][z]) for z in ("EUR", "US")]
    for zc in zones:
        zc["hist_svg"] = hist_svg(slopes[zc["code"]], m["zones"][zc["code"]]["slope_bp"], zc["code"])
    overnight = next((zc["overnight"] for zc in zones if zc["overnight"]), None)
    e = m["eur_minus_us"]
    spread = f"{abs(e['spread_bp']):.0f} bp {'steeper' if e['spread_bp'] > 0 else 'flatter'} than the U.S. one"
    z_eur, z_us = m["zones"]["EUR"], m["zones"]["US"]
    ticker = [
        {"label": "Euro 2s10s", "val": f"{plain(z_eur['slope_bp'], 0)} bp", "sub": f"{signed(z_eur['change_1w_bp'])} on the week", "color": "#ffffff"},
        {"label": "U.S. 2s10s", "val": f"{plain(z_us['slope_bp'], 0)} bp", "sub": f"{signed(z_us['change_1w_bp'])} on the week", "color": "#ffffff"},
        {"label": "Priced in 3 months, euro", "val": signed(z_eur["forwards"]["implied_change_3m_bp"]),
         "sub": "by the forward curve", "color": "#7fa6ff"},
        {"label": "Priced in 3 months, U.S.", "val": signed(z_us["forwards"]["implied_change_3m_bp"]),
         "sub": "by the forward curve", "color": "#ffa76b"}]
    va = pd.read_csv(TABLES / "variants_comparison.csv")
    rk = pd.read_csv(TABLES / "risk_comparison.csv")
    nn = pd.read_csv(TABLES / "neural.csv")
    fwd_us = float(va[(va.zone == "US") & (va.horizon == "1 month") & (va.model == "forward_implied")]["R2_oos vs naive (%)"].iloc[0])
    har_eur = float(rk[(rk.zone == "EUR") & (rk.model == "har") & rk.target.str.startswith("R-vol")]["score vs random walk (%)"].iloc[0])
    mlp_eur = float(nn[nn.zone == "EUR"]["R2_oos vs naive (%)"].iloc[0])
    hold_risk = HOLDOUT / "4_risk.csv"
    hold_har_eur = (float(pd.read_csv(hold_risk).set_index("zone").loc["EUR", "HAR vs random walk (%)"])
                    if hold_risk.exists() else None)
    teasers = [
        {"color": ZONE["EUR"], "title": "The forwards beat every model", "number": signed(fwd_us, "%"),
         "text": "U.S. one-month R² against no change. No machine-learning model on 26 macro factors comes close."},
        {"color": "#00a383", "title": "Risk is predictable", "number": signed(har_eur, "%", 0),
         "text": "Better forecast of next month's euro slope volatility than last month's, from its own past alone. "
                 + (f"Confirmed on the 2023–2026 hold-out: {signed(hold_har_eur, '%', 0)}." if hold_har_eur is not None else "")},
        {"color": ZONE["US"], "title": "Flexible models fail", "number": signed(mlp_eur, "%", 0),
         "text": "Neural network R² in the euro area: with little signal and lots of noise, it learns the noise."}]
    render("index.html", "Curve monitor", {"curves": curves_chart(m, dark=True)}, body_class="home",
           headline=headline(m), zones=zones, overnight=overnight, ticker=ticker, teasers=teasers)

    # dashboard
    labels = ["3M", "1Y", "2Y", "5Y", "10Y", "30Y"]
    bp = lambda a, b: (a - b) * 100
    rows = []
    for i, lab in enumerate(labels):
        r = {"Maturity": lab}
        for z in ("EUR", "US"):
            c = m["zones"][z]["curve"]
            r[f"{z} %"] = f"{c['today'][i]:.2f}"
            r[f"{z} 1w"] = signed(bp(c["today"][i], c["week_ago"][i]), "")
            r[f"{z} 1m"] = signed(bp(c["today"][i], c["month_ago"][i]), "")
        rows.append(r)
    head = ("<thead><tr><th></th>" + "".join(f'<th class="{z.lower()}">{"Euro" if z == "EUR" else "U.S."}</th>'
                                               f'<th class="{z.lower()}">1w</th><th class="{z.lower()}">1m</th>' for z in ("EUR", "US"))
            + "</tr></thead>")
    body = "".join("<tr>" + f"<td>{r['Maturity']}</td>" + "".join(
        f'<td class="{z.lower()}">{r[z + " %"]}</td><td>{r[z + " 1w"]}</td><td>{r[z + " 1m"]}</td>' for z in ("EUR", "US")) + "</tr>"
        for r in rows)
    yields_table = f"<table>{head}<tbody>{body}</tbody></table>"
    segs = [("2s5s", 2, 3), ("5s10s", 3, 4), ("10s30s", 4, 5), ("2s10s", 2, 4)]
    srows = []
    for name, a, b_ in segs:
        cells = f"<td>{name}</td>"
        for z in ("EUR", "US"):
            c = m["zones"][z]["curve"]
            today = bp(c["today"][b_], c["today"][a])
            fwd = bp(c["forward_3m"][b_], c["forward_3m"][a])
            cells += f'<td class="{z.lower()}">{plain(today, 0)}</td><td>{signed(fwd - today, "")}</td>'
        srows.append(f"<tr>{cells}</tr>")
    segments_table = ("<table><thead><tr><th>Segment</th><th class=\"eur\">Euro area</th><th>priced, 3m</th>"
                      "<th class=\"us\">U.S.</th><th>priced, 3m</th></tr></thead><tbody>" + "".join(srows) + "</tbody></table>")
    sp = pd.read_csv(TABLES / "spillover.csv").iloc[0]
    track_bars = {"data": [{"type": "bar", "x": [ZONE_NAME[z] for z in ("EUR", "US")],
                            "y": [round(100 * (1 - ((t["actual"] - t[k]) ** 2).sum() / (t["actual"] ** 2).sum()), 2)
                                  for z in ("EUR", "US") for t in [track[track.zone == z]]],
                            "name": n, "marker": {"color": col}, "hovertemplate": "%{y:.1f}%"}
                           for k, n, col in (("forward_implied", "Forward-implied change", INK), ("ridge", "26-factor ridge model", "#9aa4b2"))],
                  "layout": layout(barmode="group", bargap=0.4, hovermode="closest", yaxis={"ticksuffix": "%"},
                                   legend={"y": 1.16})}
    spread_s = (slopes["EUR"] - slopes["US"]).dropna()
    spread_chart = {"data": [{"x": spread_s.index.strftime("%Y-%m-%d").tolist(), "y": spread_s.round(1).tolist(),
                              "mode": "lines", "line": {"color": "#6a4ce2", "width": 1.8}, "hovertemplate": "%{y:.0f} bp",
                              "name": "Euro minus U.S."}],
                    "layout": layout(showlegend=False, yaxis={"ticksuffix": " bp"}, xaxis={"type": "date"})}
    charts = {"curves_light": curves_chart(m), "history": history_chart(slopes), "spread": spread_chart, "track_bars": track_bars}
    for z in ("EUR", "US"):
        charts[f"why_{z}"] = why_chart(att[att.zone == z].set_index("week"))
    render("dashboard.html", "Dashboard", charts, zones=zones, overnight=overnight, yields_table=yields_table,
           segments_table=segments_table, priced_svg=priced_svg(m), spread=spread,
           spread_3m=signed(e["implied_change_3m_bp"]), spill_r2=plain(sp["R2oos vs no change (%)"]),
           spill_hit=plain(sp["hit ratio (%)"], 0), spill_base=plain(sp["base rate (%)"], 0))

    # why
    charts, zones = {}, []
    for z in ("EUR", "US"):
        a = att[att.zone == z].set_index("week")
        charts[f"why_{z}"] = why_chart(a)
        last = a.iloc[-1]
        unexplained = last["actual"] - last["fitted"] + last["intercept"]
        table = a.assign(unexplained=a["actual"] - a["fitted"] + a["intercept"])
        table = table[["actual"] + [f"family_{f}" for f in FAMILY] + ["unexplained"]].reset_index()
        table["week"] = table["week"].dt.strftime("%d %b %Y")
        table.columns = ["Week", "Actual"] + [FAMILY_LABEL[f] for f in FAMILY] + ["Unexplained"]
        zones.append({"code": z, "name": ZONE_NAME[z], "table": html_table(table.iloc[::-1]),
                      "summary": f"Last 26 weeks, in bp. Week to {long_date(str(a.index[-1].date()))}: {signed(last['actual'])}, "
                                 f"of which unexplained {signed(unexplained)}."})
    share = lambda z: f"{float(summary[(summary.zone == z) & (summary.period == 'all')]['explained share (%)'].iloc[0]):.0f}"
    render("why.html", "Why it moved", charts, zones=zones, families=[(f, FAMILY_LABEL[f]) for f in FAMILY],
           share_eur=share("EUR"), share_us=share("US"))

    # track record
    charts, zones = {}, []
    for z in ("EUR", "US"):
        t = track[track.zone == z].set_index("date")
        charts[f"track_{z}"] = track_chart(t)
        r2 = lambda f, d=t: 100 * (1 - ((d["actual"] - d[f]) ** 2).sum() / (d["actual"] ** 2).sum())
        dev, hold = t[t["sample"] == "development"], t[t["sample"] == "hold-out"]
        zones.append({"code": z, "name": ZONE_NAME[z], "r2_fwd": signed(r2("forward_implied", dev), "%"),
                      "r2_ridge": signed(r2("ridge", dev), "%"),
                      "r2_fwd_hold": signed(r2("forward_implied", hold), "%") if len(hold) else None,
                      "r2_ridge_hold": signed(r2("ridge", hold), "%") if len(hold) else None})
    render("track.html", "Track record", charts, zones=zones)

    # research
    charts = {}
    findings, desk = research(charts)
    race = findings[0]
    findings = [{**race, "id": "race_US", "claim": race["claim"], "alt": race["alt"] + " United States.",
                 "caption": "United States. " + race["caption"], "size": "tall"},
                {"id": "race_EUR", "claim": "In the euro area, the same ranking, with even less to find.",
                 "text": "<p>In the euro area every estimated model does worse than no change. The forwards stay ahead of all of them, "
                         "but their own gain is small and not statistically significant: over a month, the euro 2s10s is close to a "
                         "random walk.</p>",
                 "alt": race["alt"] + " Euro area.", "caption": "Euro area. " + race["caption"], "size": "tall",
                 "table": race["table"]}] + findings[1:]
    findings[0]["table"] = None
    hold = holdout_finding(charts)
    if hold:
        findings.insert(0, hold)
    render("research.html", "Research", charts, findings=findings, desk_points=desk)

    # method, data
    render("method.html", "Method", {})
    last = pd.DataFrame(sorted(status.get("last_observation", {}).items()), columns=["Series", "Last observation"])
    render("data.html", "Data status", {}, status=status, status_ok=status.get("status") == "OK", last_table=html_table(last))
    (OUT / ".nojekyll").write_text("")
    print(f"Website built in _site/ ({len(list(OUT.glob('*.html')))} pages, data up to {m['as_of']})")


if __name__ == "__main__":
    main()
