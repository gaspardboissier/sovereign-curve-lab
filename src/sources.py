"""
Low-level download functions, one per data source.

Every function returns the same thing: a DataFrame with the columns
    date       the period the value refers to (e.g. 2026-09-01 for September CPI)
    value      the number
    available  the date from which the value was known (point-in-time)
    real_time  True if the value is the one actually published at that date,
               False if it is a later (revised) version (added in fetch.py when missing)
"""

import io
import time

import pandas as pd
import requests

from src.config import FRED_API_KEY, START_DATE

ECB_BASE_URL = "https://data-api.ecb.europa.eu/service/data"
FRED_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"
EUROSTAT_BASE_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
HEADERS = {"User-Agent": "sovereign-curve-lab (academic project)"}

# Monthly macro data must start one year before the sample, so that
# 12-month changes can be computed from the first month of the sample.
MACRO_START = str(pd.Timestamp(START_DATE).year - 2) + "-01-01"


def http_get(url: str, params: dict, retries: int = 5) -> requests.Response:
    """
    GET with retries. The ECB server sometimes answers "504 Gateway Timeout" or hangs:
    we wait a little longer after each failed attempt (3 s, 6 s, 9 s...).
    Error messages never show the URL (for FRED it would contain the API key).
    """
    for attempt in range(1, retries + 1):
        try:
            # (10 s to connect, 45 s max between two pieces of data)
            response = requests.get(url, params=params, headers=HEADERS, timeout=(10, 45))
        except requests.RequestException as exc:
            if attempt == retries:
                raise RuntimeError(f"network error ({type(exc).__name__})") from None
            time.sleep(3 * attempt)
            continue
        if response.status_code == 200:
            return response
        if response.status_code in (429, 500, 502, 503, 504) and attempt < retries:
            time.sleep(3 * attempt)
            continue
        raise RuntimeError(f"HTTP error {response.status_code}")
    raise RuntimeError("request failed")


# --- ECB Data Portal -----------------------------------------------------------
def fetch_ecb(series_key: str, start: str) -> pd.DataFrame:
    """Download one ECB series (CSV format). 'available' is set later from the catalogue rule."""
    response = http_get(f"{ECB_BASE_URL}/{series_key}", {"startPeriod": start, "format": "csvdata"})
    time.sleep(1)  # be polite with the ECB server between two requests
    if "TIME_PERIOD" not in response.text[:3000]:
        raise RuntimeError("unexpected response (not a data file)")
    table = pd.read_csv(io.StringIO(response.text), usecols=["TIME_PERIOD", "OBS_VALUE"])
    out = pd.DataFrame({
        "date": pd.to_datetime(table["TIME_PERIOD"]),        # "2026-09" -> 2026-09-01
        "value": pd.to_numeric(table["OBS_VALUE"], errors="coerce"),
    })
    return out.dropna().sort_values("date").reset_index(drop=True)


# --- Eurostat ---------------------------------------------------------------------
def fetch_eurostat(query: str, start: str) -> pd.DataFrame:
    """
    Download one Eurostat series. 'query' = dataset code + filters, e.g.
    "sts_inpr_m?geo=EA20&nace_r2=B-D&s_adj=SCA&unit=I21&indic_bt=PRD".
    The answer is in JSON-stat format: values are numbered, and the 'time'
    dimension tells which number corresponds to which month.
    """
    dataset, _, filters = query.partition("?")
    params = dict(p.split("=") for p in filters.split("&"))
    params["sinceTimePeriod"] = start[:7]
    data = http_get(f"{EUROSTAT_BASE_URL}/{dataset}", params).json()
    if not data.get("value"):
        raise RuntimeError("no observations")
    position_to_month = {pos: month for month, pos in data["dimension"]["time"]["category"]["index"].items()}
    out = pd.DataFrame({
        "date": pd.to_datetime([position_to_month[int(k)] for k in data["value"]]),
        "value": pd.to_numeric(list(data["value"].values()), errors="coerce"),
    })
    return out.dropna().sort_values("date").reset_index(drop=True)


# --- FRED ------------------------------------------------------------------------
def fetch_fred(series_id: str, start: str, units: str | None = None) -> pd.DataFrame:
    """
    Download the latest version of one FRED series.
    'units' lets FRED compute a transformation itself, e.g. "pc1" = % change from a year ago.
    """
    params = {"series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json",
              "observation_start": start}
    if units:
        params["units"] = units
    obs = pd.DataFrame(http_get(FRED_BASE_URL, params).json()["observations"])
    out = pd.DataFrame({
        "date": pd.to_datetime(obs["date"]),
        "value": pd.to_numeric(obs["value"], errors="coerce"),   # "." (missing) -> NaN
    })
    return out.dropna().sort_values("date").reset_index(drop=True)


def fetch_fred_vintages(series_id: str, start: str) -> pd.DataFrame:
    """
    Download EVERY published version (vintage) of a FRED series from the ALFRED archive.
    Each row: reference date, value, and the period [rs, re] during which that value was
    the published one. A value revised three times appears in three rows.
    """
    page = 100000                       # FRED's maximum rows per request
    params = {"series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json",
              "observation_start": start, "output_type": 1, "limit": page,
              "realtime_start": "1776-07-04", "realtime_end": "9999-12-31"}
    # Series revised in full every week (e.g. NFCI) exceed one page: read every page,
    # otherwise the archive would be silently cut.
    chunks, offset = [], 0
    while True:
        payload = http_get(FRED_BASE_URL, {**params, "offset": offset}).json()
        chunks.append(pd.DataFrame(payload["observations"]))
        offset += page
        if offset >= int(payload.get("count", 0)):
            break
    obs = pd.concat(chunks, ignore_index=True)
    if len(obs) != int(payload.get("count", len(obs))):
        raise RuntimeError(f"incomplete archive ({len(obs)} of {payload['count']} rows)")
    if "realtime_start" not in obs.columns:
        raise RuntimeError("no vintages returned")
    out = pd.DataFrame({
        "date": pd.to_datetime(obs["date"]),
        "value": pd.to_numeric(obs["value"], errors="coerce"),
        "rs": pd.to_datetime(obs["realtime_start"]),
        # "9999-12-31" = still valid today; pandas cannot store year 9999, so cap it
        "re": pd.to_datetime(obs["realtime_end"].replace("9999-12-31", "2262-04-11")),
    })
    return out.dropna(subset=["value"]).reset_index(drop=True)


ARCHIVE_GAP_DAYS = 120   # a "first publication" more than 4 months after the period = archive gap


def fetch_fred_first_release(series_id: str, start: str, transform: str | None = None) -> pd.DataFrame:
    """
    Each observation AS FIRST PUBLISHED, with its publication date (point-in-time).

    For every reference period d:
    1. find the date v when d was published for the first time;
    2. take the version of the series that was in force on day v;
    3. compute the value (and, if asked, its 12-month or 1-month change) INSIDE that version.

    Step 3 matters: comparing the first release of month d with the first release of
    month d-12 would mix two versions of the series, which is wrong when the series has
    been re-based in between (e.g. industrial production: index 2002=100, then 2007=100...).

    ALFRED archives sometimes start after our sample (e.g. NFCI: 2011). For periods
    published before the archive starts, the latest version is used and dated with the
    typical publication delay; those rows are flagged real_time=False.
    """
    vint = fetch_fred_vintages(series_id, start)
    months = {"yoy": 12, "diff": 1, None: 0}[transform]
    first_pub = vint.groupby("date")["rs"].min()
    lag_days = (first_pub - first_pub.index.to_series()).dt.days
    in_archive = lag_days <= ARCHIVE_GAP_DAYS
    if not in_archive.any():
        raise RuntimeError("no first releases inside the archive")
    typical_lag = int(-(-lag_days[in_archive].median() // 1))      # rounded up
    latest = vint[vint["re"] == vint["re"].max()].set_index("date")["value"]

    rows = []
    for d, v in first_pub.items():
        if in_archive[d]:
            version = vint[(vint["rs"] <= v) & (vint["re"] >= v)].set_index("date")["value"]
            available, real_time = v, True
        else:
            version = latest
            available, real_time = d + pd.Timedelta(days=typical_lag), False
        if d not in version.index:
            continue
        value = version[d]
        if months:
            base = d - pd.DateOffset(months=months)
            if base not in version.index:
                continue
            value = 100 * (value / version[base] - 1) if transform == "yoy" else value - version[base]
        rows.append({"date": d, "value": value, "available": available, "real_time": real_time})
    out = pd.DataFrame(rows)
    return out[out["date"] >= pd.Timestamp(start)].sort_values("date").reset_index(drop=True)


# --- Point-in-time rule ------------------------------------------------------------
def add_availability(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Add the 'available' column from the catalogue rule (unless the source provided it)."""
    df = df.copy()
    if rule == "first_release":
        return df                                   # already filled by ALFRED
    if rule == "same_day":
        df["available"] = df["date"]
    elif rule == "next_bday":
        # published the next business day (e.g. effective fed funds rate, NY Fed, 9am)
        df["available"] = df["date"] + pd.offsets.BDay(1)
    elif rule.startswith("month_end+"):
        k = int(rule.split("+")[1])
        # end of the reference month, then k more month-ends (e.g. Sept data -> 31 Oct for k=1)
        df["available"] = df["date"] + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(k)
    else:
        raise ValueError(f"unknown availability rule: {rule}")
    return df
