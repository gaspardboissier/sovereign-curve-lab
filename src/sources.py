"""
Low-level download functions, one per data source.

Every function returns the same thing: a DataFrame with three columns
    date       the period the value refers to (e.g. 2026-09-01 for September CPI)
    value      the number
    available  the date from which the value was known (point-in-time)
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
def fetch_fred(series_id: str, start: str) -> pd.DataFrame:
    """Download the latest version of one FRED series."""
    params = {"series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json",
              "observation_start": start}
    obs = pd.DataFrame(http_get(FRED_BASE_URL, params).json()["observations"])
    out = pd.DataFrame({
        "date": pd.to_datetime(obs["date"]),
        "value": pd.to_numeric(obs["value"], errors="coerce"),   # "." (missing) -> NaN
    })
    return out.dropna().sort_values("date").reset_index(drop=True)


def fetch_fred_first_release(series_id: str, start: str) -> pd.DataFrame:
    """
    Download each observation AS FIRST PUBLISHED, with its publication date (ALFRED vintages).

    output_type=4 asks FRED for "initial release only": for every month we get the
    value that was published the first time, and 'realtime_start' is that publication
    date. This is exactly what a market participant knew at the time.
    """
    params = {"series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json",
              "observation_start": start, "output_type": 4,
              "realtime_start": "1776-07-04", "realtime_end": "9999-12-31"}
    obs = pd.DataFrame(http_get(FRED_BASE_URL, params).json()["observations"])
    if "realtime_start" not in obs.columns:
        raise RuntimeError("no release dates returned")
    first = pd.DataFrame({
        "date": pd.to_datetime(obs["date"]),
        "value": pd.to_numeric(obs["value"], errors="coerce"),
        "available": pd.to_datetime(obs["realtime_start"]),
    }).dropna()

    # ALFRED archives sometimes start after our sample begins (e.g. NFCI: 2011).
    # Older observations are taken from the latest vintage, dated with the
    # typical publication delay observed in the archived period (rounded up).
    latest = fetch_fred(series_id, start)
    older = latest[latest["date"] < first["date"].min()].copy()
    if not older.empty:
        typical_lag = (first["available"] - first["date"]).dt.days.median()
        older["available"] = older["date"] + pd.Timedelta(days=int(-(-typical_lag // 1)))
        first = pd.concat([older, first])
    return first.sort_values("date").reset_index(drop=True)


# --- Point-in-time rule ------------------------------------------------------------
def add_availability(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Add the 'available' column from the catalogue rule (unless the source provided it)."""
    df = df.copy()
    if rule == "first_release":
        return df                                   # already filled by ALFRED
    if rule == "same_day":
        df["available"] = df["date"]
    elif rule.startswith("month_end+"):
        k = int(rule.split("+")[1])
        # end of the reference month, then k more month-ends (e.g. Sept data -> 31 Oct for k=1)
        df["available"] = df["date"] + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(k)
    else:
        raise ValueError(f"unknown availability rule: {rule}")
    return df
