"""
Series catalogue: the single source of truth for every data series in the project.

For each series we record:
- name        : short name used everywhere in the project (and as column name)
- source      : "ecb" (ECB Data Portal), "fred" (Federal Reserve Bank of St. Louis)
                or "eurostat" (EU statistical office)
- ids         : one or more candidate identifiers, tried in order until one works
- freq        : "D" daily, "W" weekly, "M" monthly
- family      : economic family of the factor (used later for grouped importance);
                "check" = downloaded only to verify other series
- zone        : "EUR", "US" or "GLOBAL"
- availability: WHEN the value was known to the market (point-in-time rule)
      "same_day"      -> market prices, known at the close of the same day
      "next_bday"     -> published the next business day (effective fed funds rate)
      "first_release" -> exact first-publication date from ALFRED (FRED vintages)
      "month_end+k"   -> monthly data, assumed known only at the end of month m+k
                         (conservative rule: "in doubt, lag data")
- transform   : None, "yoy" (% change over 12 months) or "diff" (monthly change).
                For first_release series it is computed inside one published version
                of the series (see sources.fetch_fred_first_release).
- units       : FRED transformation computed by FRED itself (check series only)
- bounds      : plausible range of values; a value outside is a critical data error
- use_in_model: True if the series feeds the model's features. Problems on these series
                are critical (they stop the pipeline); others only produce warnings.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Series:
    name: str
    source: str
    ids: tuple
    freq: str
    family: str
    zone: str
    availability: str
    description: str
    transform: str | None = None
    use_in_model: bool = True
    units: str | None = None
    bounds: tuple | None = None


YIELD_BOUNDS = (-2.0, 12.0)   # % — sovereign yields since 2004 lie well inside this range


def _ecb_curve(name, issuers, kind, maturity, family, description, use=True):
    """Helper for ECB yield-curve keys (issuers: G_N_A = AAA, G_N_C = all; kind: SR spot, PY par)."""
    key = f"YC/B.U2.EUR.4F.{issuers}.SV_C_YM.{kind}_{maturity}"
    return Series(name, "ecb", (key,), "D", family, "EUR", "same_day", description,
                  use_in_model=use, bounds=YIELD_BOUNDS)


CATALOGUE = [
    # ---------------------------------------------------------------- curve: euro area
    # Spot (zero-coupon) curve: full shape of the curve; the 10Y also feeds the sovereign spread.
    *[_ecb_curve(f"EUR_{m}", "G_N_A", "SR", m, "curve", f"Euro area AAA govt spot rate, {m}",
                 use=(m == "10Y"))
      for m in ("3M", "1Y", "2Y", "5Y", "10Y", "30Y")],
    # Par yields: same convention as U.S. Treasury constant-maturity yields -> used for the target.
    *[_ecb_curve(f"EUR_PAR_{m}", "G_N_A", "PY", m, "curve", f"Euro area AAA govt par yield, {m}")
      for m in ("2Y", "5Y", "10Y")],

    # ---------------------------------------------------------------- curve: United States
    *[Series(f"US_{m}", "fred", (sid,), "D", "curve", "US", "same_day",
             f"U.S. Treasury constant-maturity (par) yield, {m}",
             use_in_model=m in ("2Y", "5Y", "10Y"), bounds=YIELD_BOUNDS)
      for m, sid in (("3M", "DGS3MO"), ("1Y", "DGS1"), ("2Y", "DGS2"),
                     ("5Y", "DGS5"), ("10Y", "DGS10"), ("30Y", "DGS30"))],

    # ---------------------------------------------------------------- monetary policy
    Series("EUR_DFR", "ecb", ("FM/D.U2.EUR.4F.KR.DFR.LEV", "FM/B.U2.EUR.4F.KR.DFR.LEV"), "D",
           "policy", "EUR", "same_day", "ECB deposit facility rate", bounds=(-1.0, 6.0)),
    Series("EUR_ESTR", "ecb", ("EST/B.EU000A2X2A25.WT",), "D", "policy", "EUR", "same_day",
           "Euro short-term rate (€STR), from Oct 2019", use_in_model=False, bounds=(-1.0, 6.0)),
    Series("US_FFR", "fred", ("DFF",), "D", "policy", "US", "next_bday",
           "Effective federal funds rate (published by the NY Fed the next business day)",
           bounds=(0.0, 10.0)),

    # ---------------------------------------------------------------- inflation
    Series("US_BE10", "fred", ("T10YIE",), "D", "inflation", "US", "same_day",
           "10-year breakeven inflation (nominal minus TIPS yield)", bounds=(-1.0, 6.0)),
    Series("US_5Y5Y", "fred", ("T5YIFR",), "D", "inflation", "US", "same_day",
           "5-year, 5-year forward inflation expectation", bounds=(-1.0, 6.0)),
    Series("US_CPI_YOY", "fred", ("CPIAUCSL",), "M", "inflation", "US", "first_release",
           "U.S. CPI, all items, % change over 12 months (first release)", transform="yoy",
           bounds=(-5.0, 15.0)),
    Series("US_CORE_YOY", "fred", ("CPILFESL",), "M", "inflation", "US", "first_release",
           "U.S. core CPI (ex food & energy), % change over 12 months (first release)", transform="yoy",
           bounds=(-3.0, 12.0)),
    # Since 2026 the ECB publishes the HICP in a new dataset ("HICP", suffix 4D0);
    # the old "ICP" dataset stops in December 2025.
    Series("EA_HICP_YOY", "ecb", ("HICP/M.U2.N.000000.4D0.ANR", "ICP/M.U2.N.000000.4.ANR"),
           "M", "inflation", "EUR", "month_end+1", "Euro area HICP, annual rate of change",
           bounds=(-3.0, 15.0)),
    Series("EA_CORE_YOY", "ecb", ("HICP/M.U2.N.XEF000.4D0.ANR", "ICP/M.U2.N.XEF000.4.ANR"),
           "M", "inflation", "EUR", "month_end+1",
           "Euro area HICP excl. energy, food, alcohol & tobacco, annual rate of change",
           bounds=(-3.0, 12.0)),

    # ---------------------------------------------------------------- activity
    Series("US_UNRATE", "fred", ("UNRATE",), "M", "activity", "US", "first_release",
           "U.S. unemployment rate (first release)", bounds=(2.0, 20.0)),
    Series("US_PAYROLLS_CHG", "fred", ("PAYEMS",), "M", "activity", "US", "first_release",
           "U.S. nonfarm payrolls, monthly change in thousands (first release)", transform="diff",
           use_in_model=False, bounds=(-25000.0, 8000.0)),
    Series("US_IP_YOY", "fred", ("INDPRO",), "M", "activity", "US", "first_release",
           "U.S. industrial production, % change over 12 months (first release)", transform="yoy",
           bounds=(-25.0, 25.0)),
    Series("EA_UNRATE", "ecb", ("LFSI/M.U2.S.UNEHRT.TOTAL0.15_74.T", "LFSI/M.I9.S.UNEHRT.TOTAL0.15_74.T"),
           "M", "activity", "EUR", "month_end+2", "Euro area unemployment rate (changing composition)",
           bounds=(3.0, 15.0)),
    # The ECB copy of this series stopped in Sept 2025: we use Eurostat directly (euro area 20 countries).
    Series("EA_IP_YOY", "eurostat", ("sts_inpr_m?geo=EA20&nace_r2=B-D&s_adj=SCA&unit=I21&indic_bt=PRD",),
           "M", "activity", "EUR", "month_end+2",
           "Euro area industrial production (mining, manufacturing, energy), % change over 12 months",
           transform="yoy", bounds=(-40.0, 50.0)),   # widened 4 Nov 2026: Covid base effect, +41.6% in Apr 2021 (genuine)

    # ---------------------------------------------------------------- risk & financial conditions
    Series("VIX", "fred", ("VIXCLS",), "D", "risk", "GLOBAL", "same_day",
           "CBOE VIX (S&P 500 implied volatility)", bounds=(5.0, 100.0)),
    Series("US_BAA_SPREAD", "fred", ("BAA10Y",), "D", "risk", "US", "same_day",
           "Moody's Baa corporate yield minus 10-year Treasury", bounds=(0.5, 8.0)),
    Series("US_NFCI", "fred", ("NFCI",), "W", "risk", "US", "first_release",
           "Chicago Fed National Financial Conditions Index (first release; latest vintage before 2011)",
           bounds=(-1.5, 6.0)),
    *[_ecb_curve(f"EUR_ALLGOV_{m}", "G_N_C", "SR", m, "risk",
                 f"Euro area all-issuers govt spot rate, {m} (vs AAA = sovereign risk premium)",
                 use=(m == "10Y"))
      for m in ("2Y", "10Y")],

    # ---------------------------------------------------------------- other
    Series("BRENT", "fred", ("DCOILBRENTEU",), "D", "other", "GLOBAL", "same_day",
           "Brent crude oil spot price, USD per barrel", bounds=(5.0, 250.0)),
    Series("EURUSD", "ecb", ("EXR/D.USD.EUR.SP00.A",), "D", "other", "GLOBAL", "same_day",
           "ECB euro reference rate, USD per EUR", bounds=(0.8, 1.8)),

    # ---------------------------------------------------------------- checks only
    Series("US_2S10S_FRED", "fred", ("T10Y2Y",), "D", "check", "US", "same_day",
           "FRED's own 10Y minus 2Y spread, used to verify our computation", use_in_model=False,
           bounds=(-3.0, 4.0)),
    Series("US_CPI_YOY_LATEST", "fred", ("CPIAUCSL",), "M", "check", "US", "month_end+1",
           "U.S. CPI % change over 12 months computed by FRED (latest version), to verify ours",
           use_in_model=False, units="pc1", bounds=(-5.0, 15.0)),
    Series("US_CORE_YOY_LATEST", "fred", ("CPILFESL",), "M", "check", "US", "month_end+1",
           "U.S. core CPI % change over 12 months computed by FRED (latest version), to verify ours",
           use_in_model=False, units="pc1", bounds=(-3.0, 12.0)),
    Series("US_IP_YOY_LATEST", "fred", ("INDPRO",), "M", "check", "US", "month_end+1",
           "U.S. industrial production % change over 12 months computed by FRED (latest), to verify ours",
           use_in_model=False, units="pc1", bounds=(-25.0, 25.0)),
    Series("EURUSD_FRED", "fred", ("DEXUSEU",), "D", "check", "GLOBAL", "same_day",
           "USD per EUR, Federal Reserve H.10 noon buying rate, to verify the ECB rate",
           use_in_model=False, bounds=(0.8, 1.8)),
]

BY_NAME = {s.name: s for s in CATALOGUE}

if __name__ == "__main__":
    for s in CATALOGUE:
        print(f"{s.name:<19} {s.source:<8} {s.freq}  {s.family:<9} {s.zone:<6} {s.availability:<13} "
              f"{'model' if s.use_in_model else '-':<5} {s.description}")
    print(f"\n{len(CATALOGUE)} series")
