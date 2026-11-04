"""
Series catalogue: the single source of truth for every data series in the project.

For each series we record:
- name        : short name used everywhere in the project (and as column name)
- source      : "ecb" (ECB Data Portal), "fred" (Federal Reserve Bank of St. Louis)
                or "eurostat" (EU statistical office)
- ids         : one or more candidate identifiers, tried in order until one works
- freq        : "D" daily, "W" weekly, "M" monthly
- family      : economic family of the factor (used later for grouped importance)
- zone        : "EUR", "US" or "GLOBAL"
- availability: WHEN the value was known to the market (point-in-time rule)
      "same_day"   -> market prices, known at the close of the same day
      "first_release" -> exact first-publication date from ALFRED (FRED vintages)
      "month_end+k" -> monthly data, assumed known only at the end of month m+k
                       (conservative rule: "in doubt, lag data")
- transform   : applied when building the panel: None, "yoy" (% change over 12 months)
                or "diff" (monthly change)
- use_in_model: False for series kept only for checks or interpretation
"""

from dataclasses import dataclass, field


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


def _ecb_curve(name, issuers, kind, maturity, family, description, use=True):
    """Helper for ECB yield-curve keys (issuers: G_N_A = AAA, G_N_C = all; kind: SR spot, PY par)."""
    key = f"YC/B.U2.EUR.4F.{issuers}.SV_C_YM.{kind}_{maturity}"
    return Series(name, "ecb", (key,), "D", family, "EUR", "same_day", description, use_in_model=use)


CATALOGUE = [
    # ---------------------------------------------------------------- curve: euro area
    *[_ecb_curve(f"EUR_{m}", "G_N_A", "SR", m, "curve", f"Euro area AAA govt spot rate, {m}")
      for m in ("3M", "1Y", "2Y", "5Y", "10Y", "30Y")],
    # Par yields: same convention as U.S. Treasury constant-maturity yields (to be checked)
    *[_ecb_curve(f"EUR_PAR_{m}", "G_N_A", "PY", m, "curve", f"Euro area AAA govt par yield, {m}", use=False)
      for m in ("2Y", "5Y", "10Y")],

    # ---------------------------------------------------------------- curve: United States
    *[Series(f"US_{m}", "fred", (sid,), "D", "curve", "US", "same_day",
             f"U.S. Treasury constant-maturity (par) yield, {m}")
      for m, sid in (("3M", "DGS3MO"), ("1Y", "DGS1"), ("2Y", "DGS2"),
                     ("5Y", "DGS5"), ("10Y", "DGS10"), ("30Y", "DGS30"))],

    # ---------------------------------------------------------------- monetary policy
    Series("EUR_DFR", "ecb", ("FM/D.U2.EUR.4F.KR.DFR.LEV", "FM/B.U2.EUR.4F.KR.DFR.LEV"), "D",
           "policy", "EUR", "same_day", "ECB deposit facility rate"),
    Series("EUR_ESTR", "ecb", ("EST/B.EU000A2X2A25.WT",), "D", "policy", "EUR", "same_day",
           "Euro short-term rate (€STR), from Oct 2019", use_in_model=False),
    Series("US_FFR", "fred", ("DFF",), "D", "policy", "US", "same_day",
           "Effective federal funds rate"),

    # ---------------------------------------------------------------- inflation
    Series("US_BE10", "fred", ("T10YIE",), "D", "inflation", "US", "same_day",
           "10-year breakeven inflation (nominal minus TIPS yield)"),
    Series("US_5Y5Y", "fred", ("T5YIFR",), "D", "inflation", "US", "same_day",
           "5-year, 5-year forward inflation expectation"),
    Series("US_CPI_YOY", "fred", ("CPIAUCSL",), "M", "inflation", "US", "first_release",
           "U.S. CPI, all items, % change over 12 months (first release)", transform="yoy"),
    Series("US_CORE_YOY", "fred", ("CPILFESL",), "M", "inflation", "US", "first_release",
           "U.S. core CPI (ex food & energy), % change over 12 months (first release)", transform="yoy"),
    # Since 2026 the ECB publishes the HICP in a new dataset ("HICP", suffix 4D0);
    # the old "ICP" dataset stops in December 2025.
    Series("EA_HICP_YOY", "ecb", ("HICP/M.U2.N.000000.4D0.ANR", "ICP/M.U2.N.000000.4.ANR"),
           "M", "inflation", "EUR", "month_end+1", "Euro area HICP, annual rate of change"),
    Series("EA_CORE_YOY", "ecb", ("HICP/M.U2.N.XEF000.4D0.ANR", "ICP/M.U2.N.XEF000.4.ANR"),
           "M", "inflation", "EUR", "month_end+1",
           "Euro area HICP excl. energy, food, alcohol & tobacco, annual rate of change"),

    # ---------------------------------------------------------------- activity
    Series("US_UNRATE", "fred", ("UNRATE",), "M", "activity", "US", "first_release",
           "U.S. unemployment rate (first release)"),
    Series("US_PAYROLLS_CHG", "fred", ("PAYEMS",), "M", "activity", "US", "first_release",
           "U.S. nonfarm payrolls, monthly change in thousands (first release)", transform="diff"),
    Series("US_IP_YOY", "fred", ("INDPRO",), "M", "activity", "US", "first_release",
           "U.S. industrial production, % change over 12 months (first release)", transform="yoy"),
    Series("EA_UNRATE", "ecb", ("LFSI/M.U2.S.UNEHRT.TOTAL0.15_74.T", "LFSI/M.I9.S.UNEHRT.TOTAL0.15_74.T"),
           "M", "activity", "EUR", "month_end+2", "Euro area unemployment rate (changing composition)"),
    # The ECB copy of this series stopped in Sept 2025: we use Eurostat directly (euro area 20 countries).
    Series("EA_IP_YOY", "eurostat", ("sts_inpr_m?geo=EA20&nace_r2=B-D&s_adj=SCA&unit=I21&indic_bt=PRD",),
           "M", "activity", "EUR", "month_end+2",
           "Euro area industrial production (mining, manufacturing, energy), % change over 12 months",
           transform="yoy"),

    # ---------------------------------------------------------------- risk & financial conditions
    Series("VIX", "fred", ("VIXCLS",), "D", "risk", "GLOBAL", "same_day",
           "CBOE VIX (S&P 500 implied volatility)"),
    Series("US_BAA_SPREAD", "fred", ("BAA10Y",), "D", "risk", "US", "same_day",
           "Moody's Baa corporate yield minus 10-year Treasury"),
    Series("US_NFCI", "fred", ("NFCI",), "W", "risk", "US", "first_release",
           "Chicago Fed National Financial Conditions Index (first release)"),
    *[_ecb_curve(f"EUR_ALLGOV_{m}", "G_N_C", "SR", m, "risk",
                 f"Euro area all-issuers govt spot rate, {m} (vs AAA = sovereign risk premium)")
      for m in ("2Y", "10Y")],

    # ---------------------------------------------------------------- other
    Series("BRENT", "fred", ("DCOILBRENTEU",), "D", "other", "GLOBAL", "same_day",
           "Brent crude oil spot price, USD per barrel"),
    Series("EURUSD", "ecb", ("EXR/D.USD.EUR.SP00.A",), "D", "other", "GLOBAL", "same_day",
           "ECB euro reference rate, USD per EUR"),

    # ---------------------------------------------------------------- checks only
    Series("US_2S10S_FRED", "fred", ("T10Y2Y",), "D", "check", "US", "same_day",
           "FRED's own 10Y minus 2Y spread, used to verify our computation", use_in_model=False),
]

BY_NAME = {s.name: s for s in CATALOGUE}

if __name__ == "__main__":
    for s in CATALOGUE:
        print(f"{s.name:<17} {s.source:<4} {s.freq}  {s.family:<9} {s.zone:<6} {s.availability:<13} {s.description}")
    print(f"\n{len(CATALOGUE)} series")
