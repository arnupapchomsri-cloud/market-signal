#!/usr/bin/env python3
"""
Daily performance snapshot (end-of-day closes, not real-time).

For every ticker in every GROUP below: 1D, 1W, 1M, MTD, YTD, 1Y % return from
Yahoo Finance daily closes.
  1D  = last close vs previous close
  1W  = vs close on/before (last date - 7 days)
  1M  = vs close on/before (last date - 1 month)
  MTD = vs last close of the previous month
  YTD = vs last close of the previous year
  1Y  = vs close on/before (last date - 1 year)
Writes data/etf_perf.json  (groups -> ticker -> numbers).

HOW TO ADD A SECURITY: add one line to the right list, e.g.  ("QQQ", "Invesco QQQ"),
in the format  ("YAHOO_TICKER", "label").  Prices are in each security's local currency.
"""

import json
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf


def _g(pairs):
    """[(ticker, label), ...] -> {key: (ticker, label)} with key = ticker."""
    return {t: (t, label) for t, label in pairs}


ETFS = {
    "XLE":  ("XLE",  "Energy Select Sector SPDR"),
    "XLF":  ("XLF",  "Financial Select Sector SPDR"),
    "XLK":  ("XLK",  "Technology Select Sector SPDR"),
    "XLU":  ("XLU",  "Utilities Select Sector SPDR"),
    "XLV":  ("XLV",  "Health Care Select Sector SPDR"),
    "XLY":  ("XLY",  "Consumer Discretionary Select SPDR"),
    "XLP":  ("XLP",  "Consumer Staples Select SPDR"),
    "XLC":  ("XLC",  "Communication Services Select SPDR"),
    "XLRE": ("XLRE", "Real Estate Select Sector SPDR"),
    "XLI":  ("XLI",  "Industrial Select Sector SPDR"),
    "XLB":  ("XLB",  "Materials Select Sector SPDR"),
    "SOXX": ("SOXX", "iShares Semiconductor ETF"),
    "DRAM": ("DRAM", "Roundhill Memory ETF"),
    "ESPO": ("ESPO", "VanEck Video Gaming & eSports ETF"),
    "GLD":  ("GLD",  "SPDR Gold Shares"),
    "TLT":  ("TLT",  "iShares 20+ Year Treasury Bond ETF"),
    "IEF":  ("IEF",  "iShares 7-10 Year Treasury Bond ETF"),
}

US_BROAD_ETFS = _g([
    ("SPY", "SPDR S&P 500 ETF"), ("VOO", "Vanguard S&P 500 ETF"), ("QQQ", "Invesco QQQ (NASDAQ-100)"),
    ("DIA", "SPDR Dow Jones ETF"), ("IWM", "iShares Russell 2000 ETF"), ("VTI", "Vanguard Total US Market"),
    ("RSP", "Invesco S&P 500 Equal Weight"), ("VUG", "Vanguard Growth ETF"), ("VTV", "Vanguard Value ETF"),
    ("SCHD", "Schwab US Dividend Equity"), ("VIG", "Vanguard Dividend Appreciation"),
    ("MTUM", "iShares MSCI USA Momentum"), ("QUAL", "iShares MSCI USA Quality"),
])

COUNTRY_ETFS = _g([
    ("VT", "Vanguard Total World Stock"), ("VEA", "Vanguard Developed Markets"),
    ("VWO", "Vanguard Emerging Markets"), ("EEM", "iShares MSCI Emerging Markets"),
    ("EFA", "iShares MSCI EAFE"), ("EWJ", "iShares MSCI Japan"), ("EWY", "iShares MSCI South Korea"),
    ("EWT", "iShares MSCI Taiwan"), ("FXI", "iShares China Large-Cap"), ("MCHI", "iShares MSCI China"),
    ("KWEB", "KraneShares China Internet"), ("INDA", "iShares MSCI India"), ("EWZ", "iShares MSCI Brazil"),
    ("EWG", "iShares MSCI Germany"), ("EWU", "iShares MSCI United Kingdom"), ("EWQ", "iShares MSCI France"),
    ("EWH", "iShares MSCI Hong Kong"), ("EWS", "iShares MSCI Singapore"), ("THD", "iShares MSCI Thailand"),
    ("VNM", "VanEck Vietnam ETF"), ("EIDO", "iShares MSCI Indonesia"), ("EWM", "iShares MSCI Malaysia"),
    ("EPHE", "iShares MSCI Philippines"), ("EZA", "iShares MSCI South Africa"),
])

THEMATIC_ETFS = _g([
    ("SMH", "VanEck Semiconductor ETF"), ("IGV", "iShares Expanded Tech-Software"),
    ("ARKK", "ARK Innovation ETF"), ("XBI", "SPDR S&P Biotech"), ("IBB", "iShares Biotechnology"),
    ("ICLN", "iShares Global Clean Energy"), ("URA", "Global X Uranium"), ("LIT", "Global X Lithium & Battery"),
    ("CIBR", "First Trust Cybersecurity"), ("ITA", "iShares US Aerospace & Defense"),
    ("KRE", "SPDR S&P Regional Banking"), ("XHB", "SPDR S&P Homebuilders"), ("JETS", "US Global Jets ETF"),
    ("BOTZ", "Global X Robotics & AI"), ("AIQ", "Global X AI & Technology"), ("COPX", "Global X Copper Miners"),
    ("GDX", "VanEck Gold Miners"), ("XOP", "SPDR S&P Oil & Gas Exploration"), ("OIH", "VanEck Oil Services"),
])

BOND_COMMODITY_ETFS = _g([
    ("AGG", "iShares Core US Aggregate Bond"), ("BND", "Vanguard Total Bond Market"),
    ("LQD", "iShares Investment Grade Corp Bond"), ("HYG", "iShares High Yield Corp Bond"),
    ("TIP", "iShares TIPS Bond"), ("SHY", "iShares 1-3 Year Treasury"), ("EMB", "iShares JPM EM Bond"),
    ("VNQ", "Vanguard Real Estate ETF"), ("SLV", "iShares Silver Trust"), ("USO", "United States Oil Fund"),
    ("UNG", "United States Natural Gas Fund"), ("DBC", "Invesco DB Commodity Index"),
    ("CPER", "United States Copper Index Fund"), ("IBIT", "iShares Bitcoin Trust"),
    ("ETHA", "iShares Ethereum Trust"), ("UUP", "Invesco DB US Dollar Bullish"),
])

INDICES = {
    "SPX":    ("^GSPC",       "S&P 500"),
    "DJI":    ("^DJI",        "Dow Jones Industrial Average"),
    "NDX":    ("^NDX",        "NASDAQ-100"),
    "IXIC":   ("^IXIC",       "NASDAQ Composite"),
    "RUT":    ("^RUT",        "Russell 2000"),
    "SOX":    ("^SOX",        "PHLX Semiconductor Index"),
    "NIKKEI": ("^N225",       "Nikkei 225 (Japan)"),
    "KOSPI":  ("^KS11",       "KOSPI (Korea)"),
    "HSI":    ("^HSI",        "Hang Seng (Hong Kong)"),
    "CSI300": ("000300.SS",   "CSI 300 (China)"),
    "SENSEX": ("^BSESN",      "BSE Sensex (India)"),
    "SXXP":   ("^STOXX",      "STOXX Europe 600"),
    "DAX":    ("^GDAXI",      "DAX (Germany)"),
    "FTSE":   ("^FTSE",       "FTSE 100 (UK)"),
    "SET":    ("^SET.BK",     "SET Index (Thailand)"),
    "VNI":    ("^VNINDEX.VN", "VN-Index (Vietnam)"),
    "PSEI":   ("PSEI.PS",     "PSEi (Philippines)"),
}

MAG7 = {
    "AAPL":  ("AAPL",  "Apple"),
    "MSFT":  ("MSFT",  "Microsoft"),
    "GOOGL": ("GOOGL", "Alphabet (Google)"),
    "AMZN":  ("AMZN",  "Amazon"),
    "NVDA":  ("NVDA",  "NVIDIA"),
    "META":  ("META",  "Meta Platforms"),
    "TSLA":  ("TSLA",  "Tesla"),
}

US_LARGE_CAPS = _g([
    ("AVGO", "Broadcom"), ("BRK-B", "Berkshire Hathaway B"), ("JPM", "JPMorgan Chase"), ("V", "Visa"),
    ("MA", "Mastercard"), ("LLY", "Eli Lilly"), ("UNH", "UnitedHealth"), ("XOM", "Exxon Mobil"),
    ("WMT", "Walmart"), ("COST", "Costco"), ("JNJ", "Johnson & Johnson"), ("PG", "Procter & Gamble"),
    ("HD", "Home Depot"), ("BAC", "Bank of America"), ("NFLX", "Netflix"), ("ORCL", "Oracle"),
    ("CRM", "Salesforce"), ("ADBE", "Adobe"), ("AMD", "AMD"), ("PLTR", "Palantir"), ("UBER", "Uber"),
    ("KO", "Coca-Cola"), ("PEP", "PepsiCo"), ("MRK", "Merck"), ("ABBV", "AbbVie"), ("CVX", "Chevron"),
    ("DIS", "Disney"), ("CSCO", "Cisco"), ("GE", "GE Aerospace"), ("CAT", "Caterpillar"),
    ("GS", "Goldman Sachs"), ("MCD", "McDonald's"), ("NKE", "Nike"), ("INTC", "Intel"),
])

GLOBAL_LARGE_CAPS = _g([
    ("TSM", "TSMC (ADR)"), ("ASML", "ASML (Netherlands)"), ("NVO", "Novo Nordisk (ADR)"),
    ("SAP", "SAP (ADR)"), ("TM", "Toyota (ADR)"), ("SONY", "Sony (ADR)"), ("BABA", "Alibaba (ADR)"),
    ("PDD", "PDD Holdings (ADR)"), ("JD", "JD.com (ADR)"), ("BIDU", "Baidu (ADR)"),
    ("TCEHY", "Tencent (US OTC)"), ("SHEL", "Shell (ADR)"), ("AZN", "AstraZeneca (ADR)"),
    ("HSBC", "HSBC (ADR)"), ("NVS", "Novartis (ADR)"), ("HDB", "HDFC Bank (ADR)"),
    ("INFY", "Infosys (ADR)"), ("MELI", "MercadoLibre"), ("SE", "Sea Ltd"), ("SHOP", "Shopify"),
    ("SPOT", "Spotify"), ("0700.HK", "Tencent (Hong Kong)"), ("7203.T", "Toyota (Tokyo)"),
    ("MC.PA", "LVMH (Paris)"), ("NESN.SW", "Nestle (Swiss)"), ("005930.KS", "Samsung Electronics (Korea)"),
])

# SOXX holdings (iShares Semiconductor ETF), as of Oct 2026
SOXX_HOLDINGS = {
    "AMD":  ("AMD",  "Advanced Micro Devices"),
    "NVDA": ("NVDA", "NVIDIA"),
    "MU":   ("MU",   "Micron Technology"),
    "AVGO": ("AVGO", "Broadcom"),
    "MRVL": ("MRVL", "Marvell Technology"),
    "INTC": ("INTC", "Intel"),
    "TSM":  ("TSM",  "TSMC (ADR)"),
    "AMAT": ("AMAT", "Applied Materials"),
    "ADI":  ("ADI",  "Analog Devices"),
    "KLAC": ("KLAC", "KLA Corp"),
    "LRCX": ("LRCX", "Lam Research"),
    "TXN":  ("TXN",  "Texas Instruments"),
    "NXPI": ("NXPI", "NXP Semiconductors"),
    "MPWR": ("MPWR", "Monolithic Power Systems"),
    "TER":  ("TER",  "Teradyne"),
    "QCOM": ("QCOM", "Qualcomm"),
    "ASML": ("ASML", "ASML Holding"),
    "ALAB": ("ALAB", "Astera Labs"),
    "MCHP": ("MCHP", "Microchip Technology"),
    "CRDO": ("CRDO", "Credo Technology"),
    "ON":   ("ON",   "ON Semiconductor"),
    "ASX":  ("ASX",  "ASE Technology (ADR)"),
    "ENTG": ("ENTG", "Entegris"),
    "MTSI": ("MTSI", "MACOM Technology"),
    "UMC":  ("UMC",  "United Microelectronics (ADR)"),
    "ARM":  ("ARM",  "Arm Holdings"),
    "STM":  ("STM",  "STMicroelectronics"),
    "SWKS": ("SWKS", "Skyworks Solutions"),
    "NVMI": ("NVMI", "Nova Ltd"),
    "RMBS": ("RMBS", "Rambus"),
}

# DRAM (Roundhill Memory ETF): ONLY the publicly-listed holdings confirmed so far.
DRAM_HOLDINGS = {
    "005930": ("005930.KS", "Samsung Electronics"),
    "000660": ("000660.KS", "SK Hynix"),
    "MU":     ("MU",        "Micron Technology"),
    "SNDK":   ("SNDK",      "SanDisk"),
    "STX":    ("STX",       "Seagate Technology"),
    "WDC":    ("WDC",       "Western Digital"),
    "285A":   ("285A.T",    "Kioxia Holdings"),
}

_SET100_NAMES = {
    "ADVANC": "Advanced Info Service", "AEONTS": "Aeon Thana Sinsap", "AOT": "Airports of Thailand",
    "AMATA": "Amata Corp", "AP": "AP (Thailand)", "AAV": "Asia Aviation", "BCP": "Bangchak Corp",
    "BBL": "Bangkok Bank", "BCH": "Bangkok Chain Hospital", "BLA": "Bangkok Life Assurance",
    "BJC": "Berli Jucker", "BDMS": "Bangkok Dusit Medical", "BTS": "BTS Group",
    "BH": "Bumrungrad Hospital", "CCET": "Cal-Comp Electronics", "CPN": "Central Pattana",
    "CENTEL": "Central Plaza Hotel", "CK": "CH. Karnchang", "CPF": "Charoen Pokphand Foods",
    "CHG": "Chularat Hospital", "CPALL": "CP All", "DELTA": "Delta Electronics (Thailand)",
    "EGCO": "Electricity Generating", "ERW": "Erawan Group", "GFPT": "GFPT",
    "GUNKUL": "Gunkul Engineering", "HANA": "Hana Microelectronics", "HMPRO": "Home Product Center",
    "ICHI": "Ichitan Group", "IVL": "Indorama Ventures", "IRPC": "IRPC", "JMART": "Jay Mart",
    "JMT": "JMT Network Services", "KBANK": "Kasikornbank", "KCE": "KCE Electronics",
    "KKP": "Kiatnakin Phatra Bank", "KTB": "Krung Thai Bank", "KTC": "Krungthai Card",
    "LH": "Land and Houses", "MEGA": "Mega Lifesciences", "MINT": "Minor International",
    "M": "MK Restaurant", "PTG": "PTG Energy", "PTT": "PTT", "PTTEP": "PTT Exploration & Production",
    "PTTGC": "PTT Global Chemical", "QH": "Quality Houses", "RATCH": "Ratch Group",
    "RCL": "Regional Container Lines", "SIRI": "Sansiri", "SCC": "Siam Cement",
    "GLOBAL": "Siam Global House", "STA": "Sri Trang Agro", "SAWAD": "Srisawad Corp",
    "SPALI": "Supalai", "THAI": "Thai Airways", "TOP": "Thai Oil", "THCOM": "Thaicom",
    "TCAP": "Thanachart Capital", "TASCO": "Tipco Asphalt", "TISCO": "Tisco Financial",
    "TTB": "TMBThanachart Bank", "TRUE": "True Corporation", "VGI": "VGI", "WHA": "WHA Corp",
    "EA": "Energy Absolute", "BA": "Bangkok Airways", "CBG": "Carabao Group", "PLANB": "Plan B Media",
    "BEM": "Bangkok Expressway & Metro", "COM7": "COM7", "GPSC": "Global Power Synergy",
    "SPRC": "Star Petroleum Refining", "TFG": "Thai Foods Group", "TU": "Thai Union",
    "BCPG": "BCPG", "WHAUP": "WHA Utilities & Power", "BGRIM": "B.Grimm Power",
    "PRM": "Prima Marine", "TOA": "TOA Paint", "MTC": "Muangthai Capital",
    "PR9": "Praram 9 Hospital", "OSP": "Osotspa", "DOHOME": "Dohome",
    "BAM": "Bangkok Commercial Asset Mgmt", "AWC": "Asset World Corp", "CRC": "Central Retail",
    "STGT": "Sri Trang Gloves", "SCGP": "SCG Packaging", "OR": "PTT Oil and Retail",
    "SCB": "SCB X", "TLI": "Thai Life Insurance", "BTG": "Betagro", "AURA": "Aurora Design",
    "MOSHI": "Moshi Moshi Retail", "STECON": "Stecon Group", "GULF": "Gulf Development",
    "TIDLOR": "Ngern Tid Lor", "MRDIY": "MR DIY (Thailand)",
}
SET100 = {k: (k + ".BK", v) for k, v in _SET100_NAMES.items()}

GROUPS = {
    "Sector & Key ETFs": ETFS,
    "US Broad ETFs": US_BROAD_ETFS,
    "Country ETFs": COUNTRY_ETFS,
    "Thematic ETFs": THEMATIC_ETFS,
    "Bond/Commodity/Crypto ETFs": BOND_COMMODITY_ETFS,
    "Major Indices": INDICES,
    "Mag7 & NASDAQ-100": {"NDX": INDICES["NDX"], **MAG7},
    "US Large Caps": US_LARGE_CAPS,
    "Global Large Caps": GLOBAL_LARGE_CAPS,
    "SET100": SET100,
    "SOXX Holdings": SOXX_HOLDINGS,
    "DRAM Holdings": DRAM_HOLDINGS,
}

_cache = {}


def get_close(hist):
    close = hist["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


def pct(last, base):
    if base is None or base == 0:
        return None
    return round((last / base - 1) * 100, 2)


def close_on_or_before(close, date):
    sub = close[close.index <= date]
    return float(sub.iloc[-1]) if len(sub) else None


def compute(ticker, label):
    if ticker in _cache:
        return dict(_cache[ticker], label=label)
    hist = yf.download(ticker, period="2y", interval="1d",
                       progress=False, auto_adjust=True)
    if hist.empty:
        res = {"ticker": ticker, "label": label, "error": "no_data"}
        _cache[ticker] = res
        return res
    close = get_close(hist)
    if len(close) < 25:
        res = {"ticker": ticker, "label": label, "error": "insufficient_data"}
        _cache[ticker] = res
        return res

    last_date = close.index[-1]
    last = float(close.iloc[-1])
    prev = float(close.iloc[-2])
    res = {
        "ticker": ticker,
        "label": label,
        "price": round(last, 2),
        "as_of": last_date.strftime("%Y-%m-%d"),
        "d1": pct(last, prev),
        "w1": pct(last, close_on_or_before(close, last_date - pd.Timedelta(days=7))),
        "m1": pct(last, close_on_or_before(close, last_date - pd.DateOffset(months=1))),
        "mtd": pct(last, close_on_or_before(close, last_date.replace(day=1) - pd.Timedelta(days=1))),
        "ytd": pct(last, close_on_or_before(close, last_date.replace(month=1, day=1) - pd.Timedelta(days=1))),
        "y1": pct(last, close_on_or_before(close, last_date - pd.DateOffset(years=1))),
    }
    _cache[ticker] = res
    return res


def main():
    out = {}
    for group, members in GROUPS.items():
        out[group] = {}
        for key, (ticker, label) in members.items():
            try:
                out[group][key] = compute(ticker, label)
            except Exception as exc:
                out[group][key] = {"ticker": ticker, "label": label, "error": str(exc)}

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": ("End-of-day closes from Yahoo Finance (price-adjusted), not real-time, "
                 "in each security's local currency. 1W = vs 7 days ago, 1M = vs 1 month ago, "
                 "MTD = vs last close of prior month, YTD = vs last close of prior year, "
                 "1Y = vs 1 year ago. Educational use only, not investment advice."),
        "groups": out,
    }
    with open("data/etf_perf.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    total = sum(len(v) for v in out.values())
    print(f"Wrote data/etf_perf.json: {len(GROUPS)} groups, {total} rows, {len(_cache)} unique tickers")


if __name__ == "__main__":
    main()
