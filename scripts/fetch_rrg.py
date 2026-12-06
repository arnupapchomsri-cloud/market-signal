#!/usr/bin/env python3
"""
Relative Rotation Graph (RRG) data - approximation of the JdK method.

For each group, every security is compared with a benchmark (ACWI for the
USD-priced groups, SET Index for SET100) using WEEKLY closes:

    RS          = price / benchmark
    RS-Ratio    = 100 * SMA10(RS) / SMA40(RS)        (>100 = stronger than benchmark trend)
    RS-Momentum = 100 * RS-Ratio / RS-Ratio 4 weeks ago   (>100 = strength is improving)

Quadrants:  Leading (ratio>100, mom>100)   Weakening (ratio>100, mom<100)
            Lagging (ratio<100, mom<100)   Improving (ratio<100, mom>100)

NOTE: the official JdK RS-Ratio formula is proprietary; this is a transparent
approximation that follows the same idea. Use for direction, not exact values.
Writes data/rrg.json. The groups/tickers are reused from fetch_etf_perf.py.
"""

import json
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

import fetch_etf_perf as fp

TAIL = 26         # weeks of trail stored (the page lets you show 4/8/13/26)
FAST, SLOW, MOM = 10, 40, 4


def is_usd_listed(ticker):
    """Drop tickers listed in local currency (e.g. 0700.HK, 7203.T, 005930.KS)."""
    return "." not in ticker and not ticker.startswith("^")


def usd_only(members):
    return {k: v for k, v in members.items() if is_usd_listed(v[0])}


# group name -> (members, benchmark ticker, benchmark label)
ACWI = ("ACWI", "iShares MSCI ACWI (all-country world)")
RRG_GROUPS = {
    "Sector & Key ETFs":          (fp.ETFS, *ACWI),
    "US Broad ETFs":              (fp.US_BROAD_ETFS, *ACWI),
    "Country ETFs":               (fp.COUNTRY_ETFS, *ACWI),
    "Thematic ETFs":              (fp.THEMATIC_ETFS, *ACWI),
    "Bond/Commodity/Crypto ETFs": (fp.BOND_COMMODITY_ETFS, *ACWI),
    "Mag7":                       (fp.MAG7, *ACWI),
    "US Large Caps":              (fp.US_LARGE_CAPS, *ACWI),
    "Global Large Caps (US-listed)": (usd_only(fp.GLOBAL_LARGE_CAPS), *ACWI),
    "SOXX Holdings":              (fp.SOXX_HOLDINGS, *ACWI),
    "DRAM Holdings (US-listed)":  (usd_only(fp.DRAM_HOLDINGS), *ACWI),
    "SET100 (vs SET Index)":      (fp.SET100, "^SET.BK", "SET Index (Thailand)"),
}

_cache = {}


def weekly_close(ticker):
    if ticker in _cache:
        return _cache[ticker]
    hist = yf.download(ticker, period="3y", interval="1d", progress=False, auto_adjust=True)
    if hist.empty:
        _cache[ticker] = None
        return None
    close = hist["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    wk = close.resample("W-FRI").last().dropna()
    _cache[ticker] = wk
    return wk


def rrg_series(price, bench):
    df = pd.concat([price, bench], axis=1, join="inner").dropna()
    df.columns = ["p", "b"]
    if len(df) < SLOW + MOM + TAIL + 2:
        return None
    rs = df["p"] / df["b"]
    ratio = 100 * rs.rolling(FAST).mean() / rs.rolling(SLOW).mean()
    mom = 100 * ratio / ratio.shift(MOM)
    out = pd.concat([ratio, mom], axis=1).dropna().tail(TAIL)
    if len(out) < TAIL:
        return None
    return out


def quadrant(x, y):
    if x >= 100 and y >= 100:
        return "Leading"
    if x >= 100:
        return "Weakening"
    if y < 100:
        return "Lagging"
    return "Improving"


def main():
    groups = {}
    for gname, (members, bticker, blabel) in RRG_GROUPS.items():
        bench = weekly_close(bticker)
        points = {}
        for key, (ticker, label) in members.items():
            try:
                price = weekly_close(ticker)
                series = rrg_series(price, bench) if (price is not None and bench is not None) else None
                if series is None:
                    points[key] = {"label": label, "error": "insufficient_data"}
                    continue
                tail = [[round(float(r), 2), round(float(m), 2)] for r, m in series.itertuples(index=False)]
                x, y = tail[-1]
                points[key] = {
                    "label": label,
                    "x": x, "y": y,
                    "quadrant": quadrant(x, y),
                    "tail": tail,
                }
            except Exception as exc:
                points[key] = {"label": label, "error": str(exc)}
        asof = None
        if bench is not None and len(bench):
            asof = bench.index[-1].strftime("%Y-%m-%d")
        groups[gname] = {"benchmark": bticker, "benchmark_label": blabel, "as_of": asof, "points": points}

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": ("Approximate Relative Rotation Graph (weekly closes). RS-Ratio = 100 x SMA10/SMA40 of "
                 "price/benchmark; RS-Momentum = RS-Ratio vs 4 weeks ago. Educational use only, "
                 "not investment advice."),
        "tail_weeks": TAIL,
        "groups": groups,
    }
    with open("data/rrg.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    n = sum(len(g["points"]) for g in groups.values())
    print(f"Wrote data/rrg.json: {len(groups)} groups, {n} points")


if __name__ == "__main__":
    main()
