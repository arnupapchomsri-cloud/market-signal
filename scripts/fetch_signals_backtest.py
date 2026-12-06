#!/usr/bin/env python3
"""
Back-test of the Market Signals STATES (the Thai labels on the Market Signals tab).

For every security, for ~10 years of daily data, the state is computed exactly like the live page
(price vs EMA20, price vs EMA50, EMA20 vs EMA50) using only data up to that day. We sample the state at
each week's last close and record what happened over the next 1/2/4/8/13/26 weeks:
    ret    average forward price change (%)
    up     % of observations where the price was higher
    med    median forward change (%)
    diff   ret minus the average of ALL observations in the same block (the baseline)
    t      rough t-stat of diff (n adjusted for overlapping windows; optimistic)
Blocks: ALL (every week), BEAR_T (global market, ACWI, below its 40-week average on that day - known in
advance), FALL (ACWI actually fell over the holding period - hindsight).

One fixed rule, no parameter search (so less risk of fooling ourselves), but the usual caveats apply:
survivorship bias, overlapping windows, correlated securities, no costs.
Writes data/signals_backtest.json.
"""

import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

import fetch_etf_perf as perf
import fetch_signals as sig

HORIZONS = [1, 2, 4, 8, 13, 26]
STATE_LIST = ["STRONG_UP", "EARLY_UP", "PULLBACK", "BOUNCE", "BREAKDOWN", "DOWN", "MIXED"]
MIN_WEEKS = 80
POOLED_ALL = "All securities (pooled, de-duplicated)"
POOLED_ETF = "ETFs & indices (pooled)"
POOLED_STK = "Individual stocks (pooled)"
ETF_GROUPS = {"Sector & Key ETFs", "US Broad ETFs", "Country ETFs", "Thematic ETFs",
              "Bond/Commodity/Crypto ETFs", "Major Indices"}
BENCH = "ACWI"

_cache = {}


def daily_close(ticker):
    if ticker in _cache:
        return _cache[ticker]
    try:
        hist = yf.download(ticker, period="10y", interval="1d", progress=False, auto_adjust=True)
        close = hist["Close"] if hist is not None and len(hist) else None
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        if close is not None:
            close = close.dropna()
            close.index = pd.to_datetime(close.index).tz_localize(None)
    except Exception:
        close = None
    _cache[ticker] = close
    return close


def state_codes(close):
    """Vectorised version of fetch_signals.classify -> Series of state names."""
    e20 = close.ewm(span=20, adjust=False).mean()
    e50 = close.ewm(span=50, adjust=False).mean()
    a, b, c = close > e20, close > e50, e20 > e50
    s = pd.Series("MIXED", index=close.index, dtype=object)
    s[a & b & c] = "STRONG_UP"
    s[a & b & ~c] = "EARLY_UP"
    s[~a & b & c] = "PULLBACK"
    s[a & ~b & ~c] = "BOUNCE"
    s[~a & ~b & c] = "BREAKDOWN"
    s[~a & ~b & ~c] = "DOWN"
    return s


def observations(close, bench_w):
    close = close.dropna()
    if len(close) < 60 + MIN_WEEKS * 5:
        return None
    st = state_codes(close).iloc[60:]                      # drop EMA warm-up
    px = close.iloc[60:]
    w = pd.DataFrame({"p": px, "s": st}).resample("W-FRI").last().dropna()
    if len(w) < MIN_WEEKS:
        return None
    out = pd.DataFrame({"s": w["s"]})
    b = bench_w.reindex(w.index, method="ffill")
    bma = bench_w.rolling(40).mean().reindex(w.index, method="ffill")
    out["bear"] = (b < bma).fillna(False).astype(bool)
    for h in HORIZONS:
        out[f"r{h}"] = (w["p"].shift(-h) / w["p"] - 1) * 100
        out[f"bf{h}"] = (b.shift(-h) / b - 1) * 100
    return out.dropna(subset=[f"r{HORIZONS[0]}"])


def cell(vals, h, base_mean):
    v = vals.dropna()
    n = int(len(v))
    if n < 30:
        return {"n": n}
    mean = float(v.mean())
    sd = float(v.std())
    n_eff = max(n / h, 2)
    t = (mean - base_mean) / (sd / math.sqrt(n_eff)) if sd > 0 else 0.0
    return {"n": n, "ret": round(mean, 2), "med": round(float(v.median()), 2),
            "up": round(float((v > 0).mean() * 100), 1), "diff": round(mean - base_mean, 2), "t": round(t, 2)}


def block(d, h):
    col = f"r{h}"
    base = float(d[col].dropna().mean()) if d[col].notna().any() else 0.0
    res = {"ALL": cell(d[col], h, base)}
    for s in STATE_LIST:
        res[s] = cell(d.loc[d["s"] == s, col], h, base)
    return res


def aggregate(frames):
    if not frames:
        return None
    allobs = pd.concat(frames, ignore_index=True)
    out = {}
    for h in HORIZONS:
        col = f"r{h}"
        b = block(allobs, h)
        b["BEAR_T"] = block(allobs[allobs["bear"]], h)
        fall = allobs[allobs[f"bf{h}"] < 0]
        b["FALL"] = block(fall, h)
        out[str(h)] = b
    return out


def main():
    bench = daily_close(BENCH)
    if bench is None or len(bench) < 400:
        raise SystemExit("ACWI history unavailable")
    bench_w = bench.resample("W-FRI").last().dropna()

    members = {}            # ticker -> obs frame
    group_frames = {}       # group -> list of frames (per ticker, de-duplicated within group)
    seen_global = {}
    for gname, mem in perf.GROUPS.items():
        frames = []
        for key, (ticker, label) in mem.items():
            if ticker not in members:
                members[ticker] = None
                try:
                    c = daily_close(ticker)
                    members[ticker] = observations(c, bench_w) if c is not None else None
                except Exception:
                    members[ticker] = None
            f = members[ticker]
            if f is not None and len(f):
                frames.append(f)
                seen_global.setdefault(ticker, set()).add(gname)
        group_frames[gname] = frames

    groups_out = {}
    pooled = [members[t] for t in seen_global]
    etf = [members[t] for t, gs in seen_global.items() if gs & ETF_GROUPS]
    stk = [members[t] for t, gs in seen_global.items() if not (gs & ETF_GROUPS)]
    for name, frames in ((POOLED_ALL, pooled), (POOLED_ETF, etf), (POOLED_STK, stk)):
        agg = aggregate(frames)
        if agg:
            groups_out[name] = {"securities": len(frames), "horizons": agg}
    for gname, frames in group_frames.items():
        agg = aggregate(frames)
        if agg:
            groups_out[gname] = {"securities": len(frames), "horizons": agg}

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "horizons_weeks": HORIZONS,
        "states": {k: {"label": v[0], "cls": v[1], "meaning": v[2]} for k, v in sig.STATES.items()},
        "regimes": {"BEAR_T": "ACWI below its 40-week average on the observation date (knowable in advance)",
                    "FALL": "ACWI fell over the holding period (hindsight)"},
        "note": ("Event study of the Market Signals states: state at each week's close (EMA20/EMA50 rule, no "
                 "look-ahead), then forward price change. diff = state average minus the average of all observations "
                 "in the same block. CAUTION: (1) survivorship bias - lists are TODAY's constituents, results flattered, "
                 "especially for single stocks; (2) weekly observations overlap and securities move together, so "
                 "t-stats are optimistic; (3) no costs or slippage; (4) the market rose over most of the sample, so "
                 "every state's average is positive - compare states with the baseline, not with zero; "
                 "(5) past behaviour may not repeat. Educational use only, not investment advice."),
        "groups": groups_out,
    }
    with open("data/signals_backtest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"Wrote data/signals_backtest.json: {len(groups_out)} groups, {len(members)} tickers")


if __name__ == "__main__":
    main()
