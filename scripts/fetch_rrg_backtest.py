#!/usr/bin/env python3
"""
Back-test of the RRG quadrants (walk-forward, no look-ahead in the signal).

For every week in ~10 years of history, for every security, the RRG quadrant is
computed from data available up to that week only (same formula as fetch_rrg.py).
We then record what happened NEXT: the forward return of the security minus the
forward return of the benchmark (ACWI, or SET Index for SET100) over H weeks.

For each parameter set (SMA fast / SMA slow / momentum lookback), group, horizon and
quadrant we store:
    n         number of observations (security-weeks)
    excess    average forward excess return vs benchmark, in %
    hit       % of observations that beat the benchmark
    t         rough t-stat of the average excess (n adjusted for overlapping windows;
              still optimistic because securities move together)
plus an "All" column = every observation (the baseline to compare with).

Writes data/rrg_backtest.json.   Read the caveats printed in the "note" field.
"""

import json
import math
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

import fetch_rrg as rrg

# (fast SMA weeks, slow SMA weeks, momentum lookback weeks)
PARAMS = [(5, 20, 2), (5, 20, 4), (10, 40, 4), (10, 40, 8), (13, 52, 4), (13, 52, 8), (20, 60, 4)]
HORIZONS = [1, 2, 3, 4, 8, 13, 26]            # weeks ahead
QUADS = ["Leading", "Weakening", "Lagging", "Improving"]
POOLED = "All USD groups (pooled, de-duplicated)"
MIN_WEEKS = 120

_cache = {}


def weekly_close(ticker):
    if ticker in _cache:
        return _cache[ticker]
    hist = yf.download(ticker, period="10y", interval="1d", progress=False, auto_adjust=True)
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


def quad_series(ratio, mom):
    q = pd.Series("Lagging", index=ratio.index)
    q[(ratio >= 100) & (mom >= 100)] = "Leading"
    q[(ratio >= 100) & (mom < 100)] = "Weakening"
    q[(ratio < 100) & (mom >= 100)] = "Improving"
    return q


def observations(price, bench, fast, slow, mom_n):
    """DataFrame: quadrant at week t + forward excess return (%) for each horizon."""
    df = pd.concat([price, bench], axis=1, join="inner").dropna()
    df.columns = ["p", "b"]
    if len(df) < MIN_WEEKS:
        return None
    rs = df["p"] / df["b"]
    ratio = 100 * rs.rolling(fast).mean() / rs.rolling(slow).mean()
    mom = 100 * ratio / ratio.shift(mom_n)
    out = pd.DataFrame({"q": quad_series(ratio, mom)})
    # market regime at week t: benchmark below its own 40-week average = down-trend
    out["bear"] = (df["b"] < df["b"].rolling(40).mean()).astype(bool)
    valid = ratio.notna() & mom.notna()
    for h in HORIZONS:
        fp = df["p"].shift(-h) / df["p"] - 1
        fb = df["b"].shift(-h) / df["b"] - 1
        out[f"x{h}"] = (fp - fb) * 100
        out[f"r{h}"] = fp * 100
        out[f"bf{h}"] = fb * 100
    return out[valid].dropna(subset=[f"x{HORIZONS[0]}"])


def stats(values, h):
    v = values.dropna()
    n = int(len(v))
    if n < 30:
        return {"n": n}
    mean = float(v.mean())
    sd = float(v.std())
    n_eff = max(n / h, 2)
    t = mean / (sd / math.sqrt(n_eff)) if sd > 0 else 0.0
    return {"n": n, "excess": round(mean, 2), "hit": round(float((v > 0).mean() * 100), 1), "t": round(t, 2)}


def price_stats(st, rets):
    """Add absolute price outcome: avg price change (%) and share of times price rose (%)."""
    v = rets.dropna()
    if len(v) >= 30:
        st["ret"] = round(float(v.mean()), 2)
        st["up"] = round(float((v > 0).mean() * 100), 1)
    return st


def aggregate(frames):
    """frames: list of observation DataFrames -> {horizon: {quadrant|All: stats}}"""
    if not frames:
        return None
    allobs = pd.concat(frames, ignore_index=True)
    res = {}

    def block(d, h):
        col, rc = f"x{h}", f"r{h}"
        r = {"All": price_stats(stats(d[col], h), d[rc])}
        for q in QUADS:
            m = d["q"] == q
            r[q] = price_stats(stats(d.loc[m, col], h), d.loc[m, rc])
        return r

    for h in HORIZONS:
        r = block(allobs, h)
        # BEAR_T: benchmark in a down-trend on the day you would buy (knowable in advance)
        r["BEAR_T"] = block(allobs[allobs["bear"]], h)
        # FALL: benchmark actually fell over the holding period (hindsight - "if the market drops")
        r["FALL"] = block(allobs[allobs[f"bf{h}"] < 0], h)
        res[str(h)] = r
    return res


def main():
    benchmarks = {}
    group_tickers = {}   # group -> list of (key, ticker)
    group_bench = {}
    for gname, (members, bticker, blabel) in rrg.RRG_GROUPS.items():
        group_bench[gname] = (bticker, blabel)
        group_tickers[gname] = [(k, v[0]) for k, v in members.items()]
        if bticker not in benchmarks:
            benchmarks[bticker] = weekly_close(bticker)

    # observations[param][ticker@bench] = DataFrame
    obs = {p: {} for p in PARAMS}
    for gname, lst in group_tickers.items():
        bticker = group_bench[gname][0]
        bench = benchmarks[bticker]
        if bench is None:
            continue
        for _, ticker in lst:
            key = f"{ticker}@{bticker}"
            if all(key in obs[p] for p in PARAMS):
                continue
            try:
                price = weekly_close(ticker)
                if price is None:
                    continue
                for p in PARAMS:
                    obs[p][key] = observations(price, bench, *p)
            except Exception:
                for p in PARAMS:
                    obs[p].setdefault(key, None)

    groups_out = {}
    for gname, lst in group_tickers.items():
        bticker, blabel = group_bench[gname]
        gres = {"benchmark": bticker, "benchmark_label": blabel, "params": {}}
        count = 0
        for p in PARAMS:
            frames = [obs[p].get(f"{t}@{bticker}") for _, t in lst]
            frames = [f for f in frames if f is not None and len(f)]
            count = len(frames)
            agg = aggregate(frames)
            if agg:
                gres["params"]["%d/%d/%d" % p] = agg
        gres["securities"] = count
        groups_out[gname] = gres

    # pooled (USD groups vs ACWI), de-duplicated by ticker
    pooled_keys = sorted({f"{t}@ACWI" for g, lst in group_tickers.items()
                          if group_bench[g][0] == "ACWI" for _, t in lst})
    pooled = {"benchmark": "ACWI", "benchmark_label": "iShares MSCI ACWI (all-country world)", "params": {}}
    n_sec = 0
    for p in PARAMS:
        frames = [obs[p].get(k) for k in pooled_keys]
        frames = [f for f in frames if f is not None and len(f)]
        n_sec = len(frames)
        agg = aggregate(frames)
        if agg:
            pooled["params"]["%d/%d/%d" % p] = agg
    pooled["securities"] = n_sec
    groups_out = {POOLED: pooled, **groups_out}

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params_meaning": "fast SMA / slow SMA / momentum lookback (all in weeks)",
        "horizons_weeks": HORIZONS,
        "regimes": {"BEAR_T": "benchmark below its 40-week average at purchase date", "FALL": "benchmark fell over the holding period (hindsight)"},
        "note": ("Walk-forward back-test, ~10y of weekly data. Excess = forward return of the security "
                 "minus the benchmark's, in %. CAUTION: (1) survivorship bias - the lists are TODAY's "
                 "constituents/winners, so results are flattered, especially for stock groups; "
                 "(2) overlapping windows and correlated securities make t-stats optimistic; "
                 "(3) no costs/slippage; (4) past behaviour may not repeat; (5) many parameter sets "
                 "were tried, so the best-looking one is partly luck. Educational use only, "
                 "not investment advice."),
        "groups": groups_out,
    }
    with open("data/rrg_backtest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Wrote data/rrg_backtest.json: {len(groups_out)} groups, {len(PARAMS)} param sets, {len(_cache)} tickers")


if __name__ == "__main__":
    main()
