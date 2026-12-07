#!/usr/bin/env python3
"""Daily market signals for EVERY security shown in the Performance tab (plus the
original watchlist), grouped. Status is mechanical (EMA20 / EMA50 / 52-week range);
each security also gets a plain-Thai state label and a one-line reading.
Educational use only, not investment advice.

Writes data/signals.json:
  {"groups": {group: {key: {...}}}, "signals": {watchlist...}}   ("signals" kept for the old page)
"""

import json
import math
import sys
from datetime import datetime, timezone

try:
    import pandas as pd
    import yfinance as yf
except ImportError:
    print("Missing dependency: pip install yfinance pandas", file=sys.stderr)
    raise

import fetch_etf_perf as perf   # same security lists as the Performance tab

OUT_FILE = "data/signals.json"
METHODOLOGY = (
    "EMA20/EMA50 = % price is above/below the 20- and 50-day exponential moving average. "
    "52w high/low of daily closes are the TP/SL reference. R:R = remaining upside % to the 52w high "
    "divided by remaining downside % to the 52w low. State is mechanical, from price vs EMA20, "
    "price vs EMA50 and EMA20 vs EMA50. It describes the current trend, it is NOT a forecast "
    "(the rules have not been back-tested). Educational use only, not investment advice."
)

# state code -> (Thai label, css colour class, short meaning)
STATES = {
    "STRONG_UP":  ("ขาขึ้นแข็งแรง",        "g2", "ราคาอยู่เหนือทั้ง EMA20 และ EMA50 และ EMA20 อยู่เหนือ EMA50"),
    "EARLY_UP":   ("เริ่มฟื้นตัว",           "g1", "ราคากลับขึ้นเหนือทั้งสองเส้นแล้ว แต่ EMA20 ยังต่ำกว่า EMA50"),
    "PULLBACK":   ("พักตัวในขาขึ้น",         "y1", "ราคาย่อลงต่ำกว่า EMA20 แต่ยังเหนือ EMA50 ซึ่งยังเป็นแนวรับของขาขึ้น"),
    "BOUNCE":     ("เด้งในขาลง",           "y2", "ราคาเด้งเหนือ EMA20 แต่ยังต่ำกว่า EMA50 ยังไม่ยืนยันกลับตัว"),
    "BREAKDOWN":  ("ขาขึ้นเริ่มเสีย",       "o1", "ราคาหลุดต่ำกว่าทั้งสองเส้น ขณะที่ EMA20 ยังเหนือ EMA50 แนวโน้มเริ่มอ่อน"),
    "DOWN":       ("ขาลง",                "r1", "ราคาอยู่ต่ำกว่าทั้ง EMA20 และ EMA50 และ EMA20 ต่ำกว่า EMA50"),
    "MIXED":      ("สัญญาณขัดกัน",         "n0", "เส้นต่างๆ ไม่เรียงตัวชัดเจน"),
}

TICKERS = {
    "XLE":    ("XLE",       "Energy Select Sector SPDR"),
    "XLF":    ("XLF",       "Financial Select Sector SPDR"),
    "XLK":    ("XLK",       "Technology Select Sector SPDR"),
    "XLU":    ("XLU",       "Utilities Select Sector SPDR"),
    "XLV":    ("XLV",       "Health Care Select Sector SPDR"),
    "XLY":    ("XLY",       "Consumer Discretionary Select SPDR"),
    "XLP":    ("XLP",       "Consumer Staples Select SPDR"),
    "XLC":    ("XLC",       "Communication Services Select SPDR"),
    "XLRE":   ("XLRE",      "Real Estate Select Sector SPDR"),
    "SOXX":   ("SOXX",      "iShares Semiconductor ETF"),
    "SPX":    ("^GSPC",     "S&P 500"),
    "IXIC":   ("^IXIC",     "Nasdaq Composite"),
    "NIKKEI": ("^N225",     "Nikkei 225 (Japan)"),
    "SXXP":   ("^STOXX",    "STOXX Europe 600"),
    "SENSEX": ("^BSESN",    "S&P BSE Sensex (India)"),
    "KOSPI":  ("^KS11",     "KOSPI Composite (Korea)"),
    "HSI":    ("^HSI",      "Hang Seng Index (Hong Kong)"),
    "CSI300": ("000300.SS", "CSI 300 Index (China)"),
    "SET":    ("^SET.BK",   "SET Index (Thailand)"),
    "VNI":    ("^VNINDEX.VN", "VN-Index (Vietnam)"),
    "PSEI":   ("PSEI.PS",   "Philippine Stock Exchange Index"),
    "GOLD":   ("GLD",       "SPDR Gold Shares ETF"),
    "WTI":    ("CL=F",      "WTI Crude Oil Futures"),
    "DXY":    ("DX-Y.NYB",  "US Dollar Index"),
    "USDTHB": ("THB=X",     "USD / Thai Baht"),
    "USDJPY": ("JPY=X",     "USD / Japanese Yen"),
    "TLT":    ("TLT",       "iShares 20+ Year Treasury Bond ETF"),
    "IEF":    ("IEF",       "iShares 7-10 Year Treasury Bond ETF"),
    "BTCUSD": ("BTC-USD",   "Bitcoin / USD"),
    "ETHUSD": ("ETH-USD",   "Ethereum / USD"),
    "ESPO":   ("ESPO",      "VanEck Video Gaming & eSports ETF"),
}



def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def to_series(hist):
    """yfinance may return MultiIndex columns even for one ticker -> plain 1-D close Series."""
    if hist is None or len(hist) == 0:
        return None
    close = hist["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna()


_closes = {}


def fetch_close(ticker):
    """Daily closes (up to ~2y). Several fallbacks because some index tickers return few rows."""
    if ticker in _closes:
        return _closes[ticker]
    close = None
    for kw in ({"period": "1y"}, {"period": "2y"}):
        try:
            close = to_series(yf.download(ticker, interval="1d", progress=False, auto_adjust=False, **kw))
        except Exception:
            close = None
        if close is not None and len(close) >= 55:
            break
    if close is None or len(close) < 55:
        try:
            alt = to_series(yf.Ticker(ticker).history(period="2y", interval="1d", auto_adjust=False))
            if alt is not None and (close is None or len(alt) > len(close)):
                close = alt
        except Exception:
            pass
    _closes[ticker] = close
    return close


def classify(price, e20, e50):
    a, b, c = price > e20, price > e50, e20 > e50
    if a and b and c:
        return "STRONG_UP"
    if a and b and not c:
        return "EARLY_UP"
    if (not a) and b and c:
        return "PULLBACK"
    if a and (not b) and (not c):
        return "BOUNCE"
    if (not a) and (not b) and c:
        return "BREAKDOWN"
    if (not a) and (not b) and (not c):
        return "DOWN"
    return "MIXED"


def reading(state, e20p, e50p, from_hi, from_lo, rr):
    parts = [f"ราคาอยู่{'เหนือ' if e20p >= 0 else 'ต่ำกว่า'} EMA20 {abs(e20p):.1f}% และ{'เหนือ' if e50p >= 0 else 'ต่ำกว่า'} EMA50 {abs(e50p):.1f}%"]
    if from_hi <= 2:
        parts.append("ใกล้จุดสูงสุด 52 สัปดาห์")
    elif from_hi >= 30:
        parts.append(f"ห่างจุดสูงสุด 52 สัปดาห์ {from_hi:.0f}%")
    if from_lo <= 3:
        parts.append("ใกล้จุดต่ำสุด 52 สัปดาห์")
    if rr is not None and state in ("STRONG_UP", "EARLY_UP", "PULLBACK"):
        if rr >= 2:
            parts.append(f"ที่ว่างขึ้น/ลง (R:R) {rr:.1f} น่าสนใจ")
        elif rr < 0.5:
            parts.append(f"R:R {rr:.1f} เหลือที่ขึ้นน้อยเทียบกับที่ลง")
    return " | ".join(parts)


def compute_signal(yahoo_ticker, label):
    close = fetch_close(yahoo_ticker)
    if close is None or len(close) == 0:
        return {"ticker": yahoo_ticker, "label": label, "error": "no_data"}
    if len(close) < 55:
        return {"ticker": yahoo_ticker, "label": label, "error": "insufficient_data"}

    price = float(close.iloc[-1])
    e20 = float(ema(close, 20).iloc[-1])
    e50 = float(ema(close, 50).iloc[-1])
    e20p = (price - e20) / e20 * 100
    e50p = (price - e50) / e50 * 100

    year = close.tail(252)
    high_52w, low_52w = float(year.max()), float(year.min())
    up_pct = (high_52w - price) / price * 100
    down_pct = (price - low_52w) / price * 100
    rr = round(up_pct / down_pct, 2) if down_pct > 0 else None
    from_hi = (high_52w - price) / high_52w * 100
    from_lo = (price - low_52w) / low_52w * 100 if low_52w else 0.0

    state = classify(price, e20, e50)
    if price > e20 and price > e50:
        status = "UPTREND"
    elif price < e20 and price < e50:
        status = "DOWNTREND"
    else:
        status = "SIDEWAYS / MIXED"

    prev = float(close.iloc[-2]) if len(close) > 1 else price
    chg1d = (price - prev) / prev * 100 if prev else 0.0
    chg1m = None
    if len(close) > 21 and float(close.iloc[-22]):
        chg1m = round((price / float(close.iloc[-22]) - 1) * 100, 1)

    # risk columns: 3-month realised volatility (annualised), how it compares with this security's own
    # typical level over the window we have (~1y), and the worst peak-to-trough drop in the last year
    vol63 = volx = mdd1y = None
    try:
        lr = (close / close.shift(1)).apply(lambda x: math.log(x) if x and x > 0 else float("nan")).dropna()
        roll = (lr.rolling(63).std() * math.sqrt(252) * 100).dropna()
        if len(roll) >= 1:
            vol63 = round(float(roll.iloc[-1]), 1)
        if len(roll) >= 60 and float(roll.median()) > 0:
            volx = round(float(roll.iloc[-1]) / float(roll.median()), 2)
        mdd1y = round(float((year / year.cummax() - 1).min() * 100), 1)
    except Exception:
        pass

    return {
        "ticker": yahoo_ticker, "label": label,
        "vol63": vol63, "volx": volx, "mdd1y": mdd1y,
        "price": round(price, 4), "chg1d_pct": round(chg1d, 2), "chg1m_pct": chg1m,
        "ema20_pct": round(e20p, 2), "ema50_pct": round(e50p, 2),
        "high_52w": round(high_52w, 4), "low_52w": round(low_52w, 4),
        "up_pct_to_high": round(up_pct, 1), "down_pct_to_low": round(down_pct, 1),
        "from_high_pct": round(from_hi, 1),
        "rr": rr, "status": status,
        "state": state, "state_th": STATES[state][0],
        "reading": reading(state, e20p, e50p, from_hi, from_lo, rr),
    }


def run_group(members):
    out = {}
    for key, (yahoo_ticker, label) in members.items():
        try:
            out[key] = compute_signal(yahoo_ticker, label)
        except Exception as exc:  # noqa: BLE001
            out[key] = {"ticker": yahoo_ticker, "label": label, "error": str(exc)}
    return out


def main():
    groups = {"Watchlist": run_group(TICKERS)}
    for gname, members in perf.GROUPS.items():
        groups[gname] = run_group(members)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "methodology": METHODOLOGY,
        "states": {k: {"label": v[0], "cls": v[1], "meaning": v[2]} for k, v in STATES.items()},
        "groups": groups,
        "signals": groups["Watchlist"],      # backward compatible with the previous page
    }
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    total = sum(len(v) for v in groups.values())
    bad = sum(1 for g in groups.values() for r in g.values() if "error" in r)
    print(f"Wrote {OUT_FILE}: {len(groups)} groups, {total} rows ({bad} errors), {len(_closes)} unique tickers")


if __name__ == "__main__":
    main()
