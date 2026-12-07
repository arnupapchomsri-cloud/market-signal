#!/usr/bin/env python3
"""
Market regime page: risk / stress indicators + our OWN fear-and-greed style index.

NOT the CNN Fear & Greed Index (we do not read CNN). This is a home-made composite of six things that
Yahoo Finance gives for free; each is turned into a 0-100 score by its percentile rank over the last 3 years,
then averaged. 0 = fear, 100 = greed. Thresholds on single indicators are common rules of thumb, not tested.
The composite is also back-tested against what the S&P 500 did next (same method as the other back-tests).
Educational use only, not investment advice.

Writes data/regime.json.
"""

import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

OUT_FILE = "data/regime.json"
HORIZONS = [4, 13, 26]
ZONES = [("EXTREME_FEAR", 0, 25, "กลัวสุดขีด"), ("FEAR", 25, 45, "กลัว"), ("NEUTRAL", 45, 55, "เป็นกลาง"),
         ("GREED", 55, 75, "โลภ"), ("EXTREME_GREED", 75, 100.01, "โลภสุดขีด")]
LOOKBACK = 756          # ~3 trading years for percentile ranks
MIN_HIST = 252

_cache = {}


def close(ticker):
    if ticker in _cache:
        return _cache[ticker]
    s = None
    try:
        h = yf.download(ticker, period="10y", interval="1d", progress=False, auto_adjust=True)
        if h is not None and len(h):
            s = h["Close"]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            s = s.dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None)
            if len(s) < 300:
                s = None
    except Exception:
        s = None
    _cache[ticker] = s
    return s


def ratio(a, b):
    if a is None or b is None:
        return None
    df = pd.concat([a, b], axis=1, join="inner").dropna()
    return (df.iloc[:, 0] / df.iloc[:, 1]) if len(df) > 300 else None


def pct_rank(s):
    """Percentile (0-100) of each value within its trailing window."""
    return s.rolling(LOOKBACK, min_periods=MIN_HIST).apply(lambda w: (w <= w[-1]).mean() * 100, raw=True)


def weekly_pts(s, n=104):
    w = s.resample("W-FRI").last().dropna().tail(n)
    return [[d.strftime("%Y-%m-%d"), round(float(v), 4)] for d, v in w.items()]


def change(s, days, pct):
    if len(s) <= days:
        return None
    a, b = float(s.iloc[-1]), float(s.iloc[-1 - days])
    if pct:
        return round((a / b - 1) * 100, 2) if b else None
    return round(a - b, 2)


def zone_of(v):
    for code, lo, hi, th in ZONES:
        if lo <= v < hi:
            return code, th
    return "NEUTRAL", "เป็นกลาง"


# ---------------------------------------------------------------- indicators
def build_indicators(spx, spy, rsp, ief, hyg, vix, vix3m, tnx, irx, dxy):
    out = []

    def add(id_, label, desc, unit, s, pct_change, status, thresholds=""):
        if s is None or len(s) < 130:
            out.append({"id": id_, "label": label, "desc": desc, "error": "no_data"})
            return
        p3 = float(pct_rank(s).iloc[-1]) if len(s) >= MIN_HIST else None
        st, cls = status(s)
        out.append({"id": id_, "label": label, "desc": desc, "unit": unit, "thresholds": thresholds,
                    "value": round(float(s.iloc[-1]), 3), "asof": s.index[-1].strftime("%Y-%m-%d"),
                    "chg1m": change(s, 21, pct_change), "chg3m": change(s, 63, pct_change),
                    "pct3y": None if p3 is None or math.isnan(p3) else round(p3), "status": st, "cls": cls,
                    "series": weekly_pts(s)})

    def vix_status(s):
        v = float(s.iloc[-1])
        return (("นิ่งมาก", "g2") if v < 15 else ("ปกติ", "g1") if v < 20 else ("เริ่มกังวล", "y1") if v < 30 else ("ตื่นตระหนก", "r1"))

    add("VIX", "VIX (ความผันผวนตลาดหุ้นสหรัฐ)", "ตัวเลขที่ตลาดคาดว่า S&P 500 จะแกว่งในอีก 30 วัน ยิ่งสูงยิ่งกลัว", "จุด", vix, False, vix_status,
        "<15 นิ่งมาก · 15-20 ปกติ · 20-30 เริ่มกังวล · >30 ตื่นตระหนก")

    vr = ratio(vix, vix3m)
    add("VIXTERM", "VIX ÷ VIX3M (โครงสร้างเวลา)", "ถ้ามากกว่า 1 แปลว่าตลาดกลัวระยะสั้นมากกว่าระยะ 3 เดือน (กลับด้าน)", "เท่า", vr, False,
        lambda s: (("กลับด้าน (กลัวระยะสั้น)", "r1") if float(s.iloc[-1]) > 1 else ("ปกติ", "g1")), ">1 = กลับด้าน")

    sp = None
    if tnx is not None and irx is not None:
        df = pd.concat([tnx, irx], axis=1, join="inner").dropna()
        sp = (df.iloc[:, 0] - df.iloc[:, 1]) if len(df) > 300 else None
    add("CURVE", "เส้นอัตราผลตอบแทน 10 ปี − 3 เดือน", "ติดลบ = เส้นกลับด้าน ซึ่งในอดีตมักมาก่อนช่วงเศรษฐกิจชะลอ แต่ช้าและไม่แน่นอน", "จุด % ", sp, False,
        lambda s: (("กลับด้าน", "r1") if float(s.iloc[-1]) < 0 else ("แบน", "y1") if float(s.iloc[-1]) < 0.5 else ("ปกติ (ชัน)", "g1")),
        "<0 กลับด้าน · 0-0.5 แบน · >0.5 ปกติ")

    hi = ratio(hyg, ief)
    add("CREDIT", "HYG ÷ IEF (หุ้นกู้ความเสี่ยงสูงเทียบพันธบัตรรัฐบาล)", "ถ้าลดลงเร็ว แปลว่านักลงทุนเริ่มเลี่ยงความเสี่ยงด้านเครดิต", "เท่า", hi, True,
        lambda s: (("เครดิตตึง", "r1") if (change(s, 63, True) or 0) < -2 else ("ผ่อนคลาย", "g1") if (change(s, 63, True) or 0) > 2 else ("ทรงตัว", "y1")),
        "เปลี่ยน 3 เดือน <−2% ตึง · >+2% ผ่อนคลาย")

    add("DXY", "ดัชนีดอลลาร์ (DXY)", "ดอลลาร์แข็งเร็วมักกดดันตลาดเกิดใหม่และสินค้าโภคภัณฑ์", "จุด", dxy, True,
        lambda s: (("แข็งค่าเร็ว", "o1") if (change(s, 63, True) or 0) > 3 else ("อ่อนค่าเร็ว", "y1") if (change(s, 63, True) or 0) < -3 else ("ทรงตัว", "g1")),
        "เปลี่ยน 3 เดือน >+3% แข็งเร็ว · <−3% อ่อนเร็ว")

    br = ratio(rsp, spy)
    add("BREADTH", "RSP ÷ SPY (หุ้นถ่วงเท่ากันเทียบถ่วงตามมูลค่า)", "ถ้าลดลง แปลว่าตลาดถูกดันโดยหุ้นใหญ่ไม่กี่ตัว (ความกว้างแคบลง)", "เท่า", br, True,
        lambda s: (("แคบลง", "o1") if (change(s, 63, True) or 0) < -3 else ("กว้างขึ้น", "g1") if (change(s, 63, True) or 0) > 3 else ("ทรงตัว", "y1")),
        "เปลี่ยน 3 เดือน <−3% แคบลง · >+3% กว้างขึ้น")
    return out


# ---------------------------------------------------------------- fear & greed composite
def components(spx, spy, rsp, ief, hyg, vix):
    c = {}
    if spx is not None:
        c["mom"] = ("โมเมนตัม: S&P 500 เทียบเส้นเฉลี่ย 125 วัน", spx / spx.rolling(125).mean() - 1, False)
        lo, hi = spx.rolling(252).min(), spx.rolling(252).max()
        c["range"] = ("ตำแหน่งในกรอบ 52 สัปดาห์ของ S&P 500", (spx - lo) / (hi - lo), False)
    if vix is not None:
        c["vix"] = ("ความผันผวน: VIX เทียบค่าเฉลี่ย 50 วัน (กลับด้าน)", vix / vix.rolling(50).mean() - 1, True)
    r = ratio(hyg, ief)
    if r is not None:
        c["junk"] = ("ความต้องการหุ้นกู้เสี่ยงสูง: HYG÷IEF เทียบเส้นเฉลี่ย 50 วัน", r / r.rolling(50).mean() - 1, False)
    if spy is not None and ief is not None:
        df = pd.concat([spy, ief], axis=1, join="inner").dropna()
        c["haven"] = ("หุ้นเทียบพันธบัตร: ผลตอบแทน 20 วันของ SPY − IEF", df.iloc[:, 0].pct_change(20) - df.iloc[:, 1].pct_change(20), False)
    b = ratio(rsp, spy)
    if b is not None:
        c["breadth"] = ("ความกว้างตลาด: RSP÷SPY เทียบเส้นเฉลี่ย 50 วัน", b / b.rolling(50).mean() - 1, False)
    return c


def fear_greed(spx, spy, rsp, ief, hyg, vix):
    comps = components(spx, spy, rsp, ief, hyg, vix)
    if len(comps) < 5 or spx is None:
        return None
    idx = spx.index
    scores = {}
    for k, (label, raw, invert) in comps.items():
        s = pct_rank(raw.reindex(idx).ffill())
        scores[k] = (100 - s) if invert else s
    sc = pd.DataFrame(scores)
    fg = sc.mean(axis=1, skipna=True)
    fg[sc.notna().sum(axis=1) < 5] = np.nan
    fg = fg.dropna()
    if len(fg) < 200:
        return None
    v = float(fg.iloc[-1])
    code, th = zone_of(v)
    last_sc = sc.iloc[-1]
    comp_out = []
    for k, (label, raw, invert) in comps.items():
        x = last_sc.get(k)
        comp_out.append({"id": k, "label": label, "score": None if pd.isna(x) else round(float(x)),
                         "raw": round(float(raw.dropna().iloc[-1]), 4)})
    weekly = fg.resample("W-FRI").last().dropna()
    # back-test: S&P 500 forward return after each zone (weekly observations)
    wspx = spx.resample("W-FRI").last().dropna()
    zone_s = weekly.map(lambda x: zone_of(x)[0])
    bt = {"n_weeks": int(len(weekly)), "from": weekly.index[0].strftime("%Y-%m-%d"), "baseline": {}, "zones": {}}
    for h in HORIZONS:
        fwd = (wspx.shift(-h) / wspx - 1).reindex(weekly.index) * 100
        d = pd.DataFrame({"z": zone_s, "r": fwd}).dropna()
        if len(d) < 30:
            continue
        base = float(d["r"].mean())
        bt["baseline"][str(h)] = {"n": int(len(d)), "ret": round(base, 2), "up": round(float((d["r"] > 0).mean() * 100), 1)}
        for code_, _, _, _ in ZONES:
            v_ = d.loc[d["z"] == code_, "r"]
            cell = {"n": int(len(v_))}
            if len(v_) >= 15:
                sd = float(v_.std())
                n_eff = max(len(v_) / h, 2)
                cell.update(ret=round(float(v_.mean()), 2), up=round(float((v_ > 0).mean() * 100), 1),
                            diff=round(float(v_.mean()) - base, 2),
                            t=round((float(v_.mean()) - base) / (sd / math.sqrt(n_eff)), 2) if sd > 0 else 0.0)
            bt["zones"].setdefault(code_, {})[str(h)] = cell
    prev_w = float(weekly.iloc[-2]) if len(weekly) > 1 else None
    prev_m = float(fg.iloc[-22]) if len(fg) > 22 else None
    return {"value": round(v), "zone": code, "zone_th": th, "asof": fg.index[-1].strftime("%Y-%m-%d"),
            "prev_week": None if prev_w is None else round(prev_w), "prev_month": None if prev_m is None else round(prev_m),
            "components": comp_out, "series": [[d.strftime("%Y-%m-%d"), round(float(x), 1)] for d, x in weekly.tail(260).items()],
            "zones": [{"code": c, "lo": lo, "hi": min(hi, 100), "th": th_} for c, lo, hi, th_ in ZONES], "backtest": bt}


def main():
    t = {k: close(v) for k, v in dict(spx="^GSPC", spy="SPY", rsp="RSP", ief="IEF", hyg="HYG", vix="^VIX",
                                       vix3m="^VIX3M", tnx="^TNX", irx="^IRX", dxy="DX-Y.NYB").items()}
    missing = [k for k, v in t.items() if v is None]
    inds = build_indicators(t["spx"], t["spy"], t["rsp"], t["ief"], t["hyg"], t["vix"], t["vix3m"], t["tnx"], t["irx"], t["dxy"])
    fg = fear_greed(t["spx"], t["spy"], t["rsp"], t["ief"], t["hyg"], t["vix"])
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "missing": missing,
        "note": ("ดัชนี 'กลัว-โลภ' นี้เราคำนวณเองจาก 6 ตัวบ่งชี้ฟรีของ Yahoo Finance (ไม่ใช่ CNN Fear & Greed Index) "
                 "แต่ละตัวถูกแปลงเป็นคะแนน 0-100 ตามอันดับเปอร์เซ็นไทล์ใน 3 ปีย้อนหลัง แล้วเฉลี่ย 0 = กลัว, 100 = โลภ "
                 "เกณฑ์สีของแต่ละตัวบ่งชี้เป็นกฎทั่วไปที่ไม่ได้ผ่านการทดสอบ ใช้บอกสภาพตลาด ไม่ใช่สัญญาณซื้อขาย "
                 "ผล backtest ใช้ข้อมูลน้อย (ประมาณ 7 ปี) และสัปดาห์ซ้อนทับกัน จึงเชื่อถือได้จำกัด"),
        "fg": fg, "indicators": inds,
    }
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"Wrote {OUT_FILE}: fg={'ok' if fg else 'MISSING'} ({fg['value'] if fg else '-'}), "
          f"{sum(1 for i in inds if 'error' not in i)}/{len(inds)} indicators, missing tickers: {missing or 'none'}")


if __name__ == "__main__":
    main()
