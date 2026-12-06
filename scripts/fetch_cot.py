#!/usr/bin/env python3
"""
COT (Commitments of Traders) -> data/cot.json for the hub's COT tab.

Rules, labels and Thai analysis text are taken unchanged from the user's own cot_charts.py
(no matplotlib / PDF / Excel here). Data: CFTC public reporting API + Yahoo Finance.
The label is a description of positioning by fixed rules, NOT a forecast
(the user's own back-tests found it does not predict price reliably).
"""
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

BASE = "https://publicreporting.cftc.gov/resource/"
DATASETS = {
    "legacy": BASE + "6dca-aqww.json",   # Legacy - Futures Only
    "disagg": BASE + "72hh-3qpy.json",   # Disaggregated - Futures Only
    "tff":    BASE + "gpe5-46if.json",   # Traders in Financial Futures - Futures Only
}

# key: (ชื่อที่แสดง, CFTC contract market code, Yahoo ticker, รายงานสำหรับเส้นที่ 4)
MARKETS = {
    # โลหะ
    "GOLD":     ("Gold",                 "088691", "GC=F",     "disagg"),
    "SILVER":   ("Silver",               "084691", "SI=F",     "disagg"),
    "COPPER":   ("Copper",               "085692", "HG=F",     "disagg"),
    "PLATINUM": ("Platinum",             "076651", "PL=F",     "disagg"),
    # พลังงาน
    "WTI":      ("Crude Oil WTI",        "067651", "CL=F",     "disagg"),
    "NATGAS":   ("Natural Gas",          "023651", "NG=F",     "disagg"),
    # ดัชนีหุ้น
    "SPX":      ("S&P 500 E-mini",       "13874A", "ES=F",     "tff"),
    "NDX":      ("Nasdaq 100 E-mini",    "209742", "NQ=F",     "tff"),
    "DOW":      ("Dow Jones E-mini",     "124603", "YM=F",     "tff"),
    "RUT":      ("Russell 2000 E-mini",  "239742", "RTY=F",    "tff"),
    "VIX":      ("VIX",                  "1170E1", "^VIX",     "tff"),
    # คริปโต
    "BTC":      ("Bitcoin (CME)",        "133741", "BTC=F",    "tff"),
    "ETH":      ("Ethereum (CME)",       "146021", "ETH=F",    "tff"),
    # พันธบัตร
    "ZB":       ("Treasury Bond 30Y",    "020601", "ZB=F",     "tff"),
    "ZN":       ("10-Year Note",         "043602", "ZN=F",     "tff"),
    "ZF":       ("5-Year Note",          "044601", "ZF=F",     "tff"),
    "ZT":       ("2-Year Note",          "042601", "ZT=F",     "tff"),
    # สกุลเงิน
    "EUR":      ("Euro FX",              "099741", "6E=F",     "tff"),
    "JPY":      ("Japanese Yen",         "097741", "6J=F",     "tff"),
    "GBP":      ("British Pound",        "096742", "6B=F",     "tff"),
    "AUD":      ("Australian Dollar",    "232741", "6A=F",     "tff"),
    "DXY":      ("US Dollar Index",      "098662", "DX-Y.NYB", "tff"),
}
BASIS = {"ZB", "ZN", "ZF", "ZT", "BTC", "ETH"}   # สถานะกองทุนปนด้วย basis trade
EQUITY = {"SPX", "NDX", "DOW", "RUT"}

FUND_LABEL = {"disagg": "Managed Money", "tff": "Leveraged Funds"}
# ชื่อคอลัมน์ (long, short) ที่เป็นไปได้ในแต่ละ dataset (เผื่อ CFTC ตั้งชื่อต่างกันเล็กน้อย)
FUND_COLS = {
    "disagg": (["m_money_positions_long_all", "m_money_positions_long"],
               ["m_money_positions_short_all", "m_money_positions_short"]),
    "tff":    (["lev_money_positions_long_all", "lev_money_positions_long"],
               ["lev_money_positions_short_all", "lev_money_positions_short"]),
}
LEGACY_COLS = {
    "comm":  ("comm_positions_long_all", "comm_positions_short_all"),
    "large": ("noncomm_positions_long_all", "noncomm_positions_short_all"),
    "small": ("nonrept_positions_long_all", "nonrept_positions_short_all"),
}
OI_COLS = ["open_interest_all"]
COLORS = {"comm": "#8b0000", "large": "#008000", "small": "#0000ff", "fund": "#ff8c00"}
GROUPS = ("comm", "large", "small", "fund")
GROUP_LABEL = {
    "comm": "Commercial",
    "large": "Large Speculator (Non-commercial)",
    "small": "Small Speculator (Non-reportable)",
    "fund": "Managed Money / Leveraged Funds",
}
W3, W5 = 156, 260  # สัปดาห์


# =============================================================== ดึงข้อมูล
def fetch_raw(url, codes, start):
    in_list = ",".join(f"'{c}'" for c in codes)
    params = {
        "$where": (f"cftc_contract_market_code in ({in_list}) "
                   f"AND report_date_as_yyyy_mm_dd >= '{start}T00:00:00'"),
        "$order": "report_date_as_yyyy_mm_dd",
        "$limit": 50000,
    }
    r = requests.get(url, params=params, timeout=90)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"])
    df["code"] = df["cftc_contract_market_code"]
    return df


def pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def num(df, col):
    return pd.to_numeric(df[col], errors="coerce")


def build_legacy(df):
    out = df[["date", "code"]].copy()
    for key, (lc, sc) in LEGACY_COLS.items():
        out[key] = num(df, lc) - num(df, sc)
    oi_col = pick(df, OI_COLS)
    out["oi"] = num(df, oi_col) if oi_col else np.nan
    return out


def build_fund(df, kind):
    lc = pick(df, FUND_COLS[kind][0])
    sc = pick(df, FUND_COLS[kind][1])
    if lc is None or sc is None:
        return None
    out = df[["date", "code"]].copy()
    out["fund"] = num(df, lc) - num(df, sc)
    return out


def fetch_price(ticker, start):
    import yfinance as yf
    df = yf.download(ticker, start=start, interval="1wk",
                     auto_adjust=False, progress=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    return df["Close"].dropna()


# =============================================================== ตัวชี้วัด
def cot_index(s, weeks):
    s = s.dropna()
    if len(s) < 20:
        return np.nan
    w = s.tail(weeks)
    lo, hi = w.min(), w.max()
    return np.nan if hi == lo else float((s.iloc[-1] - lo) / (hi - lo) * 100)


def pct_change(s, weeks):
    s = s.dropna()
    if len(s) <= weeks or s.iloc[-1 - weeks] == 0:
        return np.nan
    return float((s.iloc[-1] / s.iloc[-1 - weeks] - 1) * 100)


def price_stats(price):
    p = price.dropna()
    last = float(p.iloc[-1])
    chg13 = pct_change(p, 13)
    chg4 = pct_change(p, 4)
    hi52 = float(p.tail(52).max())
    from_hi = (last / hi52 - 1) * 100
    return last, chg13, chg4, from_hi


def trend_label(chg13):
    if pd.isna(chg13):
        return "n/a"
    if chg13 > 5:
        return "UP"
    if chg13 < -5:
        return "DOWN"
    return "SIDEWAYS"


def oi_price_read(price_chg4, oi_chg4):
    """อ่านราคา + OI ย้อนหลัง 4 สัปดาห์ร่วมกัน (โดยประมาณ)"""
    if pd.isna(price_chg4) or pd.isna(oi_chg4):
        return ""
    if abs(price_chg4) < 1 or abs(oi_chg4) < 1:
        return "neutral (small move)"
    if price_chg4 > 0 and oi_chg4 > 0:
        return "new buying (uptrend strengthening)"
    if price_chg4 > 0 and oi_chg4 < 0:
        return "short covering (weaker rally)"
    if price_chg4 < 0 and oi_chg4 > 0:
        return "new selling (downtrend strengthening)"
    return "long liquidation (weaker decline)"


def flag_text(idx, net):
    if pd.isna(idx) or pd.isna(net):
        return ""
    side = "long" if net > 0 else "short"
    if idx >= 90:
        return f"TOP 10% (net {side})"
    if idx <= 10:
        return f"BOTTOM 10% (net {side})"
    return ""


def summary_row(name, kind, cot, price):
    last = cot.iloc[-1]
    prev = cot.iloc[-2] if len(cot) > 1 else last
    px, chg13, chg4, from_hi = price_stats(price)
    oi_chg4 = pct_change(cot["oi"], 4)
    oi_chg1 = pct_change(cot["oi"], 1)

    row = {
        "market": name, "cot_date": last["date"].date(),
        "price": round(px, 4),
        "price_trend_13w": trend_label(chg13),
        "price_chg_13w_pct": None if pd.isna(chg13) else round(chg13, 1),
        "pct_from_52w_high": round(from_hi, 1),
        "open_interest": None if pd.isna(last["oi"]) else int(last["oi"]),
        "oi_chg_1w_pct": None if pd.isna(oi_chg1) else round(oi_chg1, 1),
        "oi_chg_4w_pct": None if pd.isna(oi_chg4) else round(oi_chg4, 1),
        "oi_idx3y": None if pd.isna(cot_index(cot["oi"], W3)) else round(cot_index(cot["oi"], W3)),
        "oi_price_read": oi_price_read(chg4, oi_chg4),
        "fund_type": FUND_LABEL[kind],
    }
    for g in GROUPS:
        net = last[g]
        chg = net - prev[g] if pd.notna(net) and pd.notna(prev[g]) else np.nan
        row[f"{g}_net"] = None if pd.isna(net) else int(net)
        row[f"{g}_chg_1w"] = None if pd.isna(chg) else int(chg)
        row[f"{g}_pct_oi"] = (None if pd.isna(net) or not last["oi"] or pd.isna(last["oi"])
                              else round(net / last["oi"] * 100, 1))
        i3, i5 = cot_index(cot[g], W3), cot_index(cot[g], W5)
        row[f"{g}_idx3y"] = None if pd.isna(i3) else round(i3)
        row[f"{g}_idx5y"] = None if pd.isna(i5) else round(i5)
    row["fund_flag"] = flag_text(cot_index(cot["fund"], W3), last["fund"])
    row["comm_flag"] = flag_text(cot_index(cot["comm"], W3), last["comm"])
    return row


OI_READ_TH = {
    "new buying": "เงินใหม่เข้ามาซื้อ แนวโน้มขึ้นแข็งแรงขึ้น",
    "short covering": "ราคาขึ้นจากการปิด short ไม่มีเงินใหม่ตาม แรงขึ้นอ่อนกว่าที่เห็น",
    "new selling": "มีการเปิดสถานะขายใหม่ แนวโน้มลงแข็งแรงขึ้น",
    "long liquidation": "ราคาลงจากการเทขาย long เดิม ไม่ใช่ short ใหม่ แรงลงอ่อนลง",
    "neutral": "ราคาหรือ OI ขยับน้อย อ่านสัญญาณไม่ชัด",
}
OI_READ_SHORT = {"new buying": "เงินใหม่ซื้อ", "short covering": "ปิด short",
                 "new selling": "เงินใหม่ขาย", "long liquidation": "เท long",
                 "neutral": "อ่านไม่ชัด"}
TREND_TH = {"UP": "ขาขึ้น", "DOWN": "ขาลง", "SIDEWAYS": "แกว่งในกรอบ", "n/a": "ไม่มีข้อมูล"}
TILT_SHORT = {"UP": "ขึ้น", "WATCH_UP": "เฝ้าดู (เอนขึ้น)", "DOWN": "ลง",
              "WATCH_DOWN": "เฝ้าดู (เอนลง)", "CAUTION": "ระวัง",
              "CONFLICT": "สัญญาณขัดกัน", "UNRELIABLE": "ตีความไม่ได้", "NEUTRAL": "กลาง"}
TILT_COLOR = {"UP": "#c6efce", "WATCH_UP": "#ffeb9c", "DOWN": "#ffc7ce",
              "WATCH_DOWN": "#ffeb9c", "CAUTION": "#fce4d6", "CONFLICT": "#d9d9d9",
              "UNRELIABLE": "#d9d9d9", "NEUTRAL": "#ffffff"}


def read_code(s):
    for k in OI_READ_TH:
        if s and s.startswith(k):
            return k
    return None


# =============================================================== วิเคราะห์ตามกฎ
def g(row, k):
    v = row.get(k)
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def sp(x, nd=0):
    """ตัวเลขมีเครื่องหมาย + / - ไม่ให้เกิด -0"""
    if x is None or pd.isna(x):
        return "n/a"
    v = round(float(x), nd)
    if v == 0:
        v = 0.0
    return f"{v:+.{nd}f}"


def si(x):
    """จำนวนเต็มมีเครื่องหมายและจุลภาค"""
    return "n/a" if x is None or pd.isna(x) else f"{int(x):+,}"


def fmt_px(x):
    if x >= 1000:
        return f"{x:,.0f}"
    if x >= 10:
        return f"{x:,.2f}"
    if x >= 2:
        return f"{x:,.3f}"
    if x >= 0.1:
        return f"{x:,.4f}"
    return f"{x:.5f}"


def confirm_score(row):
    """คะแนนยืนยันฝั่งขึ้น: + = ราคา/กองทุน/OI ไปทางขึ้น  - = ไปทางลง"""
    s, parts = 0, []
    tr = row.get("price_trend_13w")
    if tr == "UP":
        s += 1
        parts.append("ราคาเป็นขาขึ้น")
    elif tr == "DOWN":
        s -= 1
        parts.append("ราคายังเป็นขาลง")
    fc = g(row, "fund_chg_1w")
    if fc is None:
        fc = g(row, "large_chg_1w")
    if fc is not None:
        if fc > 0:
            s += 1
            parts.append("กองทุนเพิ่ม net ในสัปดาห์ล่าสุด")
        elif fc < 0:
            s -= 1
            parts.append("กองทุนยังลด net ในสัปดาห์ล่าสุด")
    rc = read_code(row.get("oi_price_read", ""))
    if rc in ("new buying", "short covering"):
        s += 1
        parts.append("OI+ราคาบอกว่ามีแรงซื้อหรือปิด short")
    elif rc == "new selling":
        s -= 1
        parts.append("OI+ราคาบอกว่ามีขายใหม่")
    return s, parts


def assess(key, row):
    fund, large = g(row, "fund_idx3y"), g(row, "large_idx3y")
    comm, small = g(row, "comm_idx3y"), g(row, "small_idx3y")
    out = {"code": "NEUTRAL", "score": 0, "parts": []}
    if key in BASIS:
        out["code"] = "UNRELIABLE"
        return out
    if fund is not None and large is not None and abs(fund - large) >= 50:
        out["code"] = "CONFLICT"
        return out
    spec = [v for v in (fund, large) if v is not None]
    setup = 0
    if spec and comm is not None:
        if min(spec) <= 15 and comm >= 90:
            setup = 1
        elif max(spec) >= 85 and comm <= 10:
            setup = -1
    if setup:
        s, parts = confirm_score(row)
        s *= setup
        out["score"], out["parts"] = s, parts
        if setup == 1:
            out["code"] = "UP" if s >= 0 else "WATCH_UP"
        else:
            out["code"] = "DOWN" if s >= 0 else "WATCH_DOWN"
        return out
    if small is not None and small >= 90:
        out["code"] = "CAUTION"
    return out


def tilt_label(t, row):
    code = t["code"]
    fund_name = row.get("fund_type", "กองทุน")
    if code == "UP":
        return "ขึ้น — เก็งกำไรถือสถานะต่ำสุดในรอบ 3 ปี ส่วน Commercial ถือสูงสุด (ราคา/กองทุน/OI เริ่มสอดคล้อง)"
    if code == "WATCH_UP":
        return "เฝ้าดู (เอนขึ้น) — สถานะแบบเดียวกับ 'ขึ้น' แต่ราคา/กองทุน/OI ยังไม่สอดคล้อง"
    if code == "DOWN":
        return "ลง — เก็งกำไรถือสถานะสูงสุดในรอบ 3 ปี ส่วน Commercial ถือต่ำสุด (ราคา/กองทุน/OI เริ่มสอดคล้อง)"
    if code == "WATCH_DOWN":
        return "เฝ้าดู (เอนลง) — สถานะแบบเดียวกับ 'ลง' แต่ราคา/กองทุน/OI ยังไม่สอดคล้อง"
    if code == "CAUTION":
        return "ระวัง — รายย่อยถือสถานะหนาแน่นสุดโต่ง (ใกล้สูงสุดของ 3 ปี)"
    if code == "CONFLICT":
        return f"สัญญาณขัดกัน — Non-commercial กับ {fund_name} อยู่คนละฝั่ง"
    if code == "UNRELIABLE":
        return "ตีความไม่ได้ — สถานะกองทุนปนด้วย basis trade (ป้องกันความเสี่ยงคู่กับ cash/spot/ETF)"
    return "กลาง — ไม่มีกลุ่มไหนสุดโต่งพร้อมกันจนเข้าเงื่อนไข"


CAVEAT = ("หมายเหตุ: ป้ายนี้บอกสถานะ COT ตามกฎ ไม่ใช่คำทำนาย ผล backtest ย้อนหลัง (16 ตลาด ปี 2009-2026) "
          "ไม่พบว่าป้ายนี้ทำนายราคาได้อย่างเชื่อถือได้ ใช้เป็นบริบทประกอบเท่านั้น (รายละเอียดในหน้าคู่มือ หัวข้อ 10)")


def _plain_pos(name, idx, net):
    if idx is None or net is None:
        return None
    if idx >= 90:
        return f"{name} ถือ long เยอะที่สุดในรอบ 3 ปี" if net > 0 else \
               f"{name} ถือ short น้อยที่สุดในรอบ 3 ปี (ยังเป็น net short)"
    if idx <= 10:
        return f"{name} ถือ short เยอะที่สุดในรอบ 3 ปี" if net < 0 else \
               f"{name} ถือ long น้อยที่สุดในรอบ 3 ปี (ยังเป็น net long)"
    return None


def situation_sentence(key, kind, row, code):
    """ประโยคเดียวภาษาง่ายๆ: ใครถืออะไร สุดโต่งแค่ไหน และราคาเป็นอย่างไร"""
    fund_name = f"กองทุน ({row.get('fund_type', '')})"
    if code == "CONFLICT":
        txt = (f"กลุ่มเก็งกำไรสองกลุ่มถือสถานะตรงข้ามกันเอง (Non-commercial idx {g(row, 'large_idx3y')} "
               f"เทียบกับกองทุน idx {g(row, 'fund_idx3y')}) อ่านภาพรวมไม่ได้")
    else:
        parts = []
        for grp, name in (("fund", fund_name), ("comm", "ผู้ใช้จริง (Commercial)"), ("small", "รายย่อย"),
                          ("large", "กลุ่มเก็งกำไรรายใหญ่ (Non-commercial)")):
            if grp == "large" and parts and parts[0].startswith("กองทุน"):
                continue          # ซ้ำกับกองทุน (สองกลุ่มนี้เป็นภาพสะท้อนของกัน)
            ps = _plain_pos(name, g(row, f"{grp}_idx3y"), g(row, f"{grp}_net"))
            if ps:
                parts.append(ps)
        txt = " | ".join(parts[:3]) if parts else "ไม่มีกลุ่มไหนถือสุดโต่ง"
    chg13 = g(row, "price_chg_13w_pct")
    if chg13 is not None:
        txt += f" | ราคา {sp(chg13)}% ใน 13 สัปดาห์"
    if code == "UNRELIABLE":
        txt += " | (กองทุนส่วนใหญ่ป้องกันความเสี่ยงคู่กับ cash/spot/ETF ไม่ใช่เดิมพันทิศทาง)"
    return txt


def _hi(net):
    return "long มากที่สุด" if net and net > 0 else "short น้อยที่สุด (ปิด short ไปมาก)"


def _lo(net):
    return "short มากที่สุด" if net and net < 0 else "long น้อยที่สุด"


def comm_desc(i3, net, tff):
    if i3 is None:
        return "ข้อมูลไม่พอคำนวณ index"
    if i3 >= 90:
        s = f"net สูงสุดในรอบ 3 ปี ({_hi(net)}) ตามตำราฝั่งผู้ใช้จริงที่ซื้อสุดโต่งมักสอดคล้องกับช่วงราคาต่ำ แต่ไม่การันตี"
    elif i3 >= 70:
        s = "ค่อนไปทาง long เมื่อเทียบกับ 3 ปีที่ผ่านมา"
    elif i3 <= 10:
        s = f"net ต่ำสุดในรอบ 3 ปี ({_lo(net)}) ตามตำรามักสอดคล้องกับช่วงราคาสูง แต่ไม่การันตี"
    elif i3 <= 30:
        s = "ค่อนไปทาง short เมื่อเทียบกับ 3 ปีที่ผ่านมา"
    else:
        s = "อยู่กลางช่วง ไม่สุดโต่ง"
    if tff:
        s += " (ในตลาดการเงิน Commercial ไม่ใช่ผู้ป้องกันความเสี่ยงล้วน ตีความรอง)"
    return s


def spec_desc(i3, net):
    if i3 is None:
        return "ข้อมูลไม่พอคำนวณ index"
    if i3 >= 90:
        return (f"net สูงสุดในรอบ 3 ปี ({_hi(net)}) กลุ่มเก็งกำไรแออัดฝั่งซื้อ "
                "เสี่ยงแรงขายถ้าราคาไม่ไปต่อ")
    if i3 >= 70:
        return "ค่อนไปทางซื้อ ยังไม่สุดโต่ง"
    if i3 <= 10:
        return (f"net ต่ำสุดในรอบ 3 ปี ({_lo(net)}) เก็งกำไรอยู่ฝั่งขายเต็มที่ "
                "ถ้าราคาไม่ลงต่อ อาจเกิดแรงปิด short")
    if i3 <= 30:
        return "ค่อนไปทางขาย ยังไม่สุดโต่ง"
    return "อยู่กลางช่วง ไม่สุดโต่ง"


def analysis_items(key, kind, row, t):
    """คืน list ของ (kind, text) kind: h=หัวข้อ b=บูลเล็ต s=สรุป"""
    items = [("h", "วิเคราะห์หน้านี้ (สร้างอัตโนมัติจากตัวเลขในกราฟ)"),
             ("b", "สถานการณ์ตอนนี้: " + situation_sentence(key, kind, row, t["code"]))]
    tff = kind == "tff"

    # ราคา
    px = row["price"]
    chg13, from_hi = g(row, "price_chg_13w_pct"), g(row, "pct_from_52w_high")
    txt = f"ราคา: {fmt_px(px)} {TREND_TH.get(row['price_trend_13w'], '')}"
    if chg13 is not None:
        txt += f" ({sp(chg13)}% ใน 13 สัปดาห์, ห่างจากจุดสูงสุด 52 สัปดาห์ {round(from_hi)}%)"
    if from_hi is not None and from_hi >= -0.5:
        txt += " ราคาอยู่ที่จุดสูงสุด 52 สัปดาห์"
    items.append(("b", txt))

    # Commercial
    n, p = g(row, "comm_net"), g(row, "comm_pct_oi")
    i3, i5 = g(row, "comm_idx3y"), g(row, "comm_idx5y")
    if n is not None:
        items.append(("b", f"Commercial: net {n:,} สัญญา ({sp(p)}% ของ OI) COT Index {i3}/{i5} — "
                           + comm_desc(i3, n, tff)))

    # Large
    n, p = g(row, "large_net"), g(row, "large_pct_oi")
    c = g(row, "large_chg_1w")
    i3, i5 = g(row, "large_idx3y"), g(row, "large_idx5y")
    if n is not None:
        items.append(("b", f"Large Speculator (Non-commercial): net {n:,} ({sp(p)}% ของ OI) "
                           f"เปลี่ยน {si(c)} ใน 1 สัปดาห์ COT Index {i3}/{i5} — " + spec_desc(i3, n)))

    # Fund
    n, p = g(row, "fund_net"), g(row, "fund_pct_oi")
    c = g(row, "fund_chg_1w")
    i3, i5 = g(row, "fund_idx3y"), g(row, "fund_idx5y")
    fname = row["fund_type"]
    if n is None:
        items.append(("b", f"{fname}: ไม่มีข้อมูล (ดึงจาก {'Disaggregated' if kind == 'disagg' else 'TFF'} report ไม่ได้ในรอบนี้)"))
    else:
        s = (f"{fname}: net {n:,} ({sp(p)}% ของ OI) เปลี่ยน {si(c)} ใน 1 สัปดาห์ "
             f"COT Index {i3}/{i5} — " + spec_desc(i3, n))
        if key in BASIS:
            s += (" แต่ตลาดนี้ส่วนใหญ่เป็น basis trade (short ฟิวเจอร์สคู่กับถือ cash/spot/ETF) "
                  "จึงไม่ใช่มุมมองทิศทางตรงๆ")
        elif key in EQUITY:
            s += " (Leveraged Funds ในดัชนีหุ้นมี hedge/basis ปนอยู่ ตีความรอง)"
        items.append(("b", s))

    # Small
    n, p = g(row, "small_net"), g(row, "small_pct_oi")
    i3, i5 = g(row, "small_idx3y"), g(row, "small_idx5y")
    if n is not None:
        s = f"Small Speculator (รายย่อย): net {n:,} COT Index {i3}/{i5}"
        if i3 is not None and i3 >= 85:
            s += (" — รายย่อยแออัดฝั่ง long มาก มักเป็นสัญญาณเตือนแบบสวนฝูงชน"
                  if n > 0 else " — รายย่อยแออัดฝั่ง short มาก มักเป็นสัญญาณเตือนแบบสวนฝูงชน")
        elif i3 is not None and i3 <= 15:
            s += " — รายย่อยเกือบไม่เหลือสถานะ"
        else:
            s += " — ไม่สุดโต่ง"
        items.append(("b", s))

    # OI
    oi = g(row, "open_interest")
    if oi is not None:
        oi4, oi_i = g(row, "oi_chg_4w_pct"), g(row, "oi_idx3y")
        rc = read_code(row.get("oi_price_read", ""))
        s = f"Open Interest: {oi:,} สัญญา"
        if oi4 is not None:
            s += f" ({sp(oi4, 1)}% ใน 4 สัปดาห์, idx 3 ปี {oi_i})"
        if rc:
            s += " — " + OI_READ_TH[rc]
        if oi_i is not None and oi_i >= 90:
            s += " OI สูงสุดในรอบ 3 ปี ตลาดคึกคักหรือแออัด"
        elif oi_i is not None and oi_i <= 10:
            s += " OI ต่ำสุดในรอบ 3 ปี ตลาดเบาบาง"
        if oi4 is not None and abs(oi4) >= 25:
            s += " (OI เปลี่ยนมากผิดปกติ ควรตรวจสอบกราฟและช่วงเปลี่ยนสัญญาก่อนเชื่อตัวเลข)"
        items.append(("b", s))

    # สรุป
    code = t["code"]
    parts = "; ".join(t["parts"])
    base = "สรุป: " + tilt_label(t, row)
    if code in ("UP", "WATCH_UP", "DOWN", "WATCH_DOWN"):
        s = base + f" | หลักฐานประกอบ: {parts} (คะแนนยืนยัน {t['score']:+d})"
    elif code == "CONFLICT":
        s = base + f" (Non-commercial idx {g(row, 'large_idx3y')} เทียบกับ {row['fund_type']} idx {g(row, 'fund_idx3y')})"
    else:
        s = base
    items.append(("s", s))
    items.append(("p", CAVEAT))
    return items


def highlight_items(sdf):
    def names(codes):
        sel = sdf[sdf["tilt_code"].isin(codes)]["market"].tolist()
        return ", ".join(sel)

    items = [("h", "ไฮไลต์สัปดาห์นี้")]
    for codes, label in ((["UP"], "เอนไปทางขึ้น (ราคา/กองทุน/OI เริ่มยืนยัน)"),
                         (["WATCH_UP"], "เฝ้าดู — สถานะเอนไปทางขึ้น แต่ยังสวนทาง"),
                         (["DOWN"], "เอนไปทางลง (เริ่มยืนยัน)"),
                         (["WATCH_DOWN"], "เฝ้าดู — สถานะเอนไปทางลง แต่ยังสวนทาง"),
                         (["CAUTION"], "ระวัง — รายย่อยแออัด"),
                         (["CONFLICT"], "สัญญาณขัดกัน (อย่าใช้ COT ตัดสิน)"),
                         (["UNRELIABLE"], "ตีความไม่ได้ (basis trade)")):
        n = names(codes)
        if n:
            items.append(("b", f"{label}: {n}"))
    flags = []
    for _, r in sdf.iterrows():
        for col, who in (("fund_flag", r.get("fund_type", "กองทุน")), ("comm_flag", "Commercial")):
            v = r.get(col)
            if isinstance(v, str) and v:
                flags.append(f"{r['market']} ({who}: {v})")
    if flags:
        items.append(("b", "กลุ่มที่สุดโต่ง (COT Index 3 ปี): " + ", ".join(flags)))
    hi = sdf[pd.to_numeric(sdf["pct_from_52w_high"], errors="coerce") >= -0.5]["market"].tolist()
    if hi:
        items.append(("b", "ราคาอยู่ที่จุดสูงสุด 52 สัปดาห์: " + ", ".join(hi)))
    an = sdf[pd.to_numeric(sdf["oi_chg_4w_pct"], errors="coerce").abs() >= 25]["market"].tolist()
    if an:
        items.append(("b", "OI เปลี่ยนมากผิดปกติ (ควรตรวจสอบ): " + ", ".join(an)))
    items.append(("p", "ป้ายทั้งหมดสร้างอัตโนมัติตามกฎในหน้าคู่มือ หัวข้อ 9 บอกสถานะ COT ไม่ใช่คำทำนาย (ผล backtest ดูหัวข้อ 10) และไม่ใช่คำแนะนำการลงทุน"))
    return items


GUIDE_SECTIONS = [
    ("1) COT คืออะไร", [
        ("p", "COT (Commitments of Traders) คือรายงานรายสัปดาห์ของ CFTC (หน่วยงานกำกับตลาดฟิวเจอร์สสหรัฐฯ) "
              "บอกว่าใครถือสถานะ long และ short ในตลาดฟิวเจอร์สเท่าไร ข้อมูลอ้างอิงวันอังคาร เผยแพร่วันศุกร์ "
              "จึงช้าประมาณ 3 วัน (ตรงกับเช้าวันเสาร์ตามเวลาไทย)"),
        ("p", "รายงานฉบับนี้ใช้ Legacy Report (Futures Only) เป็นหลัก แล้วเพิ่มเส้นกองทุนจาก Disaggregated Report "
              "(สินค้าโภคภัณฑ์) และ TFF Report (ตลาดการเงินและคริปโต)"),
    ]),
    ("2) โครงของกราฟแต่ละหน้า", [
        ("b", "แผงบน = ราคาปิดรายสัปดาห์ (ฟิวเจอร์สต่อเนื่องจาก Yahoo Finance)"),
        ("b", "แผงกลาง = net position ของแต่ละกลุ่มนักลงทุน หน่วยพันสัญญา (มีป้ายตัวเลขล่าสุดที่ปลายเส้น)"),
        ("b", "แผงล่าง = Open Interest (OI) ของทั้งตลาด"),
        ("b", "กล่องมุมล่างซ้ายของแต่ละหน้า = COT Index ของแต่ละกลุ่ม ส่วนข้อความใต้กราฟคือบทวิเคราะห์ที่สร้างอัตโนมัติจากตัวเลขในหน้านั้น"),
    ]),
    ("3) กลุ่มนักลงทุนในกราฟ", [
        ("b", "Commercial (เส้นแดงเข้ม): ผู้ที่ใช้ฟิวเจอร์สป้องกันความเสี่ยงจากธุรกิจจริง เช่น ผู้ผลิตน้ำมัน ผู้ค้าทอง "
              "ธนาคารหรือ dealer มักสวนทางกับราคา คือซื้อเพิ่มเมื่อราคาถูกและขายป้องกันเมื่อราคาแพง ตามตำรา Commercial "
              "ที่ long สุดโต่งมักสอดคล้องกับช่วงราคาต่ำ และ short สุดโต่งสอดคล้องกับช่วงราคาสูง (แต่ไม่การันตี)"),
        ("b", "Large Speculator = Non-commercial (เส้นเขียว): ผู้เก็งกำไรรายใหญ่ เช่น CTA และ hedge fund ไม่ได้ใช้ป้องกันความเสี่ยง "
              "จากธุรกิจจริง มักตามเทรนด์ ถ้า long หนาแน่นสุดโต่ง แปลว่าคนที่อยากซื้อซื้อไปเกือบหมดแล้ว ถ้า short สุดโต่ง "
              "ผู้ขายเหลือน้อยและอาจเกิดแรงปิด short"),
        ("b", "Small Speculator = Non-reportable (เส้นน้ำเงิน): รายย่อยที่สถานะเล็กเกินเกณฑ์ที่ต้องรายงาน มักเข้าตลาดตามราคาที่ขึ้นไปแล้ว "
              "จึงใช้เป็นตัวชี้วัดแบบสวนฝูงชน เมื่อรายย่อยแออัดฝั่งเดียวมาก ต้องระวังการกลับตัว"),
        ("b", "Managed Money / Leveraged Funds (เส้นประสีส้ม): ส่วนย่อยของกลุ่มเก็งกำไรที่เป็นกองทุนบริหารเงินจริงๆ (CTA, hedge fund) "
              "Managed Money ใช้กับสินค้าโภคภัณฑ์ Leveraged Funds ใช้กับตลาดการเงินและคริปโต ข้อมูลเริ่มปี 2006 "
              "สัญญาณสะอาดกว่า Non-commercial เพราะไม่ปนผู้เล่นประเภทอื่น"),
        ("b", "ความสัมพันธ์: Commercial + Non-commercial + Non-reportable รวมกันได้ศูนย์เสมอ (ทุก long ต้องมี short คู่) "
              "เส้น Commercial จึงมักอยู่ฝั่งตรงข้ามกับเส้นเก็งกำไร ตลาดไหนที่สองฝั่งห่างกันมากคือตลาดที่ตั้งสถานะสุดโต่ง"),
    ]),
    ("4) Net position อ่านยังไง", [
        ("b", "net = long - short ค่าบวก = ถือ long สุทธิ ค่าลบ = ถือ short สุทธิ"),
        ("b", "ดู 'ทิศ' และ 'การเปลี่ยนแปลงรายสัปดาห์' มากกว่าตัวเลขเดี่ยว เช่น net ยังติดลบแต่กำลังลดลงทุกสัปดาห์ แปลว่ากำลังปิด short"),
        ("b", "net เป็น % ของ OI (มีในตาราง Excel) ใช้เทียบข้ามช่วงเวลาและข้ามตลาดได้ดีกว่าจำนวนสัญญา เพราะตลาดโตขึ้นเรื่อยๆ"),
    ]),
]

GUIDE_SECTIONS_2 = [
    ("5) COT Index (0-100)", [
        ("p", "คือตำแหน่งของ net position ปัจจุบันในช่วงต่ำสุด-สูงสุดของ 3 ปี และ 5 ปี สูตร: (ปัจจุบัน - ต่ำสุด) / (สูงสุด - ต่ำสุด) x 100"),
        ("b", "0 = net ต่ำสุดในช่วงนั้น (short มากที่สุด หรือ long น้อยที่สุด)  /  100 = net สูงสุดในช่วงนั้น (long มากที่สุด หรือ short น้อยที่สุด)"),
        ("b", "90 ขึ้นไป หรือ 10 ลงมา ถือว่าสุดโต่ง (ป้าย TOP 10% / BOTTOM 10%) ช่วง 25-75 ถือว่าอยู่กลางๆ"),
        ("b", "ข้อควรระวัง: idx 100 ไม่ได้แปลว่าถือ long เสมอ ถ้า net ยังติดลบ แปลว่า 'short น้อยที่สุดในช่วงนั้น' ป้ายจึงระบุข้างของ net ไว้ด้วย"),
        ("b", "idx 3 ปี กับ 5 ปี อาจต่างกันมาก (เช่น 92 กับ 45) แปลว่าความสุดโต่งขึ้นกับช่วงเวลาที่เทียบ ควรดูทั้งสองค่า"),
    ]),
    ("6) Open Interest (OI) และการอ่านคู่กับราคา", [
        ("p", "OI คือจำนวนสัญญาที่เปิดค้างอยู่ทั้งตลาด เพิ่ม = มีสถานะใหม่เข้ามา ลด = มีการปิดสถานะ OI ไม่ได้บอกว่าฝั่งไหนเป็นคนเปิด "
              "ต้องอ่านคู่กับราคา (ในรายงานนี้ใช้การเปลี่ยนแปลง 4 สัปดาห์ เกณฑ์ ±1%)"),
        ("b", "ราคาขึ้น + OI เพิ่ม = เงินใหม่เข้ามาซื้อ แนวโน้มขึ้นแข็งแรง"),
        ("b", "ราคาขึ้น + OI ลด = ปิด short (short covering) แรงขึ้นอ่อนกว่าที่เห็น ไม่มีเงินใหม่ตาม"),
        ("b", "ราคาลง + OI เพิ่ม = เปิดสถานะขายใหม่ แนวโน้มลงแข็งแรง"),
        ("b", "ราคาลง + OI ลด = เทขาย long เดิม (long liquidation) แรงลงอ่อนลง ไม่ใช่ short ใหม่"),
        ("b", "ถ้าราคาหรือ OI ขยับไม่ถึง 1% ป้ายจะเป็น 'อ่านไม่ชัด' หรือมีน้ำหนักอ่อนมาก อย่าตีความเต็มที่"),
    ]),
    ("7) ลำดับการอ่านที่แนะนำ", [
        ("b", "ขั้นที่ 1: ดูว่ากลุ่มไหนสุดโต่ง (COT Index >= 90 หรือ <= 10)"),
        ("b", "ขั้นที่ 2: ดูว่ากลุ่มเก็งกำไรกับ Commercial อยู่คนละฝั่งชัดเจนหรือไม่ (ถ้าเก็งกำไรสุดโต่งฝั่งหนึ่ง และ Commercial สุดโต่งฝั่งตรงข้าม คือสถานะที่น่าสนใจที่สุด)"),
        ("b", "ขั้นที่ 3: ดูทิศการเปลี่ยนแปลงรายสัปดาห์ของกองทุน (เริ่มกลับทิศหรือยังไปต่อ)"),
        ("b", "ขั้นที่ 4: ดูว่าราคาและ OI ยืนยันหรือไม่ ถ้าตั้งสถานะสุดโต่งแต่ราคาและ OI ยังสวนทาง ให้รอ"),
        ("b", "ขั้นที่ 5: จำไว้ว่าสถานะสุดโต่งอยู่ได้นานหลายเดือน ใช้เป็นตัวประกอบกับราคาและแนวรับแนวต้าน ไม่ใช่สัญญาณเดี่ยว"),
    ]),
    ("8) ข้อควรระวัง", [
        ("b", "Basis trade: กองทุน (Leveraged Funds) ในพันธบัตร คริปโต และดัชนีหุ้นส่วนใหญ่ short ฟิวเจอร์สคู่กับการถือ cash/spot/ETF "
              "net short ตรงนั้นจึงไม่ใช่มุมมองขาลง ตลาดเหล่านี้ (30Y/10Y/5Y/2Y, BTC, ETH) ถูกจัดเป็น 'ตีความไม่ได้'"),
        ("b", "ในตลาดการเงิน Commercial ไม่ได้เป็นผู้ป้องกันความเสี่ยงล้วนเหมือนในน้ำมันหรือข้าวโพด ความหมายตามตำราจึงอ่อนกว่า"),
        ("b", "ข้อมูลช้าประมาณ 3 วัน, คริปโตมีประวัติสั้น (COT Index จึงน่าเชื่อถือน้อยกว่า), ราคาฟิวเจอร์สต่อเนื่องมีช่องว่างตอนเปลี่ยนสัญญา"),
        ("b", "ข้อความวิเคราะห์เป็นการสร้างอัตโนมัติตามกฎ ไม่ได้ดูข่าว พื้นฐาน หรือแนวรับแนวต้าน และไม่ใช่คำแนะนำการลงทุน"),
    ]),
    ("9) ความหมายของป้ายสรุป (สร้างตามกฎ ตรวจสอบได้)", [
        ("p", "ป้ายเหล่านี้บอก 'สถานะ' ว่าตอนนี้ใครถืออะไรอยู่ตามกฎที่ตั้งไว้ ไม่ใช่คำทำนายว่าราคาจะไปทางไหน"),
        ("b", "ขึ้น: กลุ่มเก็งกำไรอยู่ใกล้ต่ำสุดของช่วง (idx 3 ปี <= 15) ขณะที่ Commercial ใกล้สูงสุด (idx >= 90) และราคา/กองทุน/OI สอดคล้องกัน (คะแนนยืนยัน 0 ขึ้นไป)"),
        ("b", "เฝ้าดู (เอนขึ้น): เข้าเงื่อนไขเดียวกับ 'ขึ้น' แต่ราคา กองทุน หรือ OI ยังไม่สอดคล้อง (คะแนนยืนยันติดลบ)"),
        ("b", "ลง / เฝ้าดู (เอนลง): กลับกัน คือกลุ่มเก็งกำไรใกล้สูงสุด (idx >= 85) และ Commercial ใกล้ต่ำสุด (idx <= 10)"),
        ("b", "ระวัง: รายย่อย (Non-reportable) อยู่ใกล้สูงสุดของช่วง (idx >= 90) และไม่เข้าเงื่อนไขข้างบน"),
        ("b", "สัญญาณขัดกัน: Non-commercial กับกลุ่มกองทุนห่างกัน 50 จุดขึ้นไป แปลว่ากลุ่มเก็งกำไรย่อยไม่เห็นตรงกัน"),
        ("b", "ตีความไม่ได้: พันธบัตรและคริปโต (ปนด้วย basis trade)    กลาง: ไม่เข้าเงื่อนไขใดเลย"),
        ("b", "คะแนนยืนยัน (+1 / -1 ต่อข้อ): ราคา 13 สัปดาห์เป็นขาขึ้น/ลง, กองทุนเพิ่ม/ลด net ในสัปดาห์ล่าสุด, OI+ราคาบอกเงินใหม่ซื้อหรือปิด short (+) หรือเงินใหม่ขาย (-)"),
    ]),
    ("10) ผล backtest: ป้ายเหล่านี้ใช้ได้แค่ไหน", [
        ("p", "ทดสอบกฎเดียวกับป้ายสรุปย้อนหลัง 16 ตลาด ตั้งแต่ราวปี 2009 ถึง 2026 (ป้ายละประมาณ 110 ครั้ง) ผลแบบตรงไปตรงมา:"),
        ("b", "'ขึ้น' และ 'เฝ้าดู (เอนขึ้น)': ผลตอบแทนหลังจากนั้น 13 และ 26 สัปดาห์ไม่ดีกว่าการถือตลาดเดียวกันทุกสัปดาห์ (เฉลี่ยต่ำกว่าเล็กน้อย ไม่มีนัยสำคัญ)"),
        ("b", "'ลง' และ 'เฝ้าดู (เอนลง)': ตลาดขึ้นน้อยกว่าปกติเล็กน้อย แต่ถ้า short ตามจริงแทบไม่ได้กำไร (เฉลี่ยราวศูนย์) และผลลดลงเมื่อตัดบางตลาดออก"),
        ("b", "'ขึ้น' กับ 'เฝ้าดู' (และ 'ลง' กับ 'เฝ้าดู') ให้ผลไม่ต่างกัน การรอให้ราคา/กองทุน/OI สอดคล้องไม่ได้ช่วยในข้อมูลชุดนี้"),
        ("b", "'ระวัง' (รายย่อยแออัด): ไม่พบความสามารถในการทำนาย"),
        ("b", "รายตลาด: แยกไม่ออกจาก noise ตลาดที่ป้ายออกบ่อยหรือสีเด่นไม่ได้แปลว่าอ่านได้แม่นกว่า"),
        ("b", "เบาะแสเล็กๆ: ความสุดโต่งของรายย่อยสัมพันธ์เล็กน้อยกับความผันผวนข้างหน้า (แต่จางลงใน 5 ปีล่าสุด) และกองทุนที่ net สูงเมื่อเทียบประวัติตัวเอง มักตามด้วยผลตอบแทน 2-4 สัปดาห์ที่ดีขึ้นเล็กน้อย (ยังไม่ยืนยัน)"),
        ("p", "สรุป: ใช้ป้ายและบทวิเคราะห์เป็นบริบทว่าใครถืออะไรอยู่ ไม่ควรใช้เป็นสัญญาณเข้าออกหรือกำหนดขนาดสถานะโดยลำพัง ผลในอดีตไม่รับประกันอนาคต"),
    ]),
]


# =============================================================== hub JSON
CATEGORY = {
    "Metals": ["GOLD", "SILVER", "COPPER", "PLATINUM"],
    "Energy": ["WTI", "NATGAS"],
    "Equity indices": ["SPX", "NDX", "DOW", "RUT", "VIX"],
    "Currencies": ["EUR", "JPY", "GBP", "AUD", "DXY"],
    "Bonds": ["ZB", "ZN", "ZF", "ZT"],
    "Crypto": ["BTC", "ETH"],
}
CAT_OF = {k: c for c, ks in CATEGORY.items() for k in ks}
SERIES_WEEKS = 780   # ~15 years like the PDF report


def rolling_idx(s, window=W3, minp=52):
    lo = s.rolling(window, min_periods=minp).min()
    hi = s.rolling(window, min_periods=minp).max()
    return ((s - lo) / (hi - lo)).where(hi > lo) * 100


def clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if pd.isna(v) else round(float(v), 4)
    if isinstance(v, (pd.Timestamp, date)):
        return str(v)[:10]
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


def series_for(cot, price):
    """[date, price, comm, large, small, fund, oi]  (net positions and OI in thousand contracts)"""
    c = cot.sort_values("date").reset_index(drop=True)
    p = price.dropna()
    if getattr(p.index, "tz", None) is not None:
        p = p.tz_localize(None)
    px = p.reindex(c["date"], method="ffill")
    out = []
    k = lambda v: None if pd.isna(v) else round(float(v) / 1000.0, 1)
    for i in range(max(0, len(c) - SERIES_WEEKS), len(c)):
        pv = px.iloc[i]
        out.append([str(c["date"].iloc[i])[:10], None if pd.isna(pv) else float(pv),
                    k(c["comm"].iloc[i]), k(c["large"].iloc[i]), k(c["small"].iloc[i]), k(c["fund"].iloc[i]),
                    k(c["oi"].iloc[i])])
    return out


def main():
    keys = list(MARKETS)
    fetch_start = (date.today() - timedelta(days=365 * 16)).isoformat()
    print("CFTC Legacy ...")
    legacy_raw = fetch_raw(DATASETS["legacy"], [MARKETS[k][1] for k in keys], fetch_start)
    if legacy_raw.empty:
        sys.exit("CFTC returned nothing")
    legacy = build_legacy(legacy_raw)
    funds = {}
    for kind in ("disagg", "tff"):
        codes = [MARKETS[k][1] for k in keys if MARKETS[k][3] == kind]
        try:
            raw = fetch_raw(DATASETS[kind], codes, fetch_start)
            funds[kind] = build_fund(raw, kind) if not raw.empty else None
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {kind}: {e}")
            funds[kind] = None

    markets, rows, skipped = [], [], []
    for k in keys:
        name, code, ticker, kind = MARKETS[k]
        try:
            cot = legacy[legacy["code"] == code].sort_values("date")
            if cot.empty:
                skipped.append({"key": k, "name": name, "reason": "no CFTC data"})
                continue
            fdf = funds.get(kind)
            if fdf is not None:
                cot = cot.merge(fdf[fdf["code"] == code][["date", "fund"]], on="date", how="left")
            else:
                cot["fund"] = np.nan
            cot = cot.reset_index(drop=True)
            price = fetch_price(ticker, fetch_start)
            if price is None or len(price) < 30:
                skipped.append({"key": k, "name": name, "reason": f"no price for {ticker}"})
                continue
            row = summary_row(name, kind, cot, price)
            t = assess(k, row)
            row["tilt_code"] = t["code"]
            row["tilt"] = tilt_label(t, row)
            row["situation"] = situation_sentence(k, kind, row, t["code"])
            items = analysis_items(k, kind, row, t)
            rows.append(row)
            markets.append({
                "key": k, "name": name, "category": CAT_OF.get(k, "Other"), "ticker": ticker,
                "fund_type": row["fund_type"], "basis": k in BASIS,
                "tilt_code": t["code"], "tilt_label": TILT_SHORT[t["code"]], "tilt_text": row["tilt"],
                "score": t["score"], "situation": row["situation"],
                "cot_date": str(row["cot_date"]), "price": row["price"],
                "price_trend_13w": row["price_trend_13w"], "price_chg_13w_pct": row["price_chg_13w_pct"],
                "pct_from_52w_high": row["pct_from_52w_high"],
                "oi": row["open_interest"], "oi_chg_4w_pct": row["oi_chg_4w_pct"],
                "oi_read": OI_READ_SHORT.get(read_code(row.get("oi_price_read", "")) or "", ""),
                "groups": {g: {"net": row.get(f"{g}_net"), "chg_1w": row.get(f"{g}_chg_1w"),
                               "pct_oi": row.get(f"{g}_pct_oi"), "idx3y": row.get(f"{g}_idx3y"),
                               "idx5y": row.get(f"{g}_idx5y")} for g in GROUPS},
                "analysis": [[kk, tx] for kk, tx in items],
                "oi_idx": [None if pd.isna(cot_index(cot["oi"], W3)) else round(cot_index(cot["oi"], W3)),
                           None if pd.isna(cot_index(cot["oi"], W5)) else round(cot_index(cot["oi"], W5))],
                "series": series_for(cot, price),
            })
            print(f"[OK] {name}")
        except Exception as exc:  # noqa: BLE001
            skipped.append({"key": k, "name": name, "reason": str(exc)[:120]})
            print(f"[skip] {name}: {exc}")
    if not markets:
        sys.exit("no market succeeded")

    sdf = pd.DataFrame(rows)
    hl = [tx for kk, tx in highlight_items(sdf) if kk == "b"]
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cot_date": max(m["cot_date"] for m in markets),
        "series_columns": ["date", "price", "comm_net_k", "large_net_k", "small_net_k", "fund_net_k", "oi_k"],
        "guide": [{"title": t, "sections": [{"heading": hd, "items": [[kk, tx] for kk, tx in its]} for hd, its in secs]}
                  for t, secs in (("วิธีอ่านรายงาน COT ฉบับนี้ (1/3)", GUIDE_SECTIONS),
                                  ("วิธีอ่านรายงาน COT ฉบับนี้ (2/3)", GUIDE_SECTIONS_2[:3]),
                                  ("วิธีอ่านรายงาน COT ฉบับนี้ (3/3)", GUIDE_SECTIONS_2[3:]))],
        "group_labels": GROUP_LABEL, "categories": list(CATEGORY),
        "caveat": CAVEAT, "highlights": hl, "skipped": skipped, "markets": markets,
    }
    os.makedirs("data", exist_ok=True)
    with open("data/cot.json", "w", encoding="utf-8") as f:
        json.dump(clean(payload), f, ensure_ascii=False)
    print(f"Wrote data/cot.json: {len(markets)} markets, {len(skipped)} skipped")


if __name__ == "__main__":
    main()
