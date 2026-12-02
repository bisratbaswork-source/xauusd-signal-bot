"""
XAUUSD signal bot (signals only, no orders).
1H bias -> 15m setup -> 5m entry using EMA50 + RSI14.
Data: Twelve Data free API (XAU/USD spot). Alerts: Telegram. Runs once per call (GitHub Actions cron).
"""
import datetime as dt
import json
import os
import sys

import pandas as pd
import requests

KEY = os.getenv("TWELVEDATA_KEY", "")
SYMBOL = os.getenv("SYMBOL", "XAU/USD")
TG_TOKEN = os.getenv("TG_TOKEN", "")
TG_CHAT = os.getenv("TG_CHAT_ID", "")

NEAR15, NEAR5 = 15.0, 8.0     # max distance from EMA50 (points) on 15m / 5m
BUF, RR = 1.0, 2.0            # SL buffer (points), reward:risk
MAX_RISK = 25.0               # skip if stop is wider than this (points)
SESSION = (7, 17)             # UTC hours (London + New York)
STATE = "state.json"


MINUTES = {"5min": 5, "15min": 15, "1h": 60}


def candles(interval, count=250):
    """Closed candles only (UTC), oldest first. Twelve Data free API."""
    r = requests.get(
        "https://api.twelvedata.com/time_series",
        params={"symbol": SYMBOL, "interval": interval, "outputsize": count,
                "timezone": "UTC", "order": "ASC", "apikey": KEY}, timeout=20)
    r.raise_for_status()
    j = r.json()
    if "values" not in j:
        raise RuntimeError(f"Twelve Data error: {j.get('message', j)}")
    df = pd.DataFrame(j["values"]).rename(
        columns={"datetime": "time", "open": "o", "high": "h", "low": "l", "close": "c"})
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time")
    for col in "ohlc":
        df[col] = df[col].astype(float)
    now = pd.Timestamp.now(tz="UTC")
    done = df.time + pd.Timedelta(minutes=MINUTES[interval]) <= now
    return df[done].reset_index(drop=True)[["time", "o", "h", "l", "c"]]


def ema(s, n=50):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def analyze(h1, m15, m5):
    """Return signal dict or None. Uses closed candles only."""
    p = m5.c.iloc[-1]
    e1, r1 = ema(h1.c).iloc[-1], rsi(h1.c).iloc[-1]
    e15, r15 = ema(m15.c).iloc[-1], rsi(m15.c).iloc[-1]
    e5, rs5 = ema(m5.c).iloc[-1], rsi(m5.c)
    r5 = rs5.iloc[-1]

    if p > e1 and r1 > 50:
        s = 1
    elif p < e1 and r1 < 50:
        s = -1
    else:
        return None

    ok15 = s * (p - e15) > 0 and abs(p - e15) <= NEAR15 and (r15 < 70 if s == 1 else r15 > 30)
    ok5 = s * (p - e5) > 0 and abs(p - e5) <= NEAR5 and (r5 < 70 if s == 1 else r5 > 30)
    prev = rs5.iloc[-6:-1]
    cross = (r5 > 50 and prev.min() <= 50) if s == 1 else (r5 < 50 and prev.max() >= 50)
    last3 = m5.iloc[-4:-1]
    brk = p > last3.h.max() if s == 1 else p < last3.l.min()
    if not (ok15 and ok5 and cross and brk):
        return None

    swing = m5.l.iloc[-8:].min() if s == 1 else m5.h.iloc[-8:].max()
    sl = swing - BUF if s == 1 else swing + BUF
    risk = abs(p - sl)
    if risk < 1 or risk > MAX_RISK:
        return None
    return dict(side="BUY" if s == 1 else "SELL", entry=p, sl=sl,
                tp=p + s * RR * risk, risk=risk, time=str(m5.time.iloc[-1]),
                r1=r1, r15=r15, r5=r5)


def tg(text):
    if not (TG_TOKEN and TG_CHAT):
        print(text)
        return
    requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                  data={"chat_id": TG_CHAT, "text": text}, timeout=15)


def load_state():
    try:
        return json.load(open(STATE))
    except Exception:
        return {}


def main():
    if "--test" in sys.argv:
        m5 = candles("5min", 30)
        age = (dt.datetime.now(dt.timezone.utc) - m5.time.iloc[-1].to_pydatetime()).total_seconds() / 60
        tg(f"XAUUSD bot connected. Last closed 5m candle: {m5.time.iloc[-1]:%H:%M} UTC "
           f"({age:.0f} min ago), close {m5.c.iloc[-1]:.2f}. Signals will appear here.")
        return
    m5 = candles("5min")
    now = dt.datetime.now(dt.timezone.utc)
    if (now - m5.time.iloc[-1].to_pydatetime()).total_seconds() > 1200:
        print("Market closed / stale data")
        return
    if not (SESSION[0] <= now.hour < SESSION[1]):
        print("Outside session")
        return
    sig = analyze(candles("1h"), candles("15min"), m5)
    if not sig:
        print("No signal")
        return
    state = load_state()
    if state.get("last") == sig["time"]:
        print("Already sent")
        return
    json.dump({"last": sig["time"]}, open(STATE, "w"))
    tg(f"XAUUSD {sig['side']}\nEntry {sig['entry']:.2f}\nSL {sig['sl']:.2f}\n"
       f"TP {sig['tp']:.2f} ({RR}R)\nRisk {sig['risk']:.1f} pts\n"
       f"RSI 1H {sig['r1']:.0f} | 15m {sig['r15']:.0f} | 5m {sig['r5']:.0f}\n"
       "Check news + confirm on your chart. Demo first.")


if __name__ == "__main__":
    main()
