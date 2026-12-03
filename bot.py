"""
XAUUSD signal bot (signals only, no orders).
1H bias -> 15m setup -> 5m entry using EMA50 + RSI14.
Data: Twelve Data free API (XAU/USD spot). Alerts: Telegram. Runs once per call (GitHub Actions cron).
Send /status in Telegram to see where gold stands against the rules.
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
STATE = "state.json"
OK, NO = "\u2705 ", "\u274c "


def market_open(now):
    """XAUUSD trades ~24h on weekdays (UTC, US winter time).
    Opens Sun 23:00, closes Fri 21:00, daily break 22:00-23:00 Mon-Thu, Sat closed.
    In US summer time (Mar-Nov) these shift 1h earlier; stale-data check covers any mismatch."""
    wd, h = now.weekday(), now.hour  # Mon=0 ... Sun=6
    if wd == 5:
        return False
    if wd == 6 and h < 23:
        return False
    if wd == 4 and h >= 21:
        return False
    if h == 22 and wd != 6:
        return False
    return True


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


def evaluate(h1, m15, m5):
    """Check every rule on closed candles. Returns dict with checklist and optional signal."""
    p = m5.c.iloc[-1]
    e1, r1 = ema(h1.c).iloc[-1], rsi(h1.c).iloc[-1]
    e15, r15 = ema(m15.c).iloc[-1], rsi(m15.c).iloc[-1]
    e5, rs5 = ema(m5.c).iloc[-1], rsi(m5.c)
    r5 = rs5.iloc[-1]
    out = dict(price=p, items=[], sig=None, side=None, r1=r1, r15=r15, r5=r5,
               candle=m5.time.iloc[-1])

    if p > e1 and r1 > 50:
        s = 1
    elif p < e1 and r1 < 50:
        s = -1
    else:
        out["items"].append((False, f"1H: no clear bias (price {p:.1f}, EMA50 {e1:.1f}, RSI {r1:.0f})"))
        return out
    side = "BUY" if s == 1 else "SELL"
    out["side"] = side
    up = "above" if s == 1 else "below"
    d15, d5 = abs(p - e15), abs(p - e5)
    prev = rs5.iloc[-6:-1]
    cross = (r5 > 50 and prev.min() <= 50) if s == 1 else (r5 < 50 and prev.max() >= 50)
    last3 = m5.iloc[-4:-1]
    brk = p > last3.h.max() if s == 1 else p < last3.l.min()
    items = [
        (True, f"1H: {side} bias (price {up} EMA50, RSI {r1:.0f})"),
        (s * (p - e15) > 0 and d15 <= NEAR15, f"15m: {up} EMA50 and near it ({d15:.1f} pts, max {NEAR15:.0f})"),
        (r15 < 70 if s == 1 else r15 > 30, f"15m RSI {r15:.0f} not stretched"),
        (s * (p - e5) > 0 and d5 <= NEAR5, f"5m: {up} EMA50 and near it ({d5:.1f} pts, max {NEAR5:.0f})"),
        (r5 < 70 if s == 1 else r5 > 30, f"5m RSI {r5:.0f} not stretched"),
        (cross, "5m RSI crossed back over 50"),
        (brk, f"5m closed beyond last 3 candles' {'high' if s == 1 else 'low'}"),
    ]
    out["items"] = items
    if all(ok for ok, _ in items):
        swing = m5.l.iloc[-8:].min() if s == 1 else m5.h.iloc[-8:].max()
        sl = swing - BUF if s == 1 else swing + BUF
        risk = abs(p - sl)
        if 1 <= risk <= MAX_RISK:
            out["sig"] = dict(side=side, entry=p, sl=sl, tp=p + s * RR * risk,
                              risk=risk, time=str(m5.time.iloc[-1]),
                              r1=r1, r15=r15, r5=r5)
        else:
            out["items"].append((False, f"Risk {risk:.1f} pts outside 1-{MAX_RISK:.0f} pts"))
    return out


def analyze(h1, m15, m5):
    return evaluate(h1, m15, m5)["sig"]


def status_text(ev, state, now, in_session):
    age = (now - ev["candle"].to_pydatetime()).total_seconds() / 60
    lines = [f"XAUUSD status | {now:%H:%M} UTC",
             f"Price {ev['price']:.2f} (5m close {ev['candle']:%H:%M} UTC, {age:.0f} min ago)"]
    lines += [(OK if ok else NO) + t for ok, t in ev["items"]]
    if ev["sig"]:
        sg = ev["sig"]
        lines.append(f"Setup ready: {sg['side']} entry {sg['entry']:.2f} SL {sg['sl']:.2f} TP {sg['tp']:.2f}")
    else:
        lines.append("No entry now.")
    lines.append(f"Last alert: {state.get('last', 'none yet')}")
    lines.append("Bot: online | Alerts: " + ("on (market open)" if in_session else "off (market closed)"))
    return "\n".join(lines)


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


def save_state(state):
    json.dump(state, open(STATE, "w"))


def read_commands(state):
    """Read pending Telegram messages from your chat. Returns True if /status was sent."""
    if not (TG_TOKEN and TG_CHAT):
        return False
    r = requests.get(f"https://api.telegram.org/bot{TG_TOKEN}/getUpdates",
                     params={"offset": state.get("offset", 0), "timeout": 0}, timeout=15).json()
    want = False
    for u in r.get("result", []):
        state["offset"] = u["update_id"] + 1
        m = u.get("message") or {}
        if str(m.get("chat", {}).get("id")) != str(TG_CHAT):
            continue
        txt = (m.get("text") or "").strip().lower()
        if txt.startswith("/status"):
            want = True
        elif txt.startswith("/start"):
            tg("Hi! Send /status to see where gold stands against the rules. "
               "Replies can take up to 5 minutes.")
    return want


def main():
    if "--test" in sys.argv:
        m5 = candles("5min", 30)
        age = (dt.datetime.now(dt.timezone.utc) - m5.time.iloc[-1].to_pydatetime()).total_seconds() / 60
        tg(f"XAUUSD bot connected. Last closed 5m candle: {m5.time.iloc[-1]:%H:%M} UTC "
           f"({age:.0f} min ago), close {m5.c.iloc[-1]:.2f}. Send /status anytime.")
        return
    state = load_state()
    want_status = read_commands(state)
    now = dt.datetime.now(dt.timezone.utc)
    in_session = market_open(now)
    try:
        if want_status or in_session:
            m5 = candles("5min")
            stale = (now - m5.time.iloc[-1].to_pydatetime()).total_seconds() > 1200
            if stale and not want_status:
                print("Market closed / stale data")
            else:
                ev = evaluate(candles("1h"), candles("15min"), m5)
                if want_status:
                    tg(status_text(ev, state, now, in_session and not stale))
                sig = ev["sig"]
                if in_session and not stale and sig and state.get("last") != sig["time"]:
                    state["last"] = sig["time"]
                    tg(f"XAUUSD {sig['side']}\nEntry {sig['entry']:.2f}\nSL {sig['sl']:.2f}\n"
                       f"TP {sig['tp']:.2f} ({RR}R)\nRisk {sig['risk']:.1f} pts\n"
                       f"RSI 1H {sig['r1']:.0f} | 15m {sig['r15']:.0f} | 5m {sig['r5']:.0f}\n"
                       "Check news + confirm on your chart. Demo first.")
                else:
                    print("No new signal")
    except Exception as e:
        print("error:", e)
        if want_status:
            tg(f"Status failed: {e}")
    finally:
        save_state(state)


if __name__ == "__main__":
    main()
