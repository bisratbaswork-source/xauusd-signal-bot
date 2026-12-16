"""
XAUUSD price-zone alert.
Sends a Telegram message when gold touches your zone (ZONE_LOW - ZONE_HIGH).
Runs once per call (GitHub Actions cron). Looks at the last 30 one-minute candles,
so quick spikes between runs are still caught. Alerts once, then re-arms when
price moves away from the zone.
Data: Twelve Data (fallback: Yahoo Finance). Alerts: Telegram.
"""
import json
import os
import sys

import requests

KEY = os.getenv("TWELVEDATA_KEY", "")
TG_TOKEN = os.getenv("TG_TOKEN", "")
TG_CHAT = os.getenv("TG_CHAT_ID", "")
LOW = float(os.getenv("ZONE_LOW", "3665"))
HIGH = float(os.getenv("ZONE_HIGH", "3670"))
REARM = 15.0  # price must move this far (points) from the zone before it can alert again
STATE = "alert_state.json"


def from_twelvedata():
    r = requests.get(
        "https://api.twelvedata.com/time_series",
        params={"symbol": "XAU/USD", "interval": "1min", "outputsize": 30,
                "timezone": "UTC", "apikey": KEY}, timeout=20)
    r.raise_for_status()
    j = r.json()
    if "values" not in j:
        raise RuntimeError(f"Twelve Data error: {j.get('message', j)}")
    v = j["values"]  # newest first
    hi = max(float(x["high"]) for x in v)
    lo = min(float(x["low"]) for x in v)
    return hi, lo, float(v[0]["close"])


def from_yahoo():
    r = requests.get(
        "https://query1.finance.yahoo.com/v8/finance/chart/XAUUSD=X",
        params={"interval": "1m", "range": "1h"},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    q = r.json()["chart"]["result"][0]["indicators"]["quote"][0]
    highs = [x for x in q["high"] if x is not None][-30:]
    lows = [x for x in q["low"] if x is not None][-30:]
    closes = [x for x in q["close"] if x is not None]
    return max(highs), min(lows), closes[-1]


def get_range():
    try:
        return from_twelvedata()
    except Exception as e:
        print("Twelve Data failed, trying Yahoo:", e)
        return from_yahoo()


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


def main():
    zone = f"{LOW:.0f}-{HIGH:.0f}"
    hi, lo, last = get_range()
    if "--test" in sys.argv:
        tg(f"XAUUSD alert is ON for zone {zone}. Price now {last:.2f} "
           f"(last 30 min: low {lo:.2f}, high {hi:.2f}).")
        return
    state = load_state()
    if state.get("zone") != zone:
        state = {"zone": zone, "armed": True}
    touched = lo <= HIGH and hi >= LOW
    try:
        if touched and state.get("armed", True):
            tg(f"\U0001F514 XAUUSD ALERT\nPrice reached your zone {zone}\n"
               f"Now {last:.2f} (last 30 min: low {lo:.2f}, high {hi:.2f})")
            state["armed"] = False
        elif not touched and not state.get("armed", True):
            if last < LOW - REARM or last > HIGH + REARM:
                state["armed"] = True
        print(f"price {last:.2f} range {lo:.2f}-{hi:.2f} touched={touched} armed={state.get('armed')}")
    finally:
        save_state(state)


if __name__ == "__main__":
    main()
