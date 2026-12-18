"""Sweep Snap - BTC backtest (1m data from Coinbase, last DAYS days).

Idea: fade fake breakouts.
  1. Levels: last-4h high/low (5m bars) + Asian-session high/low (used in NY session)
  2. Sweep: 5m bar wicks through a level and closes back inside
  3. Entry: within 15 min, first 1m candle that closes back inside, in the fade
     direction, with volume above its 20-candle average. Enter next 1m open.
  4. Stop just beyond the sweep wick, target 1.5R, BE at +1R, time stop 15 min
  5. Max 3 trades per session, 1 open trade at a time
Sessions (UTC): Asia 00-08, New York 13-20.
Intrabar rule: if stop and target are both inside one candle, stop is assumed first.
"""
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

DAYS = 21
URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
MIN_PEN = 0.0003      # sweep must poke at least 0.03% past the level
STOP_BUF = 0.0002     # stop buffer beyond the wick
MIN_RISK, MAX_RISK = 0.0006, 0.006  # risk as fraction of price


def fetch_1m(days):
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(days=days)
    rows, cur, fails = [], start, 0
    while cur < end:
        nxt = min(cur + timedelta(minutes=300), end)
        ok = False
        for attempt in range(6):
            try:
                r = requests.get(URL, params={"granularity": 60, "start": cur.isoformat(), "end": nxt.isoformat()},
                                 headers={"User-Agent": "sweep-bt"}, timeout=20)
                if r.status_code == 200:
                    rows += r.json()
                    ok = True
                    break
            except Exception as ex:
                print("fetch error", ex)
            time.sleep(1 + attempt)
        if not ok:
            fails += 1
        cur = nxt
        time.sleep(0.12)
    df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "vol"])
    df["t"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.drop_duplicates("t").sort_values("t").set_index("t")
    print(f"1m candles: {len(df)} | {df.index[0]} -> {df.index[-1]} | failed chunks: {fails}")
    return df


def backtest(m1, m5, tp_r=1.5, time_stop=15, be_r=1.0):
    t1 = m1.index
    o1, h1, l1, c1, v1 = (m1[c].values for c in ["open", "high", "low", "close", "vol"])
    n1 = len(m1)
    t5 = m5.index
    h5, l5, c5 = m5["high"].values, m5["low"].values, m5["close"].values

    asia = {}
    a = m5[(m5.index.hour >= 0) & (m5.index.hour < 8)]
    for d, g in a.groupby(a.index.date):
        asia[d] = (g["high"].max(), g["low"].min())

    trades, last_exit, sess_count = [], None, {}
    for i in range(48, len(m5)):
        be = t5[i] + timedelta(minutes=5)
        if last_exit is not None and be <= last_exit:
            continue
        hr = be.hour
        if 0 <= hr < 8:
            sess = "ASIA"
        elif 13 <= hr < 20:
            sess = "NY"
        else:
            continue
        key = (be.date(), sess)
        if sess_count.get(key, 0) >= 3:
            continue
        ups = [h5[i - 48:i].max()]
        dns = [l5[i - 48:i].min()]
        if sess == "NY" and be.date() in asia:
            ups.append(asia[be.date()][0])
            dns.append(asia[be.date()][1])
        cs = [lv for lv in ups if h5[i] > lv * (1 + MIN_PEN) and c5[i] < lv]
        cl = [lv for lv in dns if l5[i] < lv * (1 - MIN_PEN) and c5[i] > lv]
        if cs and not cl:
            d, lvl, ext = -1, max(cs), h5[i]
        elif cl and not cs:
            d, lvl, ext = 1, min(cl), l5[i]
        else:
            continue
        j0 = t1.searchsorted(be)
        e = None
        for k in range(max(j0, 20), min(j0 + 15, n1 - 2)):
            if d == -1 and h1[k] > ext:
                break
            if d == 1 and l1[k] < ext:
                break
            inside = c1[k] < lvl if d == -1 else c1[k] > lvl
            colour = c1[k] < o1[k] if d == -1 else c1[k] > o1[k]
            if inside and colour and v1[k] > v1[k - 20:k].mean():
                e = k + 1
                break
        if e is None:
            continue
        entry = o1[e]
        stop = ext * (1 + STOP_BUF) if d == -1 else ext * (1 - STOP_BUF)
        risk = (stop - entry) if d == -1 else (entry - stop)
        if risk <= 0 or not (MIN_RISK <= risk / entry <= MAX_RISK):
            continue
        tp = entry + d * tp_r * risk
        be_px = entry + d * be_r * risk
        cur_stop, be_on, exit_px, exit_k, reason = stop, False, None, None, None
        for k in range(e, min(e + time_stop, n1)):
            if d == 1:
                hit_sl, hit_tp = l1[k] <= cur_stop, h1[k] >= tp
            else:
                hit_sl, hit_tp = h1[k] >= cur_stop, l1[k] <= tp
            if hit_sl:
                exit_px, exit_k, reason = cur_stop, k, ("BE" if be_on else "SL")
                break
            if hit_tp:
                exit_px, exit_k, reason = tp, k, "TP"
                break
            if not be_on and ((d == 1 and h1[k] >= be_px) or (d == -1 and l1[k] <= be_px)):
                be_on, cur_stop = True, entry
            if k == e + time_stop - 1:
                exit_px, exit_k, reason = c1[k], k, "TIME"
        if exit_px is None:
            continue
        gross = d * (exit_px - entry) / risk
        last_exit = t1[exit_k] + timedelta(minutes=1)
        sess_count[key] = sess_count.get(key, 0) + 1
        trades.append(dict(t=t1[e], sess=sess, dir="LONG" if d == 1 else "SHORT", gross=gross,
                           cu=entry / risk, reason=reason))
    return pd.DataFrame(trades)


def stats(tr, cost_pct):
    if tr.empty:
        return dict(n=0)
    net = tr["gross"] - cost_pct / 100 * tr["cu"]
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    eq = net.cumsum()
    return dict(n=len(tr), win=round((net > 0).mean() * 100, 1), avgR=round(net.mean(), 3),
                totR=round(net.sum(), 1), PF=round(wins / losses, 2) if losses > 0 else 99,
                maxDD=round((eq.cummax() - eq).max(), 1))


def show(title, tr, cost):
    print(f"{title}: {stats(tr, cost)}")


if __name__ == "__main__":
    m1 = fetch_1m(DAYS)
    m5 = m1.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "vol": "sum"}).dropna()
    tr = backtest(m1, m5)
    print(f"\n=== SWEEP SNAP v1 | BTC-USD | last {DAYS} days | trades: {len(tr)} ===")
    if tr.empty:
        raise SystemExit("no trades")
    print("\nBy round-trip cost (fees+slippage, % of price). R = risk unit; 1R = 1% of account at 1% risk")
    for c in [0.0, 0.05, 0.10, 0.15]:
        show(f"cost {c:.2f}%", tr, c)
    COST = 0.10
    tr["net"] = tr["gross"] - COST / 100 * tr["cu"]
    print("\nExit reasons (cost 0.10%):")
    print(tr.groupby("reason")["net"].agg(["count", "mean", "sum"]).round(2).to_string())
    print("\nBy session:")
    for s, g in tr.groupby("sess"):
        show(s, g, COST)
    print("\nBy direction:")
    for s, g in tr.groupby("dir"):
        show(s, g, COST)
    print("\nBy week (cost 0.10%):")
    tr["wk"] = tr["t"].dt.strftime("%G-W%V")
    for s, g in tr.groupby("wk"):
        show(s, g, COST)
    half = len(tr) // 2
    print("\nFirst half vs second half of trades (cost 0.10%):")
    show("first ", tr.iloc[:half], COST)
    show("second", tr.iloc[half:], COST)
    print("\nSensitivity (not an optimisation - just checking it is not a knife-edge), cost 0.10%:")
    for tp, ts in [(1.5, 15), (2.0, 15), (1.5, 30), (1.0, 15)]:
        show(f"TP {tp}R / time stop {ts}m", backtest(m1, m5, tp_r=tp, time_stop=ts), COST)
