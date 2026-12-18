"""Trend Pullback - BTC backtest using the live bot's own rules (trend_bot.evaluate).

Replays the last DAYS days candle by candle: 1h EMA20/50 trend + 15m pullback/reclaim, stop = 8-candle swing +/- 0.2 ATR,
target 2R, 8h time stop. Same limits as the live bot: 1 open trade, 4-bar cooldown, max 2 signals per UTC day.
Exits are checked on 5m candles, stop first when both are in one candle (conservative).
Costs are charged per trade as cost% * entry / risk (in R).
"""
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import trend_bot as tb

DAYS = 90
URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"


def fetch(gran, days):
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    cur, rows, fails = end - timedelta(days=days), [], 0
    step = timedelta(seconds=gran * 300)
    while cur < end:
        nxt = min(cur + step, end)
        ok = False
        for a in range(6):
            try:
                r = requests.get(URL, params={"granularity": gran, "start": cur.isoformat(), "end": nxt.isoformat()},
                                 headers={"User-Agent": "trend-bt"}, timeout=20)
                if r.status_code == 200:
                    rows += r.json()
                    ok = True
                    break
            except Exception as ex:
                print("fetch error", ex)
            time.sleep(1 + a)
        fails += 0 if ok else 1
        cur = nxt
        time.sleep(0.12)
    df = pd.DataFrame(rows, columns=["t", "l", "h", "o", "c", "v"])
    df["time"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.drop_duplicates("t").sort_values("time").reset_index(drop=True)[["time", "o", "h", "l", "c", "v"]]
    print(f"{gran}s candles: {len(df)} | {df.time.iloc[0]} -> {df.time.iloc[-1]} | failed chunks: {fails}")
    return df


def raw_signals(m15, h1, start):
    sigs = {}
    h1end = h1.time + pd.Timedelta(minutes=60)
    for i in range(100, len(m15)):
        endt = m15.time.iloc[i] + pd.Timedelta(minutes=15)
        if endt < start:
            continue
        w15 = m15.iloc[max(0, i - 299):i + 1].reset_index(drop=True)
        w1 = h1[h1end <= endt].tail(300).reset_index(drop=True)
        sg = tb.evaluate(w15, w1)
        if sg:
            sigs[i] = sg
    return sigs


def simulate(sigs, m5, rr=2.0, max_bars=32, max_day=2, cooldown=4):
    t5 = m5.time.values
    h5, l5, c5 = m5.h.values, m5.l.values, m5.c.values
    trades, last_end, open_until, per_day = [], None, None, {}
    for i in sorted(sigs):
        sg = sigs[i]
        endt = sg["endt"]
        if open_until is not None and endt <= open_until:
            continue
        if last_end is not None and (endt - last_end).total_seconds() < cooldown * 900:
            continue
        day = endt.strftime("%Y-%m-%d")
        if per_day.get(day, 0) >= max_day:
            continue
        s = 1 if sg["side"] == "BUY" else -1
        entry, sl, risk = sg["entry"], sg["sl"], sg["risk"]
        tp = entry + s * rr * risk
        j = int(np.searchsorted(t5, endt.to_datetime64()))
        deadline = endt + pd.Timedelta(minutes=max_bars * 15)
        exit_r, reason, exit_t = None, None, None
        for k in range(j, len(m5)):
            tk = pd.Timestamp(t5[k], tz="UTC")
            hit_sl = (l5[k] <= sl) if s == 1 else (h5[k] >= sl)
            hit_tp = (h5[k] >= tp) if s == 1 else (l5[k] <= tp)
            if hit_sl:
                exit_r, reason, exit_t = -1.0, "SL", tk
                break
            if hit_tp:
                exit_r, reason, exit_t = rr, "TP", tk
                break
            if tk + pd.Timedelta(minutes=5) >= deadline:
                exit_r, reason, exit_t = s * (c5[k] - entry) / risk, "TIME", tk
                break
        if exit_r is None:
            continue
        per_day[day] = per_day.get(day, 0) + 1
        last_end, open_until = endt, exit_t + pd.Timedelta(minutes=5)
        trades.append(dict(t=endt, side=sg["side"], gross=exit_r, cu=entry / risk, reason=reason, rp=risk / entry * 100))
    return pd.DataFrame(trades)


def stats(tr, cost):
    if tr.empty:
        return "no trades"
    net = tr["gross"] - cost / 100 * tr["cu"]
    w, l = net[net > 0].sum(), -net[net < 0].sum()
    eq = net.cumsum()
    return (f"n={len(tr)} win={(net > 0).mean() * 100:.1f}% avgR={net.mean():+.3f} totalR={net.sum():+.1f} "
            f"PF={(w / l if l > 0 else 99):.2f} maxDD={(eq.cummax() - eq).max():.1f}R")


if __name__ == "__main__":
    m5 = fetch(300, DAYS + 2)
    m15 = fetch(900, DAYS + 6)
    h1 = fetch(3600, DAYS + 16)
    start = m15.time.iloc[-1] - pd.Timedelta(days=DAYS)
    sigs = raw_signals(m15, h1, start)
    print(f"\nraw signals before limits: {len(sigs)}")
    chg = (m15.c.iloc[-1] / m15[m15.time >= start].c.iloc[0] - 1) * 100
    print(f"BTC buy-and-hold over the window: {chg:+.1f}%")
    tr = simulate(sigs, m5)
    print(f"\n=== TREND PULLBACK (live bot rules) | BTC-USD | last {DAYS} days | trades: {len(tr)} ===")
    if tr.empty:
        raise SystemExit("no trades")
    print(f"median stop distance: {tr.rp.median():.2f}% of price")
    print("\nBy round-trip cost (fees+slippage % of price); 1R = 1% of account at 1% risk")
    for c in [0.0, 0.05, 0.10, 0.15]:
        print(f"cost {c:.2f}%: {stats(tr, c)}")
    C = 0.10
    tr["net"] = tr["gross"] - C / 100 * tr["cu"]
    print("\nExit reasons (cost 0.10%):")
    print(tr.groupby("reason")["net"].agg(["count", "mean", "sum"]).round(2).to_string())
    print("\nBy side (cost 0.10%):")
    for s, g in tr.groupby("side"):
        print(f"{s}: {stats(g, C)}")
    print("\nBy month (cost 0.10%):")
    for s, g in tr.groupby(tr.t.dt.strftime("%Y-%m")):
        print(f"{s}: {stats(g, C)}")
    print("\nBy week (cost 0.10%):")
    for s, g in tr.groupby(tr.t.dt.strftime("%G-W%V")):
        print(f"{s}: {stats(g, C)}")
    h = len(tr) // 2
    print("\nFirst half vs second half of trades (cost 0.10%):")
    print("first : " + stats(tr.iloc[:h], C))
    print("second: " + stats(tr.iloc[h:], C))
    print("\nSensitivity (check it is not a knife-edge, not an optimisation), cost 0.10%:")
    for rr, mb in [(1.5, 32), (2.0, 32), (3.0, 32), (2.0, 16)]:
        print(f"RR {rr} / time stop {mb * 15 // 60}h: {stats(simulate(sigs, m5, rr=rr, max_bars=mb), C)}")
