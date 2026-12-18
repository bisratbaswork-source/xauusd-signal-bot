'''
Trend Pullback signal bot (signals only, no orders).
1h trend (EMA20 vs EMA50) + 15m pullback through EMA21 + reclaim candle.
Stop = last 8 candles' swing +- 0.2 ATR, target 2R, time stop 8h. Runs 24/7 on BTC-USD.
Data: Coinbase public candles (no API key). Alerts: Telegram. Runs once per call; the workflow loops it every minute.
'''
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd
import requests

TG_TOKEN = os.getenv('TG_TOKEN', '')
TG_CHAT = os.getenv('TG_CHAT_ID', '')
PRODUCT = 'BTC-USD'
STATE = 'trend_state.json'
NL = chr(10)

SW = 8                   # stop uses the lowest low / highest high of the last 8 15m candles
ATR_BUF = 0.2            # plus/minus 0.2 x 15m ATR
MIN_RISK, MAX_RISK = 0.003, 0.02   # stop distance must be 0.3%-2% of price
RR = 2.0                 # target = 2 x risk
MAX_BARS = 32            # time stop: 32 x 15m = 8 hours
COOLDOWN_BARS = 4        # 1 hour between signals
MAX_DAY = 2              # max signals per UTC day
MAX_OPEN = 1
MAX_AGE_MIN = 10         # only alert if the trigger candle closed in the last 10 minutes
RISK_PCT = 1
GRAN = {'5min': 300, '15min': 900, '1h': 3600}


def candles(iv, count=300):
    '''Closed candles only (UTC), oldest first. Coinbase Exchange public API.'''
    g = GRAN[iv]
    r = requests.get('https://api.exchange.coinbase.com/products/' + PRODUCT + '/candles',
                     params={'granularity': g}, headers={'User-Agent': 'signal-bot'}, timeout=20)
    r.raise_for_status()
    df = pd.DataFrame(r.json(), columns=['t', 'l', 'h', 'o', 'c', 'v'])
    df['time'] = pd.to_datetime(df['t'], unit='s', utc=True)
    df = df.sort_values('time')
    now = pd.Timestamp.now(tz='UTC')
    df = df[df['time'] + pd.Timedelta(seconds=g) <= now]
    return df.reset_index(drop=True)[['time', 'o', 'h', 'l', 'c', 'v']].tail(count).reset_index(drop=True)


def evaluate(m15, h1):
    '''Check the latest closed 15m candle. Returns a signal dict or None.'''
    if len(m15) < 80 or len(h1) < 60:
        return None
    pc = m15.c.shift(1)
    tr = pd.concat([m15.h - m15.l, (m15.h - pc).abs(), (m15.l - pc).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
    e21 = m15.c.ewm(span=21, adjust=False).mean().values
    e50 = m15.c.ewm(span=50, adjust=False).mean().values
    o, h, l, c = m15.o.values, m15.h.values, m15.l.values, m15.c.values
    i = len(m15) - 1
    endt = m15.time.iloc[i] + pd.Timedelta(minutes=15)

    h1 = h1.copy()
    h1['e20'] = h1.c.ewm(span=20, adjust=False).mean()
    h1['e50'] = h1.c.ewm(span=50, adjust=False).mean()
    up_s = (h1.e20 > h1.e50) & (h1.c > h1.e50) & (h1.e50 > h1.e50.shift(6))
    dn_s = (h1.e20 < h1.e50) & (h1.c < h1.e50) & (h1.e50 < h1.e50.shift(6))
    h1end = (h1.time + pd.Timedelta(minutes=60)).values
    ix = int(np.searchsorted(h1end, endt.to_datetime64(), side='right')) - 1
    if ix < 0:
        return None
    up, dn = bool(up_s.iloc[ix]), bool(dn_s.iloc[ix])

    side = sl = None
    if up and c[i] > e21[i] and c[i] > o[i] and (c[i - 3:i] < e21[i - 3:i]).any() \
            and (c[i - 6:i] - e50[i - 6:i]).min() > -0.5 * atr:
        side, s = 'BUY', 1
        sl = float(l[i - SW + 1:i + 1].min() - ATR_BUF * atr)
    elif dn and c[i] < e21[i] and c[i] < o[i] and (c[i - 3:i] > e21[i - 3:i]).any() \
            and (e50[i - 6:i] - c[i - 6:i]).min() > -0.5 * atr:
        side, s = 'SELL', -1
        sl = float(h[i - SW + 1:i + 1].max() + ATR_BUF * atr)
    if side is None:
        return None
    entry = float(c[i])
    risk = abs(entry - sl)
    if not (MIN_RISK * entry <= risk <= MAX_RISK * entry):
        return None
    return dict(side=side, entry=entry, sl=sl, tp=entry + s * RR * risk, risk=risk,
                time=str(endt), endt=endt)


def tg(text):
    if not (TG_TOKEN and TG_CHAT):
        print(text)
        return
    requests.post('https://api.telegram.org/bot' + TG_TOKEN + '/sendMessage',
                  data={'chat_id': TG_CHAT, 'text': text}, timeout=15)


def load_state():
    try:
        return json.load(open(STATE))
    except Exception:
        return {}


def save_state(state):
    json.dump(state, open(STATE, 'w'))


def finish(state, r):
    state['r_day'] = round(state.get('r_day', 0.0) + r, 2)
    return f"Today: {state['r_day']:+.1f}R"


def check_exits(state, m5, price, now):
    '''Walk 5m candles since each entry. Stop is checked first (conservative). Time stop after 8h.'''
    keep = []
    for t in state.get('open', []):
        s = 1 if t['side'] == 'BUY' else -1
        t0 = pd.Timestamp(t['time'])
        closed = False
        for _, c in m5[m5.time >= t0].iterrows():
            hit_sl = (c.l <= t['sl']) if s == 1 else (c.h >= t['sl'])
            hit_tp = (c.h >= t['tp']) if s == 1 else (c.l <= t['tp'])
            if hit_sl:
                tot = finish(state, -1.0)
                tg(f"BTC {t['side']} EXIT - stop loss hit at {t['sl']:,.0f} (-1R). Trade closed. {tot}")
                closed = True
                break
            if hit_tp:
                tot = finish(state, RR)
                tg(f"BTC {t['side']} EXIT - target hit at {t['tp']:,.0f} (+{RR:.0f}R). Trade closed. {tot}")
                closed = True
                break
        if closed:
            continue
        if (pd.Timestamp(now) - t0).total_seconds() > MAX_BARS * 15 * 60:
            r = s * (price - t['entry']) / t['risk']
            tot = finish(state, r)
            tg(f"BTC {t['side']} TIME STOP - 8h passed without TP/SL. Close it at market now (about {price:,.0f}, {r:+.1f}R). {tot}")
            continue
        keep.append(t)
    state['open'] = keep


def main():
    if '--test' in sys.argv:
        m15 = candles('15min')
        tg(f'Trend Pullback bot connected. Last closed 15m candle {m15.time.iloc[-1]:%H:%M} UTC, close {m15.c.iloc[-1]:,.0f}.')
        return
    state = load_state()
    now = dt.datetime.now(dt.timezone.utc)
    today = now.strftime('%Y-%m-%d')
    if state.get('day') != today:
        state['day'] = today
        state['r_day'] = 0.0
        state['n_day'] = 0
    try:
        m5 = candles('5min')
        m15 = candles('15min')
        h1 = candles('1h')
        age = (now - m5.time.iloc[-1].to_pydatetime()).total_seconds() / 60
        if age > 15:
            print('Stale data')
            return
        price = float(m5.c.iloc[-1])
        check_exits(state, m5, price, now)
        sg = evaluate(m15, h1)
        if not sg:
            print('No signal')
            return
        sig_age = (pd.Timestamp(now) - sg['endt']).total_seconds() / 60
        last = state.get('last')
        cooled = (last is None) or ((sg['endt'] - pd.Timestamp(last)).total_seconds() >= COOLDOWN_BARS * 900)
        if (sig_age <= MAX_AGE_MIN and state.get('last') != sg['time'] and cooled
                and state.get('n_day', 0) < MAX_DAY and len(state.get('open', [])) < MAX_OPEN):
            state['last'] = sg['time']
            state['n_day'] = state.get('n_day', 0) + 1
            state.setdefault('open', []).append(dict(side=sg['side'], entry=sg['entry'], sl=sg['sl'],
                                                      tp=sg['tp'], risk=sg['risk'], time=sg['time']))
            deadline = sg['endt'] + pd.Timedelta(minutes=MAX_BARS * 15)
            moved = abs(price - sg['entry']) / sg['risk']
            lines = [
                f"BTC {sg['side']} - Trend Pullback (15m)",
                f"Entry about {sg['entry']:,.0f} (15m close) | now {price:,.0f}",
                f"SL {sg['sl']:,.0f}",
                f"TP {sg['tp']:,.0f} ({RR:.0f}R)",
                f"Risk {sg['risk']:,.0f} USD per BTC ({100 * sg['risk'] / sg['entry']:.2f}% of price)",
                f"Size = (account x {RISK_PCT}%) / {sg['risk']:,.0f}",
                f"1h trend {'up' if sg['side'] == 'BUY' else 'down'}. If no TP/SL, close by {deadline:%H:%M} UTC.",
            ]
            if moved > 0.3:
                lines.append(f'Note: price already moved {moved:.1f}R from the entry. Consider skipping or waiting for a pullback.')
            lines.append('Alerts only - forward-test on demo first.')
            tg(NL.join(lines))
        else:
            print('Signal not sent (old, duplicate, cooldown, daily limit or trade open)')
    except Exception as e:
        print('error:', e)
    finally:
        save_state(state)


if __name__ == '__main__':
    main()
