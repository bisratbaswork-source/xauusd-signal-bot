'''
BTC/USD scalping signal bot v4 (signals only, no orders).
1H bias + EMA200 trend -> 5m pullback to EMA50 -> 1m trigger. New signals only in Asian + New York sessions (UTC).
Sends ENTRY (SL/TP) and EXIT alerts (1R move-to-breakeven, TP hit, SL hit, bias flip).
Data: Coinbase public candles (no API key). Alerts: Telegram. Runs once per call; the workflow loops it every minute.
'''
import datetime as dt
import json
import os
import sys

import pandas as pd
import requests

TG_TOKEN = os.getenv('TG_TOKEN', '')
TG_CHAT = os.getenv('TG_CHAT_ID', '')
PRODUCT = 'BTC-USD'
STATE = 'btc_state.json'
NL = chr(10)

NEAR5, NEAR1 = 0.004, 0.0015    # max distance from EMA50 on 5m / 1m (0.4% / 0.15%)
BUF = 0.0005                    # stop buffer beyond the swing (0.05%)
RR = 2.5                        # reward:risk
RISK_PCT = 1                    # suggested risk per trade, % of account
MIN_RISK, MAX_RISK = 0.0006, 0.005   # skip if stop is tighter than 0.06% or wider than 0.5%
HI, LO = 80, 20                 # RSI 'stretched' limits
COOLDOWN_MIN = 5                # minutes between signals on the same side
MAX_OPEN = 1                    # max signals tracked at once
MAX_SL_DAY = 3                  # stop new signals for the UTC day after this many stop-losses
TREND_N = 200                   # 1H EMA length for the higher-timeframe trend filter
MAX_AGE_H = 4                   # drop a trade after this many hours (1m data only covers ~5h)
SESSIONS = ((0, 8), (13, 21))   # UTC hours: Asian 00-08, New York 13-21
GRAN = {'1min': 60, '5min': 300, '1h': 3600}
OK, NO = '✅ ', '❌ '


def in_session(now):
    return any(a <= now.hour < b for a, b in SESSIONS)


def candles(iv, count=250):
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
    return df.reset_index(drop=True)[['time', 'o', 'h', 'l', 'c']].tail(count).reset_index(drop=True)


def ema(s, n=50):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def evaluate(h1, m5, m1):
    '''Returns side, checklist, signal (all rules pass) or watch (all but the 1m trigger pass).'''
    p = float(m1.c.iloc[-1])
    eh, rh = ema(h1.c).iloc[-1], rsi(h1.c).iloc[-1]
    e200 = ema(h1.c, TREND_N).iloc[-1]
    out = dict(price=p, side=None, items=[], sig=None, watch=False)
    if p > eh and rh > 40:
        s = 1
    elif p < eh and rh < 60:
        s = -1
    else:
        out['items'].append((False, f'1H: no clear bias (price {p:,.0f}, EMA50 {eh:,.0f}, RSI {rh:.0f})'))
        return out
    side = 'BUY' if s == 1 else 'SELL'
    up = 'above' if s == 1 else 'below'
    out['side'] = side
    e5, r5 = ema(m5.c).iloc[-1], rsi(m5.c).iloc[-1]
    e1 = ema(m1.c).iloc[-1]
    rs1 = rsi(m1.c)
    r1 = rs1.iloc[-1]
    d5, d1 = abs(p - e5) / p, abs(p - e1) / p
    prev = rs1.iloc[-6:-1]
    cross = (r1 > 50 and prev.min() <= 50) if s == 1 else (r1 < 50 and prev.max() >= 50)
    last2 = m1.iloc[-3:-1]
    brk = p > last2.h.max() if s == 1 else p < last2.l.min()
    not_stretched = (lambda r: r < HI) if s == 1 else (lambda r: r > LO)
    setup = [
        (True, f'1H: {side} bias (price {up} EMA50, RSI {rh:.0f})'),
        (s * (p - e200) > 0, f'1H trend: price {up} EMA{TREND_N} ({e200:,.0f})'),
        (s * (p - e5) > 0 and d5 <= NEAR5, f'5m: {up} EMA50 and near it ({d5 * 100:.2f}%, max {NEAR5 * 100:.1f}%)'),
        (not_stretched(r5), f'5m RSI {r5:.0f} not stretched'),
        (s * (p - e1) > 0 and d1 <= NEAR1, f'1m: {up} EMA50 and near it ({d1 * 100:.2f}%, max {NEAR1 * 100:.2f}%)'),
        (not_stretched(r1), f'1m RSI {r1:.0f} not stretched'),
    ]
    trig = (bool(cross or brk), '1m trigger: RSI back over 50 or close beyond last 2 candles')
    out['items'] = setup + [trig]
    if not all(ok for ok, _ in setup):
        return out
    if not trig[0]:
        out['watch'] = True
        return out
    swing = float(m1.l.iloc[-10:].min()) if s == 1 else float(m1.h.iloc[-10:].max())
    sl = swing - BUF * p if s == 1 else swing + BUF * p
    risk = abs(p - sl)
    if MIN_RISK * p <= risk <= MAX_RISK * p:
        out['sig'] = dict(side=side, entry=p, sl=sl, tp=p + s * RR * risk, risk=risk,
                          time=str(m1.time.iloc[-1]), rh=float(rh), r5=float(r5), r1=float(r1))
    else:
        out['items'].append((False, f'Risk {risk:,.0f} outside {MIN_RISK * p:,.0f}-{MAX_RISK * p:,.0f}'))
    return out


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


def cooled(state, side, now):
    t = state.get('cool_' + side)
    if not t:
        return True
    return (now - dt.datetime.fromisoformat(t)).total_seconds() > COOLDOWN_MIN * 60


def check_exits(state, m1, ev, now):
    '''Walk 1m candles since each entry: 1R -> move SL to breakeven, then TP or SL hit. Also warn on 1H bias flip.'''
    keep = []
    for t in state.get('open', []):
        s = 1 if t['side'] == 'BUY' else -1
        t0 = pd.Timestamp(t['time'])
        if (pd.Timestamp(now) - t0).total_seconds() > MAX_AGE_H * 3600 or t0 < m1.time.iloc[0]:
            tg(f"BTC {t['side']} (entry {t['entry']:,.0f}) timed out - no TP/SL hit in {MAX_AGE_H}h. Close it manually if still open.")
            continue
        closed = False
        for _, c in m1[m1.time > t0].iterrows():
            hit_sl = (c.l <= t['sl']) if s == 1 else (c.h >= t['sl'])
            hit_tp = (c.h >= t['tp']) if s == 1 else (c.l <= t['tp'])
            if hit_sl:
                if t['be']:
                    tg(f"BTC {t['side']} EXIT at breakeven {t['sl']:,.0f} (0R). Trade closed.")
                else:
                    tg(f"BTC {t['side']} EXIT - stop loss hit at {t['sl']:,.0f} (-1R). Trade closed.")
                    state['sl_today'] = state.get('sl_today', 0) + 1
                    if state['sl_today'] == MAX_SL_DAY:
                        tg(f'Daily loss limit reached ({MAX_SL_DAY} stop-losses). No new BTC signals until 00:00 UTC.')
                closed = True
                break
            if hit_tp:
                tg(f"BTC {t['side']} EXIT - take profit hit at {t['tp']:,.0f} (+{RR}R). Trade closed.")
                closed = True
                break
            one_r = t['entry'] + s * t['risk']
            if not t['be'] and ((c.h >= one_r) if s == 1 else (c.l <= one_r)):
                t['be'] = True
                t['sl'] = t['entry']
                tg(f"BTC {t['side']}: price reached +1R ({one_r:,.0f}). Move SL to entry {t['entry']:,.0f}. TP still {t['tp']:,.0f}.")
        if closed:
            continue
        if ev['side'] and ev['side'] != t['side'] and not t.get('warned'):
            t['warned'] = True
            tg(f"BTC: 1H bias flipped to {ev['side']}. Consider closing your {t['side']} (entry {t['entry']:,.0f}).")
        keep.append(t)
    state['open'] = keep


def main():
    if '--test' in sys.argv:
        m1 = candles('1min')
        age = (dt.datetime.now(dt.timezone.utc) - m1.time.iloc[-1].to_pydatetime()).total_seconds() / 60
        tg(f'BTC bot v4 connected. Last closed 1m candle {m1.time.iloc[-1]:%H:%M} UTC ({age:.0f} min ago), close {m1.c.iloc[-1]:,.0f}.')
        return
    state = load_state()
    now = dt.datetime.now(dt.timezone.utc)
    today = now.strftime('%Y-%m-%d')
    if state.get('day') != today:
        state['day'] = today
        state['sl_today'] = 0
    try:
        m1 = candles('1min')
        age = (now - m1.time.iloc[-1].to_pydatetime()).total_seconds() / 60
        if age > 5:
            print('Stale data')
            return
        m5 = candles('5min')
        ev = evaluate(candles('1h'), m5, m1)
        check_exits(state, m1, ev, now)
        sg = ev['sig']
        live = in_session(now)
        if sg and live and state.get('last') != sg['time'] and cooled(state, sg['side'], now) \
                and len(state.get('open', [])) < MAX_OPEN and state.get('sl_today', 0) < MAX_SL_DAY:
            state['last'] = sg['time']
            state['cool_' + sg['side']] = now.isoformat()
            state.setdefault('open', []).append(dict(side=sg['side'], entry=sg['entry'], sl=sg['sl'], tp=sg['tp'],
                                                    risk=sg['risk'], time=sg['time'], be=False))
            tg(NL.join([
                f"BTC {sg['side']} ENTRY (1m scalp)",
                f"Entry {sg['entry']:,.0f}",
                f"SL {sg['sl']:,.0f}",
                f"TP {sg['tp']:,.0f} ({RR}R)",
                f"Risk {sg['risk']:,.0f} USD per BTC",
                f"RSI 1H {sg['rh']:.0f} | 5m {sg['r5']:.0f} | 1m {sg['r1']:.0f}",
                f"Size = (account x {RISK_PCT}%) / {sg['risk']:,.0f}",
                'At +1R I will tell you to move SL to entry. Demo first.']))
        elif ev['watch'] and live:
            key = ev['side'] + ' ' + str(m5.time.iloc[-1])
            if state.get('watch') != key:
                state['watch'] = key
                tg(NL.join([f"BTC WATCH {ev['side']} - setup forming at {ev['price']:,.0f}"]
                           + [(OK if ok else NO) + t for ok, t in ev['items']]
                           + ['Waiting for the 1m trigger.']))
        else:
            print('No new signal')
    except Exception as e:
        print('error:', e)
    finally:
        save_state(state)


if __name__ == '__main__':
    main()
