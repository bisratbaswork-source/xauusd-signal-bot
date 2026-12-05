'''
BTC/USD signal bot (signals only, no orders) - aggressive learning version v2.
1H bias -> 15m pullback to EMA50 -> 5m trigger. Sends ENTRY (with SL/TP) and EXIT alerts (1R move-to-breakeven, TP hit, SL hit, bias flip).
Data: Coinbase public candles (no API key). Alerts: Telegram. Runs once per call (GitHub Actions cron).
BTC trades 24/7, so alerts are always on.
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

# Aggressive settings (fractions of price, so they scale with BTC)
NEAR15, NEAR5 = 0.010, 0.005    # max distance from EMA50 on 15m / 5m (1.0% / 0.5%)
BUF = 0.001                     # stop buffer beyond the swing (0.1%)
RR = 2.5                        # reward:risk (bigger target than before)
RISK_PCT = 2                    # suggested risk per trade, % of account
MIN_RISK, MAX_RISK = 0.0015, 0.02    # skip if stop is tighter than 0.15% or wider than 2%
HI, LO = 80, 20                 # RSI 'stretched' limits
COOLDOWN_MIN = 15               # minutes between signals on the same side
MAX_OPEN = 3                    # max signals tracked at once
MAX_AGE_H = 24                  # drop a trade after this many hours
GRAN = {'5min': 300, '15min': 900, '1h': 3600}
OK, NO = '✅ ', '❌ '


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


def evaluate(h1, m15, m5):
    '''Returns side, checklist, signal (all rules pass) or watch (all but the 5m trigger pass).'''
    p = float(m5.c.iloc[-1])
    e1, r1 = ema(h1.c).iloc[-1], rsi(h1.c).iloc[-1]
    out = dict(price=p, side=None, items=[], sig=None, watch=False)
    if p > e1 and r1 > 40:
        s = 1
    elif p < e1 and r1 < 60:
        s = -1
    else:
        out['items'].append((False, f'1H: no clear bias (price {p:,.0f}, EMA50 {e1:,.0f}, RSI {r1:.0f})'))
        return out
    side = 'BUY' if s == 1 else 'SELL'
    up = 'above' if s == 1 else 'below'
    out['side'] = side
    e15, r15 = ema(m15.c).iloc[-1], rsi(m15.c).iloc[-1]
    e5 = ema(m5.c).iloc[-1]
    rs5 = rsi(m5.c)
    r5 = rs5.iloc[-1]
    d15, d5 = abs(p - e15) / p, abs(p - e5) / p
    prev = rs5.iloc[-6:-1]
    cross = (r5 > 50 and prev.min() <= 50) if s == 1 else (r5 < 50 and prev.max() >= 50)
    last2 = m5.iloc[-3:-1]
    brk = p > last2.h.max() if s == 1 else p < last2.l.min()
    not_stretched = (lambda r: r < HI) if s == 1 else (lambda r: r > LO)
    setup = [
        (True, f'1H: {side} bias (price {up} EMA50, RSI {r1:.0f})'),
        (s * (p - e15) > 0 and d15 <= NEAR15, f'15m: {up} EMA50 and near it ({d15 * 100:.2f}%, max {NEAR15 * 100:.1f}%)'),
        (not_stretched(r15), f'15m RSI {r15:.0f} not stretched'),
        (s * (p - e5) > 0 and d5 <= NEAR5, f'5m: {up} EMA50 and near it ({d5 * 100:.2f}%, max {NEAR5 * 100:.1f}%)'),
        (not_stretched(r5), f'5m RSI {r5:.0f} not stretched'),
    ]
    trig = (bool(cross or brk), '5m trigger: RSI back over 50 or close beyond last 2 candles')
    out['items'] = setup + [trig]
    if not all(ok for ok, _ in setup):
        return out
    if not trig[0]:
        out['watch'] = True
        return out
    swing = float(m5.l.iloc[-8:].min()) if s == 1 else float(m5.h.iloc[-8:].max())
    sl = swing - BUF * p if s == 1 else swing + BUF * p
    risk = abs(p - sl)
    if MIN_RISK * p <= risk <= MAX_RISK * p:
        out['sig'] = dict(side=side, entry=p, sl=sl, tp=p + s * RR * risk, risk=risk,
                          time=str(m5.time.iloc[-1]), r1=float(r1), r15=float(r15), r5=float(r5))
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


def check_exits(state, m5, ev, now):
    '''Walk 5m candles since each entry: 1R -> move SL to breakeven, then TP or SL hit. Also warn on 1H bias flip.'''
    keep = []
    for t in state.get('open', []):
        s = 1 if t['side'] == 'BUY' else -1
        t0 = pd.Timestamp(t['time'])
        if (pd.Timestamp(now) - t0).total_seconds() > MAX_AGE_H * 3600 or t0 < m5.time.iloc[0]:
            tg(f"BTC {t['side']} (entry {t['entry']:,.0f}) timed out - no TP/SL hit in {MAX_AGE_H}h. Close it manually if still open.")
            continue
        closed = False
        for _, c in m5[m5.time > t0].iterrows():
            hit_sl = (c.l <= t['sl']) if s == 1 else (c.h >= t['sl'])
            hit_tp = (c.h >= t['tp']) if s == 1 else (c.l <= t['tp'])
            if hit_sl:
                if t['be']:
                    tg(f"BTC {t['side']} EXIT at breakeven {t['sl']:,.0f} (0R). Trade closed.")
                else:
                    tg(f"BTC {t['side']} EXIT - stop loss hit at {t['sl']:,.0f} (-1R). Trade closed.")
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
        m5 = candles('5min')
        age = (dt.datetime.now(dt.timezone.utc) - m5.time.iloc[-1].to_pydatetime()).total_seconds() / 60
        tg(f'BTC bot v2 connected. Last closed 5m candle {m5.time.iloc[-1]:%H:%M} UTC ({age:.0f} min ago), close {m5.c.iloc[-1]:,.0f}.')
        return
    state = load_state()
    now = dt.datetime.now(dt.timezone.utc)
    try:
        m5 = candles('5min')
        age = (now - m5.time.iloc[-1].to_pydatetime()).total_seconds() / 60
        if age > 20:
            print('Stale data')
            return
        m15 = candles('15min')
        ev = evaluate(candles('1h'), m15, m5)
        check_exits(state, m5, ev, now)
        sg = ev['sig']
        if sg and state.get('last') != sg['time'] and cooled(state, sg['side'], now) and len(state.get('open', [])) < MAX_OPEN:
            state['last'] = sg['time']
            state['cool_' + sg['side']] = now.isoformat()
            state.setdefault('open', []).append(dict(side=sg['side'], entry=sg['entry'], sl=sg['sl'], tp=sg['tp'],
                                                    risk=sg['risk'], time=sg['time'], be=False))
            tg(NL.join([
                f"BTC {sg['side']} ENTRY (aggressive)",
                f"Entry {sg['entry']:,.0f}",
                f"SL {sg['sl']:,.0f}",
                f"TP {sg['tp']:,.0f} ({RR}R)",
                f"Risk {sg['risk']:,.0f} USD per BTC",
                f"RSI 1H {sg['r1']:.0f} | 15m {sg['r15']:.0f} | 5m {sg['r5']:.0f}",
                f"Size = (account x {RISK_PCT}%) / {sg['risk']:,.0f}",
                'At +1R I will tell you to move SL to entry. Demo first.']))
        elif ev['watch']:
            key = ev['side'] + ' ' + str(m15.time.iloc[-1])
            if state.get('watch') != key:
                state['watch'] = key
                tg(NL.join([f"BTC WATCH {ev['side']} - setup forming at {ev['price']:,.0f}"]
                           + [(OK if ok else NO) + t for ok, t in ev['items']]
                           + ['Waiting for the 5m trigger.']))
        else:
            print('No new signal')
    except Exception as e:
        print('error:', e)
    finally:
        save_state(state)


if __name__ == '__main__':
    main()
