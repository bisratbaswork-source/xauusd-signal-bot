'''
Pulse Reload signal bot (signals only, no orders).
15m bias (session VWAP + EMA21) -> 5m impulse candle -> pullback into the 38-62% zone -> 1m micro-shift trigger.
New signals only in Asian + New York sessions (UTC). VWAP resets at each session open.
Sends ENTRY (SL/TP1/TP2) and EXIT alerts (TP1 -> move SL to entry, TP2, SL, breakeven, timeout, bias flip).
Data: Coinbase public candles (no API key). Alerts: Telegram. Runs once per call; the workflow loops it every minute.
Optional: set repo variable NEWS_TIMES (UTC, comma separated, e.g. 2026-12-18T13:30,2026-12-18T19:00)
to block new signals 5 minutes before/after major news.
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
STATE = 'pulse_state.json'
NL = chr(10)

IMPULSE_X = 1.5          # impulse candle range >= this x average of previous 10 candles
CLOSE_FRAC = 0.25        # impulse must close in the top/bottom 25% of its range
ZONE_A, ZONE_B = 0.38, 0.62   # reload zone = 38%-62% retracement of the impulse candle
IMPULSE_LOOKBACK = 12    # look for the impulse in the last 12 closed 5m candles (1 hour)
ATR_BUF = 0.2            # stop buffer = 0.2 x 1m ATR beyond the pullback extreme
MAX_RISK_ATR5 = 1.5      # skip if stop is wider than 1.5 x 5m ATR
MIN_RISK = 0.0004        # skip if stop is tighter than 0.04% of price
MIN_ROOM_R = 1.2         # need at least 1.2R of room to the impulse extreme
TP2_R = 2.0              # TP2 = nearer of impulse extreme or 2R
RISK_PCT = 1             # suggested risk per trade, % of account
MAX_TRADES = 3           # max signals per session
MAX_LOSS_STREAK = 2      # pause the session after this many stop-losses in a row
MAX_OPEN = 1
COOLDOWN_MIN = 5
MAX_AGE_H = 2            # drop a trade after this many hours
NEWS_MIN = 5
SESSIONS = ((0, 8), (13, 21))   # UTC hours: Asian 00-08, New York 13-21
GRAN = {'1min': 60, '5min': 300, '15min': 900}


def session_start(now):
    for a, b in SESSIONS:
        if a <= now.hour < b:
            return now.replace(hour=a, minute=0, second=0, microsecond=0)
    return None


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
    return df.reset_index(drop=True)[['time', 'o', 'h', 'l', 'c', 'v']].tail(count).reset_index(drop=True)


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def atr(df, n=14):
    pc = df.c.shift(1)
    tr = pd.concat([df.h - df.l, (df.h - pc).abs(), (df.l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def find_impulse(m5, s):
    '''Index of the most recent impulse candle in direction s (1 long, -1 short), or None.'''
    n = len(m5)
    rngs = m5.h - m5.l
    for i in range(n - 1, max(n - 1 - IMPULSE_LOOKBACK, 10), -1):
        c = m5.iloc[i]
        rng = float(c.h - c.l)
        base = float(rngs.iloc[i - 10:i].mean())
        if rng <= 0 or rng < IMPULSE_X * base:
            continue
        if s == 1 and c.c > c.o and c.c >= c.h - CLOSE_FRAC * rng:
            return i
        if s == -1 and c.c < c.o and c.c <= c.l + CLOSE_FRAC * rng:
            return i
    return None


def evaluate(m15, m5, m1, start):
    '''Returns bias, checklist, signal (all rules pass) or watch (all but the 1m trigger pass).'''
    p = float(m1.c.iloc[-1])
    out = dict(price=p, bias=0, side=None, items=[], sig=None, watch=False)
    items = out['items']
    d = m15[m15.time >= pd.Timestamp(start)]
    if len(d) < 2:
        items.append((False, '15m: session just opened, waiting for VWAP to build'))
        return out
    tpv = (d.h + d.l + d.c) / 3
    vw = (tpv * d.v).cumsum() / d.v.cumsum()
    vwap = float(vw.iloc[-1])
    last8 = (d.c > vw).iloc[-8:]
    flips = int((last8 != last8.shift()).sum()) - 1
    e21 = ema(m15.c, 21)
    up = float(e21.iloc[-1]) > float(e21.iloc[-4])
    dn = float(e21.iloc[-1]) < float(e21.iloc[-4])
    if p > vwap and up:
        s = 1
    elif p < vwap and dn:
        s = -1
    else:
        items.append((False, f'15m: no clear bias (price {p:,.0f}, VWAP {vwap:,.0f})'))
        return out
    side = 'BUY' if s == 1 else 'SELL'
    items.append((True, f"15m: price {'above' if s == 1 else 'below'} session VWAP ({vwap:,.0f}) and EMA21 sloping {'up' if s == 1 else 'down'}"))
    items.append((flips < 3, f'15m: VWAP crossed {flips}x in last 8 candles (need under 3)'))
    if flips >= 3:
        return out
    out['bias'], out['side'] = s, side

    i = find_impulse(m5, s)
    if i is None:
        items.append((False, '5m: no impulse candle (1.5x range, strong close) in the last hour'))
        return out
    c = m5.iloc[i]
    rng = float(c.h - c.l)
    if s == 1:
        ext = float(c.h)
        z_hi, z_lo = ext - ZONE_A * rng, ext - ZONE_B * rng
    else:
        ext = float(c.l)
        z_lo, z_hi = ext + ZONE_A * rng, ext + ZONE_B * rng
    after = m5.iloc[i + 1:]
    broke = bool((after.c < z_lo).any()) if s == 1 else bool((after.c > z_hi).any())
    bigger = bool(((after.h - after.l) >= rng).any())
    items.append((True, f'5m: impulse candle {c.time:%H:%M} UTC (range {rng:,.0f}), reload zone {z_lo:,.0f}-{z_hi:,.0f}'))
    if broke or bigger:
        items.append((False, '5m: pullback broke the zone or printed a bigger candle - setup cancelled'))
        return out

    pb = m1[m1.time >= c.time + pd.Timedelta(minutes=5)]
    if len(pb) < 2:
        items.append((False, '1m: pullback has not started yet'))
        return out
    atr1, atr5 = float(atr(m1).iloc[-1]), float(atr(m5).iloc[-1])
    if s == 1:
        pb_ext, pb_i = float(pb.l.min()), pb.l.idxmin()
        touched = z_lo - ATR_BUF * atr1 <= pb_ext <= z_hi
    else:
        pb_ext, pb_i = float(pb.h.max()), pb.h.idxmax()
        touched = z_lo <= pb_ext <= z_hi + ATR_BUF * atr1
    fresh = (len(m1) - 1 - pb_i) <= 12
    inside = s * (ext - p) > 0
    items.append((touched, f'1m: pullback reached the zone (extreme {pb_ext:,.0f})'))
    items.append((fresh, '1m: pullback extreme is recent (last 12 minutes)'))
    items.append((inside, 'Price is still below the impulse high (not chasing)' if s == 1 else 'Price is still above the impulse low (not chasing)'))
    if not (touched and fresh and inside):
        return out

    last, prev = m1.iloc[-1], m1.iloc[-4:-1]
    if s == 1:
        trig = bool(last.c > last.o and last.c > prev.h.max())
    else:
        trig = bool(last.c < last.o and last.c < prev.l.min())
    items.append((trig, '1m trigger: candle closes beyond the last 3 candles in the trade direction'))
    if not trig:
        out['watch'] = True
        return out

    sl = pb_ext - s * ATR_BUF * atr1
    risk = abs(p - sl)
    room = s * (ext - p)
    ok_risk = MIN_RISK * p <= risk <= MAX_RISK_ATR5 * atr5
    ok_room = room >= MIN_ROOM_R * risk
    items.append((ok_risk, f'Stop distance {risk:,.0f} (allowed {MIN_RISK * p:,.0f}-{MAX_RISK_ATR5 * atr5:,.0f})'))
    items.append((ok_room, f'Room to impulse extreme {room:,.0f} (need {MIN_ROOM_R}R = {MIN_ROOM_R * risk:,.0f})'))
    if ok_risk and ok_room:
        tp2 = p + s * min(room, TP2_R * risk)
        out['sig'] = dict(side=side, entry=p, sl=sl, tp1=p + s * risk, tp2=tp2, risk=risk,
                          r2=abs(tp2 - p) / risk, time=str(m1.time.iloc[-1]), vwap=vwap)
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


def news_blackout(now):
    for x in os.getenv('NEWS_TIMES', '').split(','):
        x = x.strip()
        if not x:
            continue
        try:
            t = dt.datetime.fromisoformat(x)
            if t.tzinfo is None:
                t = t.replace(tzinfo=dt.timezone.utc)
            if abs((now - t).total_seconds()) <= NEWS_MIN * 60:
                return True
        except Exception:
            pass
    return False


def cooled(state, now):
    t = state.get('cool')
    if not t:
        return True
    return (now - dt.datetime.fromisoformat(t)).total_seconds() > COOLDOWN_MIN * 60


def finish(state, r):
    state['r_day'] = round(state.get('r_day', 0.0) + r, 2)
    if r < 0:
        state['loss_streak'] = state.get('loss_streak', 0) + 1
        if state['loss_streak'] >= MAX_LOSS_STREAK:
            tg(f'Pulse Reload: {MAX_LOSS_STREAK} stop-losses in a row this session. No new signals until the next session.')
    else:
        state['loss_streak'] = 0
    return f"Today: {state['r_day']:+.1f}R"


def check_exits(state, m1, ev, now):
    '''Walk 1m candles since each entry. TP1 -> SL to entry, then TP2 or SL. Stop is checked first (conservative).'''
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
            hit_tp1 = (c.h >= t['tp1_price']) if s == 1 else (c.l <= t['tp1_price'])
            hit_tp2 = (c.h >= t['tp2']) if s == 1 else (c.l <= t['tp2'])
            if hit_sl:
                if t['tp1']:
                    tot = finish(state, 0.5)
                    tg(f"BTC {t['side']} EXIT - stopped at entry {t['sl']:,.0f} after TP1 (+0.5R banked). Trade closed. {tot}")
                else:
                    tot = finish(state, -1.0)
                    tg(f"BTC {t['side']} EXIT - stop loss hit at {t['sl']:,.0f} (-1R). Trade closed. {tot}")
                closed = True
                break
            if t['tp1'] and hit_tp2:
                r = 0.5 + 0.5 * t['r2']
                tot = finish(state, r)
                tg(f"BTC {t['side']} EXIT - TP2 hit at {t['tp2']:,.0f} (total +{r:.1f}R). Trade closed. {tot}")
                closed = True
                break
            if not t['tp1'] and hit_tp1:
                t['tp1'] = True
                t['sl'] = t['entry']
                tg(f"BTC {t['side']}: TP1 hit at {t['tp1_price']:,.0f} (+1R). Close HALF now and move SL to entry {t['entry']:,.0f}. TP2 still {t['tp2']:,.0f}.")
        if closed:
            continue
        if ev and ev['bias'] and ev['bias'] != s and not t.get('warned'):
            t['warned'] = True
            tg(f"BTC: 15m bias flipped against your {t['side']} (entry {t['entry']:,.0f}). Consider closing early.")
        keep.append(t)
    state['open'] = keep


def main():
    if '--test' in sys.argv:
        m1 = candles('1min')
        age = (dt.datetime.now(dt.timezone.utc) - m1.time.iloc[-1].to_pydatetime()).total_seconds() / 60
        tg(f'Pulse Reload bot connected. Last closed 1m candle {m1.time.iloc[-1]:%H:%M} UTC ({age:.0f} min ago), close {m1.c.iloc[-1]:,.0f}.')
        return
    state = load_state()
    now = dt.datetime.now(dt.timezone.utc)
    today = now.strftime('%Y-%m-%d')
    if state.get('day') != today:
        state['day'] = today
        state['r_day'] = 0.0
    start = session_start(now)
    if start and state.get('sess') != start.isoformat():
        state['sess'] = start.isoformat()
        state['trades_sess'] = 0
        state['loss_streak'] = 0
    try:
        m1 = candles('1min')
        age = (now - m1.time.iloc[-1].to_pydatetime()).total_seconds() / 60
        if age > 5:
            print('Stale data')
            return
        ev = None
        if start:
            ev = evaluate(candles('15min', 300), candles('5min'), m1, start)
        check_exits(state, m1, ev, now)
        if not ev:
            print('Outside session')
            return
        sg = ev['sig']
        can = (sg and state.get('last') != sg['time'] and not news_blackout(now)
               and state.get('trades_sess', 0) < MAX_TRADES
               and state.get('loss_streak', 0) < MAX_LOSS_STREAK
               and len(state.get('open', [])) < MAX_OPEN and cooled(state, now))
        if can:
            state['last'] = sg['time']
            state['cool'] = now.isoformat()
            state['trades_sess'] = state.get('trades_sess', 0) + 1
            state.setdefault('open', []).append(dict(
                side=sg['side'], entry=sg['entry'], sl=sg['sl'], tp1_price=sg['tp1'], tp1=False,
                tp2=sg['tp2'], r2=sg['r2'], risk=sg['risk'], time=sg['time']))
            tg(NL.join([
                f"BTC {sg['side']} ENTRY - Pulse Reload (1m scalp)",
                f"Entry {sg['entry']:,.0f}",
                f"SL {sg['sl']:,.0f}",
                f"TP1 {sg['tp1']:,.0f} (1R) - close half and move SL to entry",
                f"TP2 {sg['tp2']:,.0f} ({sg['r2']:.1f}R) - close the rest",
                f"Risk {sg['risk']:,.0f} USD per BTC",
                f"Size = (account x {RISK_PCT}%) / {sg['risk']:,.0f}",
                f"Session VWAP {sg['vwap']:,.0f} | signal {state['trades_sess']}/{MAX_TRADES} this session",
                'Demo first.']))
        elif ev['watch'] and not state.get('open') and state.get('loss_streak', 0) < MAX_LOSS_STREAK:
            key = ev['side'] + ' ' + str(m1.time.iloc[-1].floor('5min'))
            if state.get('watch') != key:
                state['watch'] = key
                tg(NL.join([f"BTC WATCH {ev['side']} - Pulse Reload setup forming at {ev['price']:,.0f}"]
                           + [('OK ' if ok else 'NO ') + t for ok, t in ev['items']]
                           + ['Waiting for the 1m trigger.']))
        else:
            print('No new signal')
    except Exception as e:
        print('error:', e)
    finally:
        save_state(state)


if __name__ == '__main__':
    main()
