# XAUUSD Signal Bot (Telegram)

Sends Telegram alerts when XAUUSD meets your rules:
1H bias -> 15m setup -> 5m entry (EMA50 + RSI14). Signals only, no orders.

## Commands (in your Telegram chat with the bot)
- `/status` - price, every rule with a pass/fail mark, last alert, and whether alerts are on.
  The bot checks for commands every 5 minutes, so replies can take up to ~5 min.

## Setup (all doable from a phone browser)
1. **Telegram:** message @BotFather -> /newbot -> copy the token. Send any message to your new bot,
   then open https://api.telegram.org/bot<TOKEN>/getUpdates and copy the number after "chat":{"id":
2. **Twelve Data:** sign up free at twelvedata.com -> Dashboard -> copy your API key (free plan: 800 calls/day).
3. **GitHub:** the files are already in this repo. Keep it **public** (free unlimited Actions minutes; your keys stay hidden in Secrets).
4. Repo -> Settings -> Secrets and variables -> Actions -> add:
   `TWELVEDATA_KEY`, `TG_TOKEN`, `TG_CHAT_ID`
5. Actions tab -> "XAUUSD signals" -> Run workflow. You should get a test message in Telegram.

The workflow runs every 5 minutes. Alerts are only sent Mon-Fri 07:00-17:00 UTC (change `SESSION` in bot.py).
Outside those hours it only answers /status. GitHub may delay runs by a few minutes.

## Rules (edit the numbers at the top of bot.py)
- 1H: price above EMA50 and RSI > 50 = buy bias (below / < 50 = sell)
- 15m: same side of EMA50, within 15 pts, RSI not above 70 (buy) / below 30 (sell)
- 5m: same side of EMA50, within 8 pts, RSI crossed back over 50, candle closes beyond last 3 candles' high/low
- SL beyond last 8 candles' swing (+1 pt), TP = 2R, skipped if risk > 25 pts

## Notes
- No news filter. Avoid NFP, CPI, FOMC yourself.
- Free Twelve Data prices can differ slightly from your Exness/TradingView chart. Confirm on your chart before trading.
- Watch the signals on demo for several weeks first. Not financial advice.
- Pine Script (xauusd_zones.pine) is the TradingView chart overlay for the supply/demand version.
