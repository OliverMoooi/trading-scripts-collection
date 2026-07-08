"""
gold_bot.py — XAUUSD M15 Institutional SMC Trading Bot
Powered by MetaTrader5 + FreeLLMAPI Router
"""

import os
import sys
import csv
import json
import time
import logging
import datetime
from datetime import timezone, timedelta
import urllib.request
import xml.etree.ElementTree as ET

import MetaTrader5 as mt5
import pandas as pd
import feedparser
from dotenv import load_dotenv
from openai import OpenAI

# ── Terminal Encoding Fix ────────────────────────────────────────────────────
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# ── Load Environment Variables ───────────────────────────────────────────────
load_dotenv()
FREELLMAPI_KEY = os.getenv("FREELLMAPI_KEY", "freellmapi-83a18322860d5cabde8b4352d022e8b4de19459a75c031e5")
FREELLMAPI_BASE_URL = os.getenv("FREELLMAPI_BASE_URL", "http://localhost:3001/v1")

# MetaTrader 5 Credentials
MT5_LOGIN = os.getenv("MT5_LOGIN")
MT5_PASSWORD = os.getenv("MT5_PASSWORD")
MT5_SERVER = os.getenv("MT5_SERVER")
MT5_TERMINAL_PATH = os.getenv("MT5_TERMINAL_PATH")

# ── Configuration ────────────────────────────────────────────────────────────
FOREX_PAIRS      = ["EURUSD", "GBPUSD", "AUDUSD"]
GOLD_SYMBOL      = "XAUUSD"
SYMBOL_MAP       = {"XAUUSD": "XAUUSD", "EURUSD": "EURUSD", "GBPUSD": "GBPUSD", "AUDUSD": "AUDUSD"}  # Global mapping for broker suffixes (populated at startup)
SWITCH_THRESHOLD = 200.00
DXY_SYMBOL       = "DXY_M6"
SYMBOL           = "XAUUSD"  # Active symbol (will be set dynamically)
TIMEFRAME       = mt5.TIMEFRAME_M15
RISK_PCT        = 0.02      # 2% of account balance risked per trade
MAGIC           = 202605
CANDLE_MINUTES  = 15
MODEL           = "gemini-2.5-flash-lite"    # Preferred model. FreeLLMAPI falls back if it is rate-limited.


# CSV log file paths
CSV_ANALYSIS_FILE = "gold_analysis.csv"
CSV_TRADES_FILE   = "gold_trades.csv"
CALENDAR_CACHE_FILE = "gold_calendar.json"

# RSS feeds for live financial news (no API key required)
NEWS_FEEDS = [
    "https://feeds.reuters.com/reuters/businessNews",
    "https://feeds.bbci.co.uk/news/business/rss.xml",
    "https://www.investing.com/rss/news.rss",
    "https://finance.yahoo.com/news/rssindex",  # Pulls Bloomberg & general market news
]

# ── Logging Setup ────────────────────────────────────────────────────────────
log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
file_handler  = logging.FileHandler("gold_bot.log", encoding="utf-8")
console_handler = logging.StreamHandler(sys.stdout)
for h in (file_handler, console_handler):
    h.setFormatter(log_formatter)

log = logging.getLogger("gold_bot")
log.setLevel(logging.INFO)
log.addHandler(file_handler)
log.addHandler(console_handler)

# ── OpenAI Client (via FreeLLMAPI Router) ────────────────────────────────────
client = OpenAI(
    api_key=FREELLMAPI_KEY,
    base_url=FREELLMAPI_BASE_URL
)

# ── Rate-limit state ─────────────────────────────────────────────────────────
_last_ai_response: str | None = None   # cache of last successful AI JSON
_last_ai_price: float | None = None    # price when cached signal was generated
_daily_request_count: int = 0
_daily_count_date: datetime.date | None = None


# ════════════════════════════════════════════════════════════════════════════
# CSV LOGGING
# ════════════════════════════════════════════════════════════════════════════

ANALYSIS_HEADERS = [
    "timestamp", "price", "ema20", "ema50", "atr14",
    "swing_high", "swing_low", "trend",
    "ai_action", "ai_sl", "ai_tp", "ai_reason",
]

TRADE_HEADERS = [
    "timestamp", "action", "entry_price", "sl", "tp",
    "lots", "result", "retcode", "balance_before",
]


def init_csv_files() -> None:
    """Create CSV files with headers if they don't already exist."""
    for filepath, headers in [
        (CSV_ANALYSIS_FILE, ANALYSIS_HEADERS),
        (CSV_TRADES_FILE,   TRADE_HEADERS),
    ]:
        if not os.path.exists(filepath):
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(headers)
            log.info(f"Created CSV log: {filepath}")


def log_analysis_to_csv(summary: dict, ai_action: str,
                        ai_sl: float, ai_tp: float, ai_reason: str) -> None:
    """Append one row per candle cycle to gold_analysis.csv."""
    row = [
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        summary["current_price"],
        summary["ema20"],
        summary["ema50"],
        summary["atr14"],
        summary["swing_high_20"],
        summary["swing_low_20"],
        summary["trend"],
        ai_action,
        ai_sl,
        ai_tp,
        ai_reason.replace("\n", " "),   # flatten multi-line reasons
    ]
    with open(CSV_ANALYSIS_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def log_trade_to_csv(action: str, entry: float, sl: float, tp: float,
                     lots: float, result: str, retcode: int = 0) -> None:
    """Append one row per trade attempt to gold_trades.csv."""
    account  = mt5.account_info()
    balance  = account.balance if account else 0.0
    row = [
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        action,
        entry,
        sl,
        tp,
        lots,
        result,
        retcode,
        balance,
    ]
    with open(CSV_TRADES_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════

def fetch_live_news(max_headlines: int = 6) -> str:
    """Fetch recent financial headlines from RSS feeds. Falls back gracefully."""
    headlines = []
    for url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:3]:
                headlines.append(f"  • {entry.title}")
            if len(headlines) >= max_headlines:
                break
        except Exception:
            continue

    if not headlines:
        return "  (Live news unavailable at this time.)"
    return "\n".join(headlines[:max_headlines])


def fetch_economic_calendar() -> list:
    """
    Fetch scheduled high/medium impact USD economic events for the week.
    Caches the parsed events to gold_calendar.json to avoid rate limits (HTTP 429).
    Only fetches from web if cache is older than 2 hours.
    """
    now_utc = datetime.datetime.now(timezone.utc)
    
    # ── Try reading from local cache file first ──────────────────────────
    cache_exists = os.path.exists(CALENDAR_CACHE_FILE)
    if cache_exists:
        try:
            mtime = os.path.getmtime(CALENDAR_CACHE_FILE)
            cache_age_hours = (time.time() - mtime) / 3600.0
            if cache_age_hours < 2.0:
                with open(CALENDAR_CACHE_FILE, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                
                # Parse datetime strings back into datetime objects
                events = []
                for ev in cached_data:
                    ev_time = datetime.datetime.fromisoformat(ev["time_utc"])
                    # Exclude events older than 6 hours
                    if ev_time >= now_utc - timedelta(hours=6):
                        events.append({
                            "title": ev["title"],
                            "impact": ev["impact"],
                            "time_utc": ev_time
                        })
                return events
        except Exception as e:
            log.warning(f"Failed to read economic calendar cache: {e}")

    # ── Fetch from web (faireconomy XML feed) ───────────────────────────
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    events = []
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as response:
            xml_data = response.read()
        
        root = ET.fromstring(xml_data)
        
        # Prepare cache list
        cache_list = []
        for event in root.findall('event'):
            title = event.find('title').text or "Unknown"
            country = event.find('country').text or "Unknown"
            date_str = event.find('date').text or ""
            time_str = event.find('time').text or ""
            impact = event.find('impact').text or "Low"
            
            if country in ('USD', 'ALL') and impact in ('High', 'Medium'):
                if not time_str or time_str.lower() in ('all day', 'tentative'):
                    continue
                try:
                    dt_str = f"{date_str} {time_str}"
                    event_dt = datetime.datetime.strptime(dt_str, "%m-%d-%Y %i:%M%p")
                    event_dt = event_dt.replace(tzinfo=timezone.utc)
                    
                    # Store everything in the week file cache
                    cache_list.append({
                        "title": title,
                        "impact": impact,
                        "time_utc": event_dt.isoformat()
                    })
                    
                    # Filter for active events
                    if event_dt >= now_utc - timedelta(hours=6):
                        events.append({
                            "title": title,
                            "impact": impact,
                            "time_utc": event_dt
                        })
                except Exception:
                    continue
                    
        # Write to cache file
        with open(CALENDAR_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_list, f, indent=2)
            
    except Exception as e:
        log.warning(f"Could not fetch economic calendar: {e}")
        # Fallback to expired cache if web request fails
        if cache_exists:
            try:
                with open(CALENDAR_CACHE_FILE, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                events = []
                for ev in cached_data:
                    ev_time = datetime.datetime.fromisoformat(ev["time_utc"])
                    if ev_time >= now_utc - timedelta(hours=6):
                        events.append({
                            "title": ev["title"],
                            "impact": ev["impact"],
                            "time_utc": ev_time
                        })
                return events
            except Exception:
                pass
                
    return events


def get_market_data(symbol: str, n_candles: int = 60):
    """
    Fetch OHLCV candles and compute:
      - EMA 20 & 50 on M15  (short-term trend filter)
      - EMA 20 & 50 on H1   (higher-timeframe trend filter — primary bias)
      - ATR 14               (volatility / SL sizing reference)
      - Swing High/Low over last 20 bars (liquidity levels)
      - Momentum: direction of last 3 candles

    Returns (candle_string, h1_candle_string, summary_dict) or (None, None, None) on failure.
    """
    rates = mt5.copy_rates_from_pos(symbol, TIMEFRAME, 0, n_candles)
    if rates is None or len(rates) == 0:
        return None, None, None

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')

    # M15 EMAs
    df['ema20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()

    # True Range & ATR(14)
    df['prev_close'] = df['close'].shift(1)
    df['tr'] = df.apply(
        lambda r: max(
            r['high'] - r['low'],
            abs(r['high'] - r['prev_close']),
            abs(r['low']  - r['prev_close'])
        ), axis=1
    )
    df['atr14'] = df['tr'].rolling(14).mean()

    # Swing High / Low (last 20 candles)
    recent     = df.tail(20)
    swing_high = recent['high'].max()
    swing_low  = recent['low'].min()

    # H1 trend and candles — fetch 60 H1 candles for calculation and history
    h1_trend = "UNKNOWN"
    h1_candle_str = ""
    try:
        h1_rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, 60)
        if h1_rates is not None and len(h1_rates) >= 50:
            h1_df = pd.DataFrame(h1_rates)
            h1_df['time'] = pd.to_datetime(h1_df['time'], unit='s')
            h1_df['ema20'] = h1_df['close'].ewm(span=20, adjust=False).mean()
            h1_df['ema50'] = h1_df['close'].ewm(span=50, adjust=False).mean()
            h1_last = h1_df.iloc[-1]
            h1_trend = "BULLISH" if h1_last['ema20'] > h1_last['ema50'] else "BEARISH"
            h1_candle_str = (
                h1_df[['time', 'open', 'high', 'low', 'close']]
                .tail(10)
                .to_string(index=False)
            )
    except Exception as e:
        log.warning(f"Could not compute H1 trend and candles: {e}")

    # 3-candle momentum: count bullish vs bearish candles in last 3 bars
    last3 = df.tail(3)
    bull_candles = int((last3['close'] > last3['open']).sum())
    bear_candles = 3 - bull_candles
    if bull_candles >= 2:
        momentum = "BULLISH"
    elif bear_candles >= 2:
        momentum = "BEARISH"
    else:
        momentum = "MIXED"

    info = mt5.symbol_info(symbol)
    decimals = info.digits if info else (2 if "XAU" in symbol else 5)

    last = df.iloc[-1]
    summary = {
        "symbol"        : symbol,
        "current_price" : round(float(last['close']),  decimals),
        "ema20"         : round(float(last['ema20']),   decimals),
        "ema50"         : round(float(last['ema50']),   decimals),
        "atr14"         : round(float(last['atr14']),   decimals),
        "swing_high_20" : round(float(swing_high),      decimals),
        "swing_low_20"  : round(float(swing_low),       decimals),
        "trend"         : "BULLISH" if last['ema20'] > last['ema50'] else "BEARISH",
        "h1_trend"      : h1_trend,
        "momentum"      : momentum,
    }

    candle_str = (
        df[['time', 'open', 'high', 'low', 'close']]
        .tail(15)
        .to_string(index=False)
    )
    return candle_str, h1_candle_str, summary


def calculate_lot_size(entry_price: float, sl_price: float, risk_pct: float = RISK_PCT, symbol: str = "XAUUSD") -> float:
    """
    Calculate lot size so that a stop-loss hit costs exactly risk_pct of balance.

    Formula:
        risk_money   = balance * risk_pct
        risk_per_lot = (sl_distance / tick_size) * tick_value
        lots         = risk_money / risk_per_lot
    """
    account = mt5.account_info()
    info    = mt5.symbol_info(symbol)

    if account is None or info is None:
        log.warning("Could not fetch account/symbol info — using minimum lot fallback.")
        return 0.01

    sl_dist = abs(entry_price - sl_price)
    if sl_dist == 0:
        return info.volume_min

    risk_money   = account.balance * risk_pct
    risk_per_lot = (sl_dist / info.trade_tick_size) * info.trade_tick_value

    lots = risk_money / risk_per_lot
    lots = round(lots / info.volume_step) * info.volume_step   # snap to valid step
    lots = max(info.volume_min, min(lots, info.volume_max))    # clamp to broker limits
    return round(lots, 2)


MAX_OPEN_TRADES = 2   # maximum concurrent bot-managed positions

def count_open_positions() -> int:
    """Return the number of bot-managed positions currently open across all symbols."""
    positions = mt5.positions_get()
    if positions is None:
        return 0
    return sum(1 for p in positions if p.magic == MAGIC)


def seconds_to_next_candle() -> int:
    """Seconds remaining until the next M15 candle opens."""
    now     = datetime.datetime.now(timezone.utc)
    elapsed = (now.minute % CANDLE_MINUTES) * 60 + now.second
    remaining = CANDLE_MINUTES * 60 - elapsed
    return max(remaining, 1)   # never return 0


# ════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════
# FREELLMAPI CALL WITH RETRY
# ════════════════════════════════════════════════════════════════════════════

def _call_freellmapi(prompt: str, max_attempts: int = 3) -> str | None:
    """
    Call FreeLLMAPI (OpenAI-compatible local proxy) with automatic routing.
    If it fails, retries up to max_attempts.
    Returns the response text, or None on failure.
    """
    global _last_ai_response, _last_ai_price

    messages = [
        {
            "role": "system",
            "content": (
                "You are an Institutional SMC (Smart Money Concepts) Risk Manager for Gold (XAUUSD). "
                "You ONLY respond with valid JSON in this exact format: "
                '{"action": "BUY|SELL|WAIT", "sl": <price>, "tp1": <price>, "tp2": <price>, "conviction": "HIGH|MEDIUM", "reason": "<explanation>"}. '
                "No markdown. No commentary. JSON only."
            )
        },
        {"role": "user", "content": prompt}
    ]

    for attempt in range(1, max_attempts + 1):
        try:
            raw_response = client.chat.completions.with_raw_response.create(
                model=MODEL,
                messages=messages,
                temperature=0.1,
                max_tokens=300,
                timeout=20.0
            )
            response = raw_response.parse()
            text = response.choices[0].message.content.strip()
            routed_via = raw_response.headers.get("x-routed-via") or response.model
            log.info(f"FreeLLMAPI responded OK (Routed via: {routed_via})")
            _last_ai_response = text
            return text
        except Exception as e:
            log.warning(f"FreeLLMAPI attempt {attempt}/{max_attempts} failed: {e}")
            if attempt < max_attempts:
                time.sleep(2)
            else:
                log.error("All FreeLLMAPI routing attempts failed.")

    return None



def _rule_based_signal(summary: dict) -> str:
    """
    Pure rule-based SMC fallback — no API required.

    Logic:
      • BEARISH trend + price in Premium zone (above EMA midpoint) → SELL
      • BULLISH trend + price in Discount zone (below EMA midpoint) → BUY
      • SL = swing_high/low ± 0.5× ATR (clamped so it is always on the correct side of price)
      • TP1 enforces ≥ 1.5:1 RR
      • TP2 enforces ≥ 3.0:1 RR
    """
    symbol      = summary.get("symbol", "XAUUSD")
    info        = mt5.symbol_info(symbol)
    decimals    = info.digits if info else (2 if "XAU" in symbol else 5)

    price       = summary["current_price"]
    ema20       = summary["ema20"]
    ema50       = summary["ema50"]
    atr         = summary["atr14"]
    swing_high  = summary["swing_high_20"]
    swing_low   = summary["swing_low_20"]
    trend       = summary["trend"]
    h1_trend    = summary.get("h1_trend", "UNKNOWN")

    equilibrium = round((ema20 + ema50) / 2, decimals)
    in_premium  = price > equilibrium
    in_discount = price < equilibrium

    action = "WAIT"
    sl = tp1 = tp2 = 0.0
    reason = "Rule-based fallback: No clear SMC setup — price at equilibrium or trend/zone mismatch."

    if trend == "BEARISH" and in_premium and h1_trend != "BULLISH":
        sl      = round(max(swing_high, price) + 0.5 * atr, decimals)
        sl_dist = abs(price - sl)
        if sl_dist > 0:
            tp1     = round(price - 1.5 * sl_dist, decimals)
            tp2     = round(price - 3.0 * sl_dist, decimals)
            action = "SELL"
            reason = (
                f"Rule-based fallback (API offline): BEARISH trend. "
                f"Price {price} above equilibrium {equilibrium} (Premium). "
                f"SL at {sl}, TP1 at {tp1} (1.5R), TP2 at {tp2} (3.0R)."
            )

    elif trend == "BULLISH" and in_discount and h1_trend != "BEARISH":
        sl      = round(min(swing_low, price) - 0.5 * atr, decimals)
        sl_dist = abs(price - sl)
        if sl_dist > 0:
            tp1     = round(price + 1.5 * sl_dist, decimals)
            tp2     = round(price + 3.0 * sl_dist, decimals)
            action = "BUY"
            reason = (
                f"Rule-based fallback (API offline): BULLISH trend. "
                f"Price {price} below equilibrium {equilibrium} (Discount). "
                f"SL at {sl}, TP1 at {tp1} (1.5R), TP2 at {tp2} (3.0R)."
            )

    log.info(f"Rule-based signal: {action} | Equilibrium={equilibrium} | {'Premium' if in_premium else 'Discount' if in_discount else 'At EQ'}")
    return json.dumps({
        "action": action,
        "symbol": symbol,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "conviction": "MEDIUM",
        "reason": reason
    })


def _is_cache_valid(cached_json: str, summary: dict) -> bool:
    """
    Validate a cached AI decision against current market conditions.
    Discards the cache if:
      • Trend reversal: Cached SELL + current BULLISH, or Cached BUY + current BEARISH
      • Price drift:    Current price moved > 1×ATR from the price when the signal was cached
    """
    try:
        data   = json.loads(cached_json.strip().replace("```json", "").replace("```", ""))
        action = (data.get("action") or "WAIT").upper()
        trend  = summary.get("trend", "")

        if action == "SELL" and trend == "BULLISH":
            log.warning(
                "Cached SELL rejected — trend has reversed to BULLISH. "
                "Falling back to rule-based engine."
            )
            return False
        if action == "BUY" and trend == "BEARISH":
            log.warning(
                "Cached BUY rejected — trend has reversed to BEARISH. "
                "Falling back to rule-based engine."
            )
            return False

        # Price proximity check: reject if price drifted > 1×ATR from original signal
        if action in ("BUY", "SELL") and _last_ai_price is not None:
            atr = float(summary.get("atr14", 0))
            drift = abs(float(summary["current_price"]) - _last_ai_price)
            if atr > 0 and drift > atr:
                log.warning(
                    f"Cached {action} rejected — price drifted {drift:.2f} "
                    f"(> 1×ATR={atr:.2f}) from cached signal price {_last_ai_price:.2f}. "
                    f"Falling back to rule-based engine."
                )
                return False

        return True
    except Exception:
        # Unparseable cache — don't trust it
        return False


# ════════════════════════════════════════════════════════════════════════════
# TRADE EXECUTION
def check_daily_loss_limit() -> tuple[bool, str]:
    """
    Check the total closed deals today (since 00:00 server time).
    Daily Loss Limit guard has been completely removed per user request.
    """
    return False, ""


def get_recent_trades_summary() -> str:
    """
    Fetch the last 5 closed deals for our MAGIC number from MT5 history.
    Format them into a readable summary string to feed to the AI.
    """
    tick = mt5.symbol_info_tick(GOLD_SYMBOL)
    server_time_now = datetime.datetime.fromtimestamp(tick.time) if tick else datetime.datetime.now()
    from_date = server_time_now - datetime.timedelta(days=3)  # Look back 3 days
    to_date = server_time_now + datetime.timedelta(days=1)
    
    deals = mt5.history_deals_get(from_date, to_date)
    if not deals:
        return "  (No recent trade history found.)"
        
    closed_deals = [d for d in deals if d.magic == MAGIC and d.entry == 1]
    if not closed_deals:
        return "  (No closed trades found for our magic number.)"
        
    # Sort by time descending
    closed_deals.sort(key=lambda x: x.time, reverse=True)
    
    summary_lines = []
    for d in closed_deals[:5]:
        dt = datetime.datetime.fromtimestamp(d.time)
        orig_direction = "BUY" if d.type == 1 else "SELL"
        net_profit = d.profit + d.commission + d.swap
        status = "LOSS" if net_profit < 0 else "PROFIT" if net_profit > 0 else "BE"
        summary_lines.append(
            f"  - Time: {dt.strftime('%Y-%m-%d %H:%M:%S')} Server Time | "
            f"Position: {d.position_id} | Type: {orig_direction} | "
            f"Net: ${net_profit:.2f} | Status: {status}"
        )
        
    return "\n".join(summary_lines)


# ════════════════════════════════════════════════════════════════════════════

def execute_trade(signal_json: str, summary: dict, news_blocked: bool = False, news_blocked_reason: str = "", trade_symbol: str = "XAUUSD") -> None:
    """Parse the AI JSON signal and place a trade or log WAIT."""
    try:
        cleaned = signal_json.strip().replace("```json", "").replace("```", "")
        data    = json.loads(cleaned)
        action  = (data.get("action") or "WAIT").upper()
        reason  = data.get("reason") or ""
        raw_sl  = data.get("sl")
        raw_tp1 = data.get("tp1")
        raw_tp2 = data.get("tp2")
        conviction = (data.get("conviction") or "MEDIUM").upper()

        # Handle WAIT first — null sl/tp is valid when not trading
        if action == "WAIT":
            log.info(f"Verdict: WAIT — {reason}")
            log_analysis_to_csv(summary, "WAIT", raw_sl or 0.0, raw_tp1 or 0.0, reason)
            return

        if action not in ("BUY", "SELL"):
            log.warning(f"Unknown action '{action}' in AI response. Skipping.")
            log_analysis_to_csv(summary, "UNKNOWN", raw_sl or 0.0, raw_tp1 or 0.0, reason)
            return

        # For BUY/SELL, sl/tp are required
        if raw_sl is None or raw_tp1 is None or raw_tp2 is None:
            log.warning(f"AI returned null sl/tp for {action} — skipping. Raw: {signal_json[:200]}")
            return

        ai_sl   = float(raw_sl)
        ai_tp1  = float(raw_tp1)
        ai_tp2  = float(raw_tp2)

        # Log the analysis to CSV (record conservative TP1 as TP for consistency)
        log_analysis_to_csv(summary, action, ai_sl, ai_tp1, reason)

        # ── Daily Loss Limit Guard ───────────────────────────────────────
        daily_loss_blocked, daily_loss_reason = check_daily_loss_limit()
        if daily_loss_blocked:
            log.warning(f"{action} blocked by Daily Loss Limit: {daily_loss_reason}")
            log_trade_to_csv(action, 0, ai_sl, ai_tp1, 0, f"BLOCKED_DAILY_LOSS")
            return



        # Max-positions guard: allow at most MAX_OPEN_TRADES concurrent positions
        open_count = count_open_positions()
        if open_count >= MAX_OPEN_TRADES:
            log.warning(
                f"Signal: {action} — {open_count}/{MAX_OPEN_TRADES} positions already open. Skipping."
            )
            log_trade_to_csv(action, 0, ai_sl, ai_tp1, 0, "SKIPPED_MAX_POSITIONS")
            return
        log.info(f"Open positions: {open_count}/{MAX_OPEN_TRADES} — proceeding with trade on {trade_symbol}.")

        # ── News Guard ───────────────────────────────────────────────────
        if news_blocked:
            log.warning(
                f"{action} blocked by Economic Calendar News Guard. Reason: {news_blocked_reason}"
            )
            log_trade_to_csv(action, 0, ai_sl, ai_tp1, 0, f"BLOCKED_NEWS: {news_blocked_reason}")
            return

        log.info(f"{'='*50}")
        log.info(f"!!! SIGNAL: {action} on {trade_symbol} !!!")
        log.info(f"Conviction: {conviction} | Reason: {reason}")


        tick = mt5.symbol_info_tick(trade_symbol)
        if tick is None:
            log.error(f"Could not retrieve tick data for {trade_symbol}. Trade aborted.")
            log_trade_to_csv(action, 0, ai_sl, ai_tp1, 0, "ABORTED_NO_TICK")
            return

        price  = tick.ask  if action == "BUY" else tick.bid
        sl     = ai_sl
        tp1    = ai_tp1
        tp2    = ai_tp2

        # ── Cap SL distance at 2×ATR ─────────────────────────────────────
        atr_val = float(summary.get("atr14", 0))
        sl_dist = abs(price - sl)
        max_sl_dist = 2.0 * atr_val if atr_val > 0 else sl_dist

        if sl_dist > max_sl_dist and max_sl_dist > 0:
            old_sl = sl
            if action == "BUY":
                sl = round(price - max_sl_dist, 5) if "USD" in trade_symbol else round(price - max_sl_dist, 2)
            else:
                sl = round(price + max_sl_dist, 5) if "USD" in trade_symbol else round(price + max_sl_dist, 2)
            sl_dist = max_sl_dist
            log.warning(
                f"SL clamped from {old_sl} to {sl} — original distance "
                f"{abs(price - old_sl):.5f} exceeded 2×ATR={max_sl_dist:.5f}"
            )

        # ── Validate TP1:SL ratio >= 1.5 and adjust if necessary ──────────
        tp1_dist = abs(tp1 - price)
        if sl_dist > 0 and (tp1_dist / sl_dist) < 1.5:
            log.warning(f"TP1:SL ratio {tp1_dist/sl_dist:.2f} < 1.5. Auto-adjusting TP1 to enforce 1.5:1 RR.")
            if action == "BUY":
                tp1 = round(price + (1.5 * sl_dist), 5) if "USD" in trade_symbol else round(price + (1.5 * sl_dist), 2)
            else:
                tp1 = round(price - (1.5 * sl_dist), 5) if "USD" in trade_symbol else round(price - (1.5 * sl_dist), 2)
            log.info(f"Adjusted TP1 from {ai_tp1} to {tp1}")

        # ── Validate TP2:SL ratio >= 3.0 and adjust if necessary ──────────
        tp2_dist = abs(tp2 - price)
        if sl_dist > 0 and (tp2_dist / sl_dist) < 3.0:
            log.warning(f"TP2:SL ratio {tp2_dist/sl_dist:.2f} < 3.0. Auto-adjusting TP2 to enforce 3.0:1 RR.")
            if action == "BUY":
                tp2 = round(price + (3.0 * sl_dist), 5) if "USD" in trade_symbol else round(price + (3.0 * sl_dist), 2)
            else:
                tp2 = round(price - (3.0 * sl_dist), 5) if "USD" in trade_symbol else round(price - (3.0 * sl_dist), 2)
            log.info(f"Adjusted TP2 from {ai_tp2} to {tp2}")

        # ── Scale risk based on conviction ──────────────────────────────
        risk_pct = 0.02 if conviction == "HIGH" else 0.0075
        volume = calculate_lot_size(price, sl, risk_pct, symbol=trade_symbol)
        log.info(f"Risk assigned: {risk_pct*100:.2f}% | Total volume: {volume} lots (balance {mt5.account_info().balance:.2f})")

        # ── Multi-Target Split Trades Execution ──────────────────────────
        info = mt5.symbol_info(trade_symbol)
        volume_min = info.volume_min if info else 0.01
        volume_step = info.volume_step if info else 0.01

        half_vol = volume / 2
        half_vol = round(half_vol / volume_step) * volume_step
        
        split_trades = []
        if half_vol >= volume_min:
            vol1 = half_vol
            vol2 = round((volume - vol1) / volume_step) * volume_step
            if vol2 >= volume_min:
                split_trades = [
                    {"vol": vol1, "tp": tp1, "comment": "Gemini-SMC-P1"},
                    {"vol": vol2, "tp": tp2, "comment": "Gemini-SMC-P2"}
                ]
            else:
                split_trades = [{"vol": volume, "tp": tp1, "comment": "Gemini-SMC-Single"}]
        else:
            split_trades = [{"vol": volume, "tp": tp1, "comment": "Gemini-SMC-Single"}]

        order_type = mt5.ORDER_TYPE_BUY if action == "BUY" else mt5.ORDER_TYPE_SELL
        
        for trade in split_trades:
            vol = trade["vol"]
            target_tp = trade["tp"]
            comment = trade["comment"]
            
            request = {
                "action"       : mt5.TRADE_ACTION_DEAL,
                "symbol"       : trade_symbol,
                "volume"       : vol,
                "type"         : order_type,
                "price"        : price,
                "sl"           : sl,
                "tp"           : target_tp,
                "magic"        : MAGIC,
                "comment"      : comment,
                "type_time"    : mt5.ORDER_TIME_GTC,
                "type_filling" : mt5.ORDER_FILLING_IOC,
            }

            result = mt5.order_send(request)
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                log.error(f"Trade FAILED ({comment}): retcode={result.retcode} | {result.comment}")
                log_trade_to_csv(action, price, sl, target_tp, vol, f"FAILED_{comment}", result.retcode)
            else:
                log.info(f"SUCCESS ({comment}): {action} {vol} lots @ {price} | SL={sl} | TP={target_tp}")
                log_trade_to_csv(action, price, sl, target_tp, vol, f"SUCCESS_{comment}", result.retcode)
        log.info(f"{'='*50}")

    except json.JSONDecodeError as e:
        log.error(f"JSON parse error: {e} | Raw: {signal_json[:300]}")
    except KeyError as e:
        log.error(f"Missing key in AI response: {e} | Raw: {signal_json[:300]}")
    except ValueError as e:
        log.error(f"Value error: {e}")


def manage_existing_positions() -> None:
    """
    Check all open bot-managed positions and adjust SL to breakeven if rules are met:
    - For runner positions ('Gemini-SMC-P2'), move SL to BE as soon as the price hits the TP1 level.
    - For other positions ('Gemini-SMC-P1', 'Gemini-SMC-Single'), move SL to BE at 75% progress to TP.
    """
    positions = mt5.positions_get()
    if positions is None:
        return

    for pos in positions:
        if pos.magic != MAGIC:
            continue

        ticket = pos.ticket
        entry = pos.price_open
        current_sl = pos.sl
        tp = pos.tp
        pos_type = pos.type  # 0 = BUY, 1 = SELL
        comment = getattr(pos, "comment", "")
        pos_symbol = pos.symbol

        # Avoid modifying if SL is already at or better than entry
        if pos_type == 0:  # BUY
            if current_sl >= entry:
                continue
                
            trigger_be = False
            sl_dist = entry - current_sl
            tp1_level = entry + 1.5 * sl_dist
            
            tick = mt5.symbol_info_tick(pos_symbol)
            if tick is None:
                continue

            if comment == "Gemini-SMC-P2":
                if tick.bid >= tp1_level:
                    trigger_be = True
                    log.info(f"Runner BUY ticket {ticket} ({pos_symbol}) reached TP1 level ({tp1_level:.2f}). Triggering BE.")
            else:
                total_dist = tp - entry
                if total_dist <= 0:
                    continue
                progress = (tick.bid - entry) / total_dist
                if progress >= 0.75:
                    trigger_be = True
                    log.info(f"BUY ticket {ticket} ({pos_symbol}) reached 75% progress ({progress*100:.1f}%). Triggering BE.")

            if trigger_be:
                request = {
                    "action": mt5.TRADE_ACTION_SLTP,
                    "symbol": pos_symbol,
                    "position": ticket,
                    "sl": entry,
                    "tp": tp,
                }
                res = mt5.order_send(request)
                if res.retcode != mt5.TRADE_RETCODE_DONE:
                    log.error(f"Failed to move SL to BE for ticket {ticket} ({pos_symbol}): {res.comment}")
                else:
                    log.info(f"SUCCESS: BUY ticket {ticket} ({pos_symbol}) SL moved to BE @ {entry}")

        elif pos_type == 1:  # SELL
            if current_sl <= entry and current_sl > 0:
                continue
                
            trigger_be = False
            sl_dist = current_sl - entry if current_sl > 0 else 0
            tp1_level = entry - 1.5 * sl_dist
            
            tick = mt5.symbol_info_tick(pos_symbol)
            if tick is None:
                continue

            if comment == "Gemini-SMC-P2":
                if sl_dist > 0 and tick.ask <= tp1_level:
                    trigger_be = True
                    log.info(f"Runner SELL ticket {ticket} ({pos_symbol}) reached TP1 level ({tp1_level:.2f}). Triggering BE.")
            else:
                total_dist = entry - tp
                if total_dist <= 0:
                    continue
                progress = (entry - tick.ask) / total_dist
                if progress >= 0.75:
                    trigger_be = True
                    log.info(f"SELL ticket {ticket} ({pos_symbol}) reached 75% progress ({progress*100:.1f}%). Triggering BE.")

            if trigger_be:
                request = {
                    "action": mt5.TRADE_ACTION_SLTP,
                    "symbol": pos_symbol,
                    "position": ticket,
                    "sl": entry,
                    "tp": tp,
                }
                res = mt5.order_send(request)
                if res.retcode != mt5.TRADE_RETCODE_DONE:
                    log.error(f"Failed to move SL to BE for ticket {ticket} ({pos_symbol}): {res.comment}")
                else:
                    log.info(f"SUCCESS: SELL ticket {ticket} ({pos_symbol}) SL moved to BE @ {entry}")


# ════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ════════════════════════════════════════════════════════════════════════════

def main():
    global _last_ai_price, _last_ai_response, SYMBOL
    
    init_args = {}
    if MT5_TERMINAL_PATH:
        init_args["path"] = MT5_TERMINAL_PATH

    import subprocess
    is_running = False
    try:
        out = subprocess.check_output('tasklist /FI "IMAGENAME eq terminal64.exe"', shell=True).decode()
        if "terminal64.exe" in out:
            is_running = True
    except Exception:
        pass

    if not is_running and MT5_TERMINAL_PATH:
        log.info("MT5 terminal is not running. Launching it manually...")
        subprocess.Popen([MT5_TERMINAL_PATH])
        log.info("Waiting 15 seconds for terminal process to initialize...")
        time.sleep(15)

    log.info(f"Initializing MT5 connection with path: {MT5_TERMINAL_PATH}")
    if not mt5.initialize(**init_args):
        log.error(f"MT5 initialization failed: {mt5.last_error()}")
        sys.exit(1)

    if MT5_LOGIN and MT5_PASSWORD and MT5_SERVER:
        log.info(f"Logging in to account {MT5_LOGIN} on server {MT5_SERVER}...")
        login_success = mt5.login(
            login=int(MT5_LOGIN),
            password=MT5_PASSWORD,
            server=MT5_SERVER
        )
        if not login_success:
            log.error(f"MT5 login failed: {mt5.last_error()}")
            sys.exit(1)
        else:
            log.info("MT5 login successful!")

    global GOLD_SYMBOL, FOREX_PAIRS, SYMBOL_MAP
    # Auto-detect broker symbol names (handles suffixes like .m, .ecn, etc.)
    all_symbols = [s.name for s in mt5.symbols_get()] if mt5.symbols_get() else []
    
    # Resolve GOLD_SYMBOL
    resolved_gold = None
    for s in all_symbols:
        if s.startswith("XAUUSD"):
            resolved_gold = s
            break
    if resolved_gold:
        SYMBOL_MAP["XAUUSD"] = resolved_gold
        GOLD_SYMBOL = resolved_gold
        log.info(f"Resolved Gold Symbol to: {GOLD_SYMBOL}")
    else:
        SYMBOL_MAP["XAUUSD"] = "XAUUSD"
        log.error("Could not find any symbol starting with XAUUSD in MT5!")

    # Resolve FOREX_PAIRS
    for pair in ["EURUSD", "GBPUSD", "AUDUSD"]:
        found = False
        for s in all_symbols:
            if s.startswith(pair):
                SYMBOL_MAP[pair] = s
                found = True
                break
        if not found:
            SYMBOL_MAP[pair] = pair
    log.info(f"Resolved Forex Pairs Mapping: {SYMBOL_MAP}")

    init_csv_files()

    log.info("═" * 60)
    log.info("  AI SMC Trading Bot — Dynamic Multi-Asset Mode")
    log.info(f"  Account: {mt5.account_info().login} | Balance: {mt5.account_info().balance:.2f}")
    log.info(f"  Logging analysis → {CSV_ANALYSIS_FILE}")
    log.info(f"  Logging trades   → {CSV_TRADES_FILE}")
    log.info("═" * 60)

    previous_symbol = None

    try:
        while True:
            account_info = mt5.account_info()
            if account_info is None:
                log.error(f"Could not fetch account info (Error: {mt5.last_error()}). Attempting to re-initialize MT5...")
                mt5.shutdown()
                time.sleep(2)
                
                is_running = False
                try:
                    out = subprocess.check_output('tasklist /FI "IMAGENAME eq terminal64.exe"', shell=True).decode()
                    if "terminal64.exe" in out:
                        is_running = True
                except Exception:
                    pass
                
                if not is_running and MT5_TERMINAL_PATH:
                    log.info("MT5 terminal is not running. Re-launching it manually...")
                    subprocess.Popen([MT5_TERMINAL_PATH])
                    log.info("Waiting 15 seconds for terminal process to initialize...")
                    time.sleep(15)
                else:
                    time.sleep(5)
                
                init_success = mt5.initialize(**init_args)
                if init_success:
                    if MT5_LOGIN and MT5_PASSWORD and MT5_SERVER:
                        login_success = mt5.login(
                            login=int(MT5_LOGIN),
                            password=MT5_PASSWORD,
                            server=MT5_SERVER
                        )
                        if login_success:
                            log.info("MT5 connection and login re-established successfully.")
                            continue
                    else:
                        log.info("MT5 connection re-initialized successfully.")
                        continue
                log.error(f"MT5 re-initialization/login failed: {mt5.last_error()}. Retrying in 25s...")
                time.sleep(25)
                continue

            balance = account_info.balance
            
            # ── Manage existing positions (delayed breakeven check) ──────────
            manage_existing_positions()

            # ── Fetch live news & Economic Calendar (Shared for USD) ─────────
            news  = fetch_live_news()
            today = datetime.date.today().strftime("%B %d, %Y")

            calendar_events = fetch_economic_calendar()
            now_utc = datetime.datetime.now(timezone.utc)
            news_blocked = False
            blocked_reason = ""
            upcoming_news_str = ""

            for ev in calendar_events:
                ev_time = ev["time_utc"]
                diff_min = (ev_time - now_utc).total_seconds() / 60.0
                time_str_display = ev_time.strftime("%H:%M UTC")
                
                upcoming_news_str += f"  • {time_str_display} - {ev['title']} ({ev['impact']} Impact) — in {diff_min:.1f} mins\n"

                # Block trades: 30m before / 15m after High Impact, or 15m before / 5m after Medium Impact
                if ev["impact"] == "High":
                    if -15 <= diff_min <= 30:
                        news_blocked = True
                        blocked_reason = f"High Impact USD news ({ev['title']}) is scheduled at {time_str_display} (in {diff_min:.1f} mins)."
                elif ev["impact"] == "Medium":
                    if -5 <= diff_min <= 15:
                        news_blocked = True
                        blocked_reason = f"Medium Impact USD news ({ev['title']}) is scheduled at {time_str_display} (in {diff_min:.1f} mins)."

            # ── Construct News Warning ───────────────────────────────────
            news_warning = ""
            if news_blocked:
                for ev in calendar_events:
                    ev_time = ev["time_utc"]
                    diff_min = (ev_time - now_utc).total_seconds() / 60.0
                    if ev["impact"] == "High" and -15 <= diff_min <= 30:
                        news_warning = f"\nNote: High Impact Event {ev['title']} is coming up in {diff_min:.1f} minutes. Be extra cautious.\n"
                        break
                    elif ev["impact"] == "Medium" and -5 <= diff_min <= 15:
                        news_warning = f"\nNote: Medium Impact Event {ev['title']} is coming up in {diff_min:.1f} minutes. Be extra cautious.\n"
                        break

            recent_trades_summary = get_recent_trades_summary()

            # Dynamic Symbol Selection
            if balance < SWITCH_THRESHOLD:
                # Forex Basket Phase
                current_symbol = "ForexBasket"
                if current_symbol != previous_symbol:
                    log.info(f"Active Phase: FOREX BASKET SCANNING (< ${SWITCH_THRESHOLD:.2f} threshold).")
                    _last_ai_response = None
                    _last_ai_price = None
                    previous_symbol = current_symbol

                # Scan forex pairs
                forex_data = {}
                for sym in FOREX_PAIRS:
                    mt5.symbol_select(sym, True)
                    c_str, h_str, summ = get_market_data(sym)
                    if c_str:
                        forex_data[sym] = {
                            "candle_str": c_str,
                            "h1_candle_str": h_str,
                            "summary": summ
                        }

                if not forex_data:
                    log.warning("No Forex market data received. Retrying in 60s...")
                    time.sleep(60)
                    continue

                log.info(f"Forex Scan complete. Prices: " + " | ".join([f"{k}={v['summary']['current_price']}" for k, v in forex_data.items()]))

                # Build dynamic prompt for Forex pairs
                pairs_str = ""
                for sym, data in forex_data.items():
                    summ = data["summary"]
                    pairs_str += f"""
=== Technical Summary for {sym} ===
  Current Price  : {summ['current_price']}
  M15 EMA 20     : {summ['ema20']}
  M15 EMA 50     : {summ['ema50']}
  M15 Trend      : {summ['trend']}
  H1 Trend (HTF) : {summ['h1_trend']}  ← Lagging indicator; use price action structure as primary bias
  3-Bar Momentum : {summ['momentum']}  ← direction of last 3 candles
  ATR (14)       : {summ['atr14']}  ← use as SL buffer reference
  Swing High(20) : {summ['swing_high_20']}  ← resistance / liquidity above
  Swing Low (20) : {summ['swing_low_20']}   ← support  / liquidity below

Last 15 M15 Candles for {sym}:
{data['candle_str']}

Last 10 H1 Candles for {sym}:
{data['h1_candle_str']}
--------------------------------------------------
"""

                prompt = f"""
System: You are an Institutional SMC (Smart Money Concepts) Multi-Asset Risk Manager.
Date: {today}
Current Time: {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}

Live Market News:
{news}

Upcoming High/Medium Impact Economic Events (USD):
{upcoming_news_str if upcoming_news_str else "  (No high or medium impact USD events scheduled today.)"}
{news_warning}

Recent Bot Trade History (Last 5 Closed Trades):
{recent_trades_summary}

You are scanning the following currency pairs for the highest probability trade setup: {list(forex_data.keys())}.

{pairs_str}

Task:
1. Enforce Trend Alignment: The M15 trend (EMA20 vs EMA50) and H1 trend must align to establish a directional bias. If both M15 and H1 trends are BULLISH, bias is strictly BULLISH (only consider BUY setups). If both are BEARISH, bias is strictly BEARISH (only consider SELL setups). If they do not align or momentum is mixed, you MUST output "action": "WAIT". Do not trade against the trend or enter when trends conflict.
2. Zone Validation & Exhaustion Guard (Premium vs Discount): Use the Swing High and Swing Low to calculate:
   Zone Value = (Price - Swing Low) / (Swing High - Swing Low)
   - For BUY setups: Price must be in a deep discount zone (Zone Value <= 0.40). If Zone Value > 0.40 (closer to the swing high), it represents exhausted bullish momentum; you MUST output "action": "WAIT" to avoid buying the top.
   - For SELL setups: Price must be in a deep premium zone (Zone Value >= 0.60). If Zone Value < 0.60 (closer to the swing low), it represents exhausted bearish momentum; you MUST output "action": "WAIT" to avoid selling the bottom.
3. Compare the technical structures of EURUSD, GBPUSD, and AUDUSD. Find the single best setup that satisfies trend alignment, discount/premium validation, and has structural confluence (Order Block / Fair Value Gap). If no setup meets these strict rules, output "action": "WAIT".
4. Set the "symbol" parameter in your JSON output to the selected symbol (e.g. "EURUSD"). If action is "WAIT", set "symbol" to null.
5. SL must be placed beyond the nearest Swing High/Low + 0.5× ATR buffer of the selected symbol.
6. SL distance from entry must NOT exceed 2× ATR of the selected symbol. If the ideal SL is further, tighten it.
7. tp1 must enforce a minimum of 1.5:1 Risk-to-Reward ratio.
8. tp2 must enforce an extended target of 3.0:1 or 4.0:1 Risk-to-Reward ratio to ride trend extensions.
9. Set conviction to HIGH if the setup perfectly aligns with the trend and has strong price action momentum, otherwise set it to MEDIUM.

Output ONLY valid JSON — no markdown, no commentary:
{{"action": "BUY|SELL|WAIT", "symbol": "EURUSD|GBPUSD|AUDUSD|null", "sl": <price>, "tp1": <price>, "tp2": <price>, "conviction": "HIGH|MEDIUM", "reason": "<concise explanation>"}}
"""

                # ── Query FreeLLMAPI ─────────────────────────────────────────
                ai_text = _call_freellmapi(prompt)
                parsed_signal = None
                trade_sym = None
                target_summary = None

                if ai_text:
                    try:
                        cleaned = ai_text.strip().replace("```json", "").replace("```", "").strip()
                        parsed_signal = json.loads(cleaned)
                        if not isinstance(parsed_signal, dict) or "action" not in parsed_signal:
                            log.warning("AI response parsed as JSON but lacks 'action' key.")
                            parsed_signal = None
                        elif (parsed_signal.get("action") or "WAIT").upper() in ("BUY", "SELL"):
                            trade_sym = parsed_signal.get("symbol")
                            if trade_sym not in FOREX_PAIRS:
                                log.warning(f"AI selected symbol '{trade_sym}' which is not in our Forex basket. Rejecting trade.")
                                parsed_signal = None
                            elif "sl" not in parsed_signal or "tp1" not in parsed_signal or "tp2" not in parsed_signal:
                                log.warning("AI trade signal lacks sl, tp1, or tp2. Rejecting signal.")
                                parsed_signal = None
                            else:
                                target_summary = forex_data[trade_sym]["summary"]
                    except Exception as e:
                        log.warning(f"Failed to parse or validate AI response JSON: {e} | Raw: {ai_text}")
                        parsed_signal = None

                if parsed_signal:
                    if (parsed_signal.get("action") or "WAIT").upper() == "WAIT":
                        execute_trade(json.dumps(parsed_signal), forex_data["EURUSD"]["summary"], news_blocked=news_blocked, news_blocked_reason=blocked_reason, trade_symbol="EURUSD")
                    else:
                        _last_ai_price = float(target_summary['current_price'])
                        SYMBOL = trade_sym  # Update global for reference
                        execute_trade(json.dumps(parsed_signal), target_summary, news_blocked=news_blocked, news_blocked_reason=blocked_reason, trade_symbol=trade_sym)
                else:
                    # Fallback to cache validation or rule-based fallback on EURUSD
                    log.info("Attempting to use cached AI signal...")
                    cached_valid = False
                    cached_sym = None
                    if _last_ai_response:
                        try:
                            cleaned = _last_ai_response.strip().replace("```json", "").replace("```", "").strip()
                            parsed_cache = json.loads(cleaned)
                            cached_sym = parsed_cache.get("symbol")
                            if cached_sym in forex_data:
                                target_summary = forex_data[cached_sym]["summary"]
                                if _is_cache_valid(_last_ai_response, target_summary) and "action" in parsed_cache:
                                    if (parsed_cache.get("action") or "WAIT").upper() == "WAIT" or ("sl" in parsed_cache and "tp1" in parsed_cache and "tp2" in parsed_cache):
                                        cached_valid = True
                        except Exception:
                            pass

                    if cached_valid:
                        log.info(f"FreeLLMAPI unavailable. Using valid cached AI response for {cached_sym}.")
                        SYMBOL = cached_sym
                        execute_trade(_last_ai_response, target_summary, news_blocked=news_blocked, news_blocked_reason=blocked_reason, trade_symbol=cached_sym)
                    else:
                        log.warning("FreeLLMAPI unavailable/malformed and cache invalid — engaging rule-based SMC fallback on EURUSD.")
                        SYMBOL = "EURUSD"
                        execute_trade(_rule_based_signal(forex_data["EURUSD"]["summary"]), forex_data["EURUSD"]["summary"], news_blocked=news_blocked, news_blocked_reason=blocked_reason, trade_symbol="EURUSD")

            else:
                # Gold Phase (Balance >= 200)
                current_symbol = GOLD_SYMBOL
                if current_symbol != previous_symbol:
                    log.info(f"Active Phase: GOLD (XAUUSD) EXCLUSIVE (Balance ${balance:.2f} >= ${SWITCH_THRESHOLD:.2f}).")
                    _last_ai_response = None
                    _last_ai_price = None
                    previous_symbol = current_symbol

                mt5.symbol_select(GOLD_SYMBOL, True)
                SYMBOL = GOLD_SYMBOL  # Update global

                candle_str, h1_candle_str, summary = get_market_data(GOLD_SYMBOL)

                if candle_str is None:
                    log.warning("No market data received. Retrying in 60s...")
                    time.sleep(60)
                    continue

                log.info(
                    f"Analysis | Price={summary['current_price']} | "
                    f"EMA20={summary['ema20']} | EMA50={summary['ema50']} | "
                    f"ATR={summary['atr14']} | Trend={summary['trend']} | "
                    f"NewsBlocked={news_blocked}"
                )

                prompt = f"""
System: You are an Institutional SMC (Smart Money Concepts) Risk Manager for Gold (XAUUSD).
Date: {today}
Current Time: {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}

Live Market News:
{news}

Upcoming High/Medium Impact Economic Events (USD):
{upcoming_news_str if upcoming_news_str else "  (No high or medium impact USD events scheduled today.)"}
{news_warning}

Recent Bot Trade History (Last 5 Closed Trades):
{recent_trades_summary}

Technical Summary:
  Current Price  : {summary['current_price']}
  M15 EMA 20     : {summary['ema20']}
  M15 EMA 50     : {summary['ema50']}
  M15 Trend      : {summary['trend']}
  H1 Trend (HTF) : {summary['h1_trend']}  ← Lagging indicator; use price action structure as primary bias
  3-Bar Momentum : {summary['momentum']}  ← direction of last 3 candles
  ATR (14)       : {summary['atr14']}  ← use as SL buffer reference
  Swing High(20) : {summary['swing_high_20']}  ← resistance / liquidity above
  Swing Low (20) : {summary['swing_low_20']}   ← support  / liquidity below

Last 10 H1 Candles (Higher Timeframe Trend/Structure):
{h1_candle_str}

Last 15 M15 Candles (Lower Timeframe Entry):
{candle_str}

Task:
1. Enforce Trend Alignment: The M15 trend (EMA20 vs EMA50) and H1 trend must align to establish a directional bias. If both M15 and H1 trends are BULLISH, bias is strictly BULLISH (only consider BUY setups). If both are BEARISH, bias is strictly BEARISH (only consider SELL setups). If they do not align or momentum is mixed, you MUST output "action": "WAIT". Do not trade against the trend or enter when trends conflict.
2. Zone Validation & Exhaustion Guard (Premium vs Discount): Use the Swing High and Swing Low to calculate:
   Zone Value = (Price - Swing Low) / (Swing High - Swing Low)
   - For BUY setups: Price must be in a deep discount zone (Zone Value <= 0.40). If Zone Value > 0.40 (closer to the swing high), it represents exhausted bullish momentum; you MUST output "action": "WAIT" to avoid buying the top.
   - For SELL setups: Price must be in a deep premium zone (Zone Value >= 0.60). If Zone Value < 0.60 (closer to the swing low), it represents exhausted bearish momentum; you MUST output "action": "WAIT" to avoid selling the bottom.
3. Refine the entry by identifying any valid Order Block (OB), Fair Value Gap (FVG), or Liquidity Void within the valid zone. If no setup exists, or if price action is choppy, output "action": "WAIT".
4. Weigh macro news and upcoming USD economic events. Output WAIT if high-impact news is coming up in less than 60 minutes.
5. SL must be placed beyond Gold's nearest Swing High/Low + 0.5× ATR buffer.
6. SL distance from entry must NOT exceed 2× ATR. If the ideal SL is further, tighten it.
7. tp1 is a conservative target enforcing a minimum of 1.5:1 Risk-to-Reward ratio.
8. tp2 is an extended target enforcing a 3.0:1 or 4.0:1 Risk-to-Reward ratio to ride trend extensions.
9. Set conviction to HIGH if the setup perfectly aligns with the HTF trend and has strong price action momentum, otherwise set it to MEDIUM.

Output ONLY valid JSON — no markdown, no commentary:
{{"action": "BUY|SELL|WAIT", "symbol": "XAUUSD", "sl": <price>, "tp1": <price>, "tp2": <price>, "conviction": "HIGH|MEDIUM", "reason": "<concise explanation>"}}
"""

                # ── Query FreeLLMAPI ─────────────────────────────────────────
                ai_text = _call_freellmapi(prompt)
                parsed_signal = None
                if ai_text:
                    try:
                        cleaned = ai_text.strip().replace("```json", "").replace("```", "").strip()
                        parsed_signal = json.loads(cleaned)
                        if not isinstance(parsed_signal, dict) or "action" not in parsed_signal:
                            log.warning("AI response parsed as JSON but lacks 'action' key.")
                            parsed_signal = None
                        elif (parsed_signal.get("action") or "WAIT").upper() in ("BUY", "SELL"):
                            if "sl" not in parsed_signal or "tp1" not in parsed_signal or "tp2" not in parsed_signal:
                                log.warning("AI trade signal lacks sl, tp1, or tp2. Rejecting signal.")
                                parsed_signal = None
                    except Exception as e:
                        log.warning(f"Failed to parse or validate AI response JSON: {e} | Raw: {ai_text}")
                        parsed_signal = None

                if parsed_signal:
                    _last_ai_price = float(summary['current_price'])
                    execute_trade(json.dumps(parsed_signal), summary, news_blocked=news_blocked, news_blocked_reason=blocked_reason, trade_symbol=GOLD_SYMBOL)
                else:
                    log.info("Attempting to use cached AI signal...")
                    cached_valid = False
                    if _last_ai_response:
                        try:
                            cleaned = _last_ai_response.strip().replace("```json", "").replace("```", "").strip()
                            parsed_cache = json.loads(cleaned)
                            if _is_cache_valid(_last_ai_response, summary) and "action" in parsed_cache:
                                if (parsed_cache.get("action") or "WAIT").upper() == "WAIT" or ("sl" in parsed_cache and "tp1" in parsed_cache and "tp2" in parsed_cache):
                                    cached_valid = True
                        except Exception:
                            pass

                    if cached_valid:
                        log.info("FreeLLMAPI unavailable. Using valid cached AI response for Gold.")
                        execute_trade(_last_ai_response, summary, news_blocked=news_blocked, news_blocked_reason=blocked_reason, trade_symbol=GOLD_SYMBOL)
                    else:
                        log.warning("FreeLLMAPI unavailable/malformed and cache invalid — engaging rule-based SMC fallback for Gold.")
                        execute_trade(_rule_based_signal(summary), summary, news_blocked=news_blocked, news_blocked_reason=blocked_reason, trade_symbol=GOLD_SYMBOL)

            # ── Sleep until next M15 candle ─────────────────────────────
            wait = seconds_to_next_candle()
            log.info(f"Sleeping {wait // 60}m {wait % 60}s until next M15 candle...\n")
            time.sleep(wait)

    except KeyboardInterrupt:
        log.info("Bot deactivated by user (Ctrl+C).")
    finally:
        mt5.shutdown()
        log.info("MT5 connection closed.")


if __name__ == "__main__":
    main()
