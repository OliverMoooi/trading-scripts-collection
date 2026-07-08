"""
apex_gold.py — APEX GOLD | Professional XAUUSD Trading Bot
============================================================
Strategy: 5-Layer Multi-Confluence System
  Layer 1: Multi-Timeframe Structural Bias  (Daily + H4 + H1)
  Layer 2: ICT Session Kill Zone Filtering  (London / NY Open)
  Layer 3: Key Level Identification          (Order Blocks, FVG, Fibonacci)
  Layer 4: Entry Trigger Confirmation        (RSI Divergence, Engulfing, BOS)
  Layer 5: Precision Risk Management         (1% risk, ATR trailing, BE auto-move)

AI Layer: OpenRouter (free models) → news sentiment + macro validation

Author: APEX Trading Systems
Version: 1.0.0
"""

import os
import sys
import csv
import json
import time
import math
import logging
import datetime
import urllib.request
import xml.etree.ElementTree as ET
from datetime import timezone, timedelta

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import feedparser
import requests
from dotenv import load_dotenv

# ──────────────────────────────────────────────────────────────────────────────
# ENCODING FIX (Windows terminals)
# ──────────────────────────────────────────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ──────────────────────────────────────────────────────────────────────────────
# ENVIRONMENT
# ──────────────────────────────────────────────────────────────────────────────
load_dotenv()

# OpenRouter API (free tier — no credits needed for free models)
OPENROUTER_API_KEY = os.getenv(
    "OPENROUTER_API_KEY",
    "YOUR_OPENROUTER_API_KEY_HERE"
)
OPENROUTER_BASE    = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL   = "openrouter/free"   # Auto-selects best available free model


# ──────────────────────────────────────────────────────────────────────────────
# STRATEGY CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
SYMBOL           = "XAUUSD"
MAGIC            = 202606          # Unique magic number for this bot
RISK_PCT         = 0.01            # 1% risk per trade (sustainable)
MAX_POSITIONS    = 1               # Max concurrent positions
DAILY_LOSS_LIMIT = 0.03            # 3% account balance → pause for the day

# ── Dynamic Asset Switching ──────────────────────────────────────────────────
GOLD_SYMBOL      = "XAUUSD"
FOREX_PAIRS      = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "EURGBP", "EURJPY", "GBPJPY", "CHFJPY", "CADJPY", "AUDJPY"]
SWITCH_THRESHOLD = 200.0           # Below $200 → trade Forex; above → trade Gold
_active_symbol   = GOLD_SYMBOL     # runtime state (updated in main loop)

# Timeframes
TF_M5    = mt5.TIMEFRAME_M5
TF_M15   = mt5.TIMEFRAME_M15
TF_H1    = mt5.TIMEFRAME_H1
TF_H4    = mt5.TIMEFRAME_H4
TF_D1    = mt5.TIMEFRAME_D1

MAIN_TF     = TF_M15              # Primary execution timeframe
MAIN_MINS   = 15                   # Minutes per main candle

# ICT Kill Zones (UTC times)
KILL_ZONES = [
    {"name": "London Open",  "start": (7, 0),  "end": (9, 0)},
    {"name": "NY Open",      "start": (13, 0), "end": (15, 0)},
    {"name": "London Close", "start": (16, 0), "end": (17, 0)},
]

# News filter: block trades N minutes before / after high-impact events
NEWS_BLOCK_BEFORE_MIN = 30   # block 30m before high-impact
NEWS_BLOCK_AFTER_MIN  = 15   # block 15m after high-impact

# Fibonacci golden pocket
FIB_GOLDEN_LOW  = 0.618
FIB_GOLDEN_HIGH = 0.786

# ATR multipliers
ATR_SL_BUFFER    = 0.3    # SL beyond OB/swing + 0.3×ATR
ATR_MAX_SL_MULT  = 2.0    # Hard cap: SL never wider than 2×ATR
ATR_TRAIL_MULT   = 0.5    # Trail SL at 0.5×ATR from candle extreme

# Risk:Reward targets
RR_TP1 = 1.5     # 50% of position closed here → SL moves to BE
RR_TP2 = 3.0     # Runner target (ATR trailing takes over after TP1)

# CSV log files
CSV_TRADES   = "apex_trades.csv"
CSV_ANALYSIS = "apex_analysis.csv"
CALENDAR_CACHE = "apex_calendar.json"

# RSS news sources (no API key needed)
NEWS_FEEDS = [
    "https://feeds.reuters.com/reuters/businessNews",
    "https://feeds.bbci.co.uk/news/business/rss.xml",
    "https://finance.yahoo.com/news/rssindex",
]


# ──────────────────────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────────────────────
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
_fh  = logging.FileHandler("apex_gold.log", encoding="utf-8")
_ch  = logging.StreamHandler(sys.stdout)
for _h in (_fh, _ch):
    _h.setFormatter(_fmt)

log = logging.getLogger("apex_gold")
log.setLevel(logging.INFO)
log.addHandler(_fh)
log.addHandler(_ch)


# ──────────────────────────────────────────────────────────────────────────────
# CSV INIT
# ──────────────────────────────────────────────────────────────────────────────
TRADE_HEADERS = [
    "timestamp", "action", "entry", "sl", "tp1", "tp2",
    "lots", "rr_tp1", "result", "retcode", "balance_before",
]
ANALYSIS_HEADERS = [
    "timestamp", "price", "session", "mtf_bias",
    "ob_level", "fvg_level", "fib_level",
    "rsi", "bos", "engulfing",
    "signal", "sl", "tp1", "tp2",
    "ai_validated", "reason",
]

def init_csv():
    for path, headers in [(CSV_TRADES, TRADE_HEADERS), (CSV_ANALYSIS, ANALYSIS_HEADERS)]:
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(headers)
            log.info(f"Created: {path}")


def log_trade(action, entry, sl, tp1, tp2, lots, result, retcode=0):
    account = mt5.account_info()
    bal = account.balance if account else 0.0
    row = [
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        action, entry, sl, tp1, tp2, lots,
        round(abs(tp1 - entry) / max(abs(entry - sl), 0.01), 2),
        result, retcode, bal,
    ]
    with open(CSV_TRADES, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def log_analysis(price, session, mtf_bias, ob, fvg, fib, rsi,
                 bos, engulf, signal, sl, tp1, tp2, ai_ok, reason):
    row = [
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        price, session, mtf_bias, ob, fvg, fib,
        round(rsi, 1), bos, engulf,
        signal, sl, tp1, tp2, ai_ok,
        reason.replace("\n", " ")[:200],
    ]
    with open(CSV_ANALYSIS, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


# ──────────────────────────────────────────────────────────────────────────────
# LAYER 2 — SESSION / KILL ZONE
# ──────────────────────────────────────────────────────────────────────────────

def get_active_session() -> tuple[str | None, bool]:
    """
    Returns (session_name, is_kill_zone).
    is_kill_zone = True only during defined London/NY kill zones.
    """
    now_utc = datetime.datetime.now(timezone.utc)
    h, m = now_utc.hour, now_utc.minute

    for kz in KILL_ZONES:
        sh, sm = kz["start"]
        eh, em = kz["end"]
        start_mins = sh * 60 + sm
        end_mins   = eh * 60 + em
        now_mins   = h  * 60 + m
        if start_mins <= now_mins < end_mins:
            return kz["name"], True

    # Label non-kill-zone sessions for logging
    if 0 <= h < 7:
        return "Asian Session", False
    elif 7 <= h < 16:
        return "European Session (Outside KZ)", False
    elif 16 <= h < 21:
        return "NY Afternoon", False
    else:
        return "Off-Hours", False


# ──────────────────────────────────────────────────────────────────────────────
# DATA ENGINE
# ──────────────────────────────────────────────────────────────────────────────

def fetch_ohlcv(symbol: str, tf: int, n: int) -> pd.DataFrame | None:
    """Fetch n candles for a given timeframe and return as DataFrame."""
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, n)
    if rates is None or len(rates) < 10:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Compute ATR for the last `period` candles."""
    df = df.copy()
    df["prev_close"] = df["close"].shift(1)
    df["tr"] = df.apply(
        lambda r: max(
            r["high"] - r["low"],
            abs(r["high"] - r.get("prev_close", r["close"])),
            abs(r["low"]  - r.get("prev_close", r["close"]))
        ), axis=1
    )
    return float(df["tr"].rolling(period).mean().iloc[-1])


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Standard Wilder RSI."""
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def get_all_timeframe_data(symbol: str) -> dict | None:
    """
    Fetches and returns OHLCV DataFrames for D1, H4, H1, M15, M5.
    Returns None if any critical timeframe is unavailable.
    """
    data = {}
    specs = {
        "D1":  (TF_D1,  60),
        "H4":  (TF_H4,  60),
        "H1":  (TF_H1,  100),
        "M15": (TF_M15, 100),
        "M5":  (TF_M5,  60),
    }
    for name, (tf, n) in specs.items():
        df = fetch_ohlcv(symbol, tf, n)
        if df is None:
            log.warning(f"Failed to fetch {name} data for {symbol}")
            if name in ("H1", "M15"):   # critical timeframes
                return None
        else:
            # Compute EMAs on each timeframe
            df["ema21"] = compute_ema(df["close"], 21)
            df["ema50"] = compute_ema(df["close"], 50)
            df["rsi14"] = compute_rsi(df["close"], 14)
            data[name] = df
    return data


# ──────────────────────────────────────────────────────────────────────────────
# LAYER 1 — MULTI-TIMEFRAME STRUCTURAL BIAS
# ──────────────────────────────────────────────────────────────────────────────

def get_mtf_bias(data: dict) -> str:
    """
    Returns 'BULLISH', 'BEARISH', or 'NEUTRAL'.
    Requires H1 and M15 to agree. D1 and H4 are used as additional filters.
    """
    scores = {"BULLISH": 0, "BEARISH": 0}

    for tf_name, weight in [("D1", 3), ("H4", 2), ("H1", 2), ("M15", 1)]:
        df = data.get(tf_name)
        if df is None or len(df) < 2:
            continue
        last = df.iloc[-1]
        # EMA21 vs EMA50 bias
        if last["ema21"] > last["ema50"]:
            scores["BULLISH"] += weight
        else:
            scores["BEARISH"] += weight

        # Price above/below EMA21
        if last["close"] > last["ema21"]:
            scores["BULLISH"] += 1
        else:
            scores["BEARISH"] += 1

    # Need strong consensus to trade
    total = scores["BULLISH"] + scores["BEARISH"]
    if total == 0:
        return "NEUTRAL"

    bull_ratio = scores["BULLISH"] / total
    if bull_ratio >= 0.65:
        return "BULLISH"
    elif bull_ratio <= 0.35:
        return "BEARISH"
    return "NEUTRAL"


def detect_structure(df: pd.DataFrame, lookback: int = 20) -> dict:
    """
    Identifies recent swing highs/lows and whether we have
    a Higher High/Low (uptrend) or Lower High/Low (downtrend) structure.
    """
    recent = df.tail(lookback)
    swing_high = float(recent["high"].max())
    swing_low  = float(recent["low"].min())
    midpoint   = (swing_high + swing_low) / 2

    # Simple HH/HL or LH/LL structure using last 3 pivot pairs
    highs = []
    lows  = []
    for i in range(2, len(recent) - 2):
        h = recent.iloc[i]["high"]
        l = recent.iloc[i]["low"]
        if h > recent.iloc[i-1]["high"] and h > recent.iloc[i+1]["high"]:
            highs.append(h)
        if l < recent.iloc[i-1]["low"] and l < recent.iloc[i+1]["low"]:
            lows.append(l)

    structure = "UNDEFINED"
    if len(highs) >= 2 and len(lows) >= 2:
        if highs[-1] > highs[-2] and lows[-1] > lows[-2]:
            structure = "UPTREND"    # HH + HL
        elif highs[-1] < highs[-2] and lows[-1] < lows[-2]:
            structure = "DOWNTREND"  # LH + LL

    return {
        "swing_high": swing_high,
        "swing_low":  swing_low,
        "midpoint":   midpoint,
        "structure":  structure,
        "highs":      highs,
        "lows":       lows,
    }


# ──────────────────────────────────────────────────────────────────────────────
# LAYER 3 — KEY LEVEL IDENTIFICATION
# ──────────────────────────────────────────────────────────────────────────────

def find_order_blocks(df: pd.DataFrame, bias: str, lookback: int = 30, symbol: str = "XAUUSD") -> list[dict]:
    """
    ICT Order Block Detection.

    Bullish OB: The last BEARISH candle before a strong bullish impulse that
                broke structure to the upside. Price respects this zone on retest.
    Bearish OB: The last BULLISH candle before a strong bearish impulse that
                broke structure to the downside.

    Returns list of OBs sorted by distance from current price (closest first).
    """
    obs   = []
    price  = float(df.iloc[-1]["close"])
    subset = df.tail(lookback)

    for i in range(1, len(subset) - 2):
        candle   = subset.iloc[i]
        next1    = subset.iloc[i + 1]
        next2    = subset.iloc[min(i + 2, len(subset) - 1)]

        candle_body  = abs(candle["close"] - candle["open"])
        next1_body   = abs(next1["close"] - next1["open"])
        next2_range  = next2["high"] - next2["low"]

        # Min body: $1 for gold, 0.0005 for forex (5 pips)
        min_body = 1.0 if "XAU" in symbol else 0.0005
        if candle_body < min_body:
            continue

        if bias == "BULLISH":
            # Looking for a bearish OB below price that could act as support
            is_bearish_candle = candle["close"] < candle["open"]
            followed_by_impulse = (
                next1["close"] > next1["open"] and     # bullish follow-through
                next1_body > candle_body * 0.8
            )
            if is_bearish_candle and followed_by_impulse:
                ob_top = float(candle["open"])
                ob_bot = float(candle["low"])
                # Only keep OBs below current price (discount zone)
                if ob_top < price:
                    obs.append({
                        "type": "bullish_ob",
                        "top":  ob_top,
                        "bot":  ob_bot,
                        "mid":  (ob_top + ob_bot) / 2,
                        "dist": price - ob_top,
                    })

        elif bias == "BEARISH":
            # Looking for a bullish OB above price that could act as resistance
            is_bullish_candle = candle["close"] > candle["open"]
            followed_by_impulse = (
                next1["close"] < next1["open"] and     # bearish follow-through
                next1_body > candle_body * 0.8
            )
            if is_bullish_candle and followed_by_impulse:
                ob_top = float(candle["high"])
                ob_bot = float(candle["close"])
                # Only keep OBs above current price (premium zone)
                if ob_bot > price:
                    obs.append({
                        "type": "bearish_ob",
                        "top":  ob_top,
                        "bot":  ob_bot,
                        "mid":  (ob_top + ob_bot) / 2,
                        "dist": ob_bot - price,
                    })

    # Sort by closest first
    obs.sort(key=lambda x: x["dist"])
    return obs[:3]   # top 3 closest OBs


def find_fair_value_gaps(df: pd.DataFrame, bias: str, lookback: int = 30, symbol: str = "XAUUSD") -> list[dict]:
    """
    ICT Fair Value Gap (FVG) = 3-candle imbalance.
    Candle[i-1] high < Candle[i+1] low  → Bullish FVG (gap UP, price may fill)
    Candle[i-1] low  > Candle[i+1] high → Bearish FVG (gap DOWN)
    """
    fvgs  = []
    price = float(df.iloc[-1]["close"])
    subset = df.tail(lookback)

    for i in range(1, len(subset) - 1):
        prev = subset.iloc[i - 1]
        curr = subset.iloc[i]
        nxt  = subset.iloc[i + 1]

        if bias == "BULLISH":
            # Bullish FVG: gap between prev high and next low (price may retrace to fill)
            gap_size = float(nxt["low"]) - float(prev["high"])
            min_gap = 0.5 if "XAU" in symbol else 0.00005   # 50c gold / 0.5 pip forex
            if gap_size > min_gap:
                fvg_top = float(nxt["low"])
                fvg_bot = float(prev["high"])
                if fvg_bot < price:
                    fvgs.append({
                        "type": "bullish_fvg",
                        "top":  fvg_top,
                        "bot":  fvg_bot,
                        "mid":  (fvg_top + fvg_bot) / 2,
                        "size": gap_size,
                        "dist": price - fvg_bot,
                    })

        elif bias == "BEARISH":
            # Bearish FVG: gap between prev low and next high (price may retrace to fill)
            gap_size = float(prev["low"]) - float(nxt["high"])
            min_gap = 0.5 if "XAU" in symbol else 0.00005
            if gap_size > min_gap:
                fvg_top = float(prev["low"])
                fvg_bot = float(nxt["high"])
                if fvg_top > price:
                    fvgs.append({
                        "type": "bearish_fvg",
                        "top":  fvg_top,
                        "bot":  fvg_bot,
                        "mid":  (fvg_top + fvg_bot) / 2,
                        "size": gap_size,
                        "dist": fvg_bot - price,
                    })

    fvgs.sort(key=lambda x: x["dist"])
    return fvgs[:3]


def fibonacci_levels(swing_high: float, swing_low: float) -> dict:
    """
    Compute key Fibonacci retracement levels.
    For a bullish move: levels are supports (price retraces down, then bounces up).
    For a bearish move: levels are resistances (price retraces up, then falls).
    """
    rng = swing_high - swing_low
    return {
        "0.236": round(swing_high - 0.236 * rng, 2),
        "0.382": round(swing_high - 0.382 * rng, 2),
        "0.500": round(swing_high - 0.500 * rng, 2),
        "0.618": round(swing_high - 0.618 * rng, 2),   # golden pocket start
        "0.786": round(swing_high - 0.786 * rng, 2),   # golden pocket end
        "0.886": round(swing_high - 0.886 * rng, 2),
    }


def nearest_psychological_level(price: float, step: float = 50.0) -> float:
    """Nearest $50 round number to current price."""
    return round(round(price / step) * step, 2)


# ──────────────────────────────────────────────────────────────────────────────
# LAYER 4 — ENTRY TRIGGERS
# ──────────────────────────────────────────────────────────────────────────────

def detect_rsi_divergence(df: pd.DataFrame, bias: str, lookback: int = 20) -> bool:
    """
    Bullish divergence: price makes lower low, RSI makes higher low.
    Bearish divergence: price makes higher high, RSI makes lower high.
    Returns True if divergence detected.
    """
    subset = df.tail(lookback)
    prices = subset["close"].values
    rsis   = subset["rsi14"].values

    if bias == "BULLISH":
        # Look for: recent price LL but RSI HL
        for i in range(len(prices) - 5, len(prices) - 1):
            if i < 5:
                continue
            if prices[i] < prices[i - 3] and rsis[i] > rsis[i - 3]:
                return True

    elif bias == "BEARISH":
        # Look for: recent price HH but RSI LH
        for i in range(len(prices) - 5, len(prices) - 1):
            if i < 5:
                continue
            if prices[i] > prices[i - 3] and rsis[i] < rsis[i - 3]:
                return True

    return False


def detect_engulfing(df: pd.DataFrame, bias: str) -> bool:
    """
    Detects a bullish or bearish engulfing candle on the last 2 bars.
    Bullish engulfing: large green candle fully engulfs previous red candle body.
    Bearish engulfing: large red candle fully engulfs previous green candle body.
    """
    if len(df) < 2:
        return False

    prev = df.iloc[-2]
    last = df.iloc[-1]

    if bias == "BULLISH":
        prev_bearish = prev["close"] < prev["open"]
        last_bullish = last["close"] > last["open"]
        engulfs = last["close"] > prev["open"] and last["open"] < prev["close"]
        body_size = abs(last["close"] - last["open"]) > abs(prev["close"] - prev["open"]) * 0.8
        return prev_bearish and last_bullish and engulfs and body_size

    elif bias == "BEARISH":
        prev_bullish = prev["close"] > prev["open"]
        last_bearish = last["close"] < last["open"]
        engulfs = last["close"] < prev["open"] and last["open"] > prev["close"]
        body_size = abs(last["close"] - last["open"]) > abs(prev["close"] - prev["open"]) * 0.8
        return prev_bullish and last_bearish and engulfs and body_size

    return False


def detect_bos(df: pd.DataFrame, bias: str, lookback: int = 15) -> bool:
    """
    Break of Structure (BOS).
    Bullish BOS: current close exceeds the highest high of the prior N bars (excl. last).
    Bearish BOS: current close falls below the lowest low of the prior N bars (excl. last).
    """
    if len(df) < lookback + 2:
        return False

    prior     = df.tail(lookback + 1).iloc[:-1]   # all but last candle
    last_close = float(df.iloc[-1]["close"])

    if bias == "BULLISH":
        prior_high = float(prior["high"].max())
        return last_close > prior_high

    elif bias == "BEARISH":
        prior_low = float(prior["low"].min())
        return last_close < prior_low

    return False


def count_triggers(df_m15: pd.DataFrame, df_m5: pd.DataFrame | None,
                   bias: str) -> tuple[int, dict]:
    """
    Check all 3 entry triggers on M15 (and M5 if available).
    Returns (trigger_count, details_dict).
    Minimum 2 triggers required to take a trade.
    """
    triggers = {
        "rsi_divergence": False,
        "engulfing":      False,
        "bos":            False,
    }

    # RSI divergence on M15
    if "rsi14" in df_m15.columns:
        triggers["rsi_divergence"] = detect_rsi_divergence(df_m15, bias)

    # Engulfing on M15 (primary) or M5 (confirmation)
    triggers["engulfing"] = detect_engulfing(df_m15, bias)
    if not triggers["engulfing"] and df_m5 is not None:
        triggers["engulfing"] = detect_engulfing(df_m5, bias)

    # BOS on M15
    triggers["bos"] = detect_bos(df_m15, bias)

    count = sum(triggers.values())
    return count, triggers


# ──────────────────────────────────────────────────────────────────────────────
# LAYER 5 — RISK MANAGEMENT
# ──────────────────────────────────────────────────────────────────────────────

def calculate_lot_size(entry: float, sl: float, risk_pct: float = RISK_PCT,
                       symbol: str = None) -> float:
    """
    Dynamic position sizing: risk_money / risk_per_lot.
    Always uses live broker tick_size and tick_value so it works for
    both XAUUSD (gold) and EURUSD/GBPUSD/AUDUSD (forex).
    """
    if symbol is None:
        symbol = _active_symbol
    account = mt5.account_info()
    info    = mt5.symbol_info(symbol)
    if account is None or info is None:
        return 0.01

    sl_dist = abs(entry - sl)
    if sl_dist < 1e-8:
        return info.volume_min

    # DYNAMIC RISK SCALING for compounding small accounts:
    # Under $200 (Forex phase): Risk 7.5% per trade to allow active compounding.
    # At or above $200 (Gold phase): Risk 1.0% per trade for institutional safety.
    balance = account.balance
    active_risk_pct = 0.075 if balance < 200.0 else risk_pct

    risk_money   = balance * active_risk_pct
    risk_per_lot = (sl_dist / info.trade_tick_size) * info.trade_tick_value

    if risk_per_lot <= 0:
        return info.volume_min

    lots = risk_money / risk_per_lot
    lots = round(lots / info.volume_step) * info.volume_step
    lots = max(info.volume_min, min(lots, info.volume_max))
    return round(lots, 2)


def count_open_positions() -> int:
    positions = mt5.positions_get()
    if positions is None:
        return 0
    return sum(1 for p in positions if p.magic == MAGIC)


def check_daily_loss_limit() -> tuple[bool, str]:
    """
    Returns (blocked: bool, reason: str).
    Computes today's P&L from MT5 deal history.
    Pauses bot if cumulative loss >= DAILY_LOSS_LIMIT × balance.
    """
    account = mt5.account_info()
    if account is None:
        return False, ""

    now = datetime.datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    deals = mt5.history_deals_get(
        day_start - timedelta(hours=1),   # 1h buffer for timezone
        now + timedelta(hours=1)
    )
    if not deals:
        return False, ""

    today_pnl = sum(
        d.profit + d.commission + d.swap
        for d in deals
        if d.magic == MAGIC and d.entry == 1   # 1 = exit deal
    )

    limit = account.balance * DAILY_LOSS_LIMIT
    if today_pnl <= -limit:
        return True, f"Daily loss limit hit: ${today_pnl:.2f} >= -${limit:.2f}"

    return False, ""


def manage_open_positions() -> None:
    """
    Position management:
    1. For 'P1' (TP1) positions: move SL to breakeven when 75% of TP1 distance reached.
    2. For 'P2' (runner) positions: apply ATR trailing stop after TP1 level is reached.
    """
    positions = mt5.positions_get()
    if positions is None:
        return

    for pos in positions:
        if pos.magic != MAGIC:
            continue

        ticket  = pos.ticket
        entry   = pos.price_open
        cur_sl  = pos.sl
        cur_tp  = pos.tp
        ptype   = pos.type   # 0=BUY 1=SELL
        comment = getattr(pos, "comment", "")
        sym     = pos.symbol

        tick = mt5.symbol_info_tick(sym)
        if tick is None:
            continue

        cur_price = tick.bid if ptype == 0 else tick.ask
        info = mt5.symbol_info(sym)
        decimals = info.digits if info else 2

        # Calculate ATR for trailing
        df_m15 = fetch_ohlcv(sym, TF_M15, 30)
        atr = compute_atr(df_m15) if df_m15 is not None else 1.5

        new_sl = cur_sl

        if ptype == 0:  # BUY
            sl_dist  = entry - cur_sl if cur_sl > 0 else 1.0
            tp1_level = entry + RR_TP1 * sl_dist

            # Breakeven logic (75% of TP1)
            if "P1" in comment and cur_sl < entry:
                progress_pct = (cur_price - entry) / max(cur_tp - entry, 0.01)
                if progress_pct >= 0.75:
                    buffer = 5 * info.point if info else 0.1
                    new_sl = round(entry + buffer, decimals)   # slightly above entry

            # Trailing stop for runner (P2) after TP1 level reached
            if "P2" in comment and cur_price >= tp1_level:
                trail_sl = round(cur_price - ATR_TRAIL_MULT * atr, decimals)
                if trail_sl > cur_sl:
                    new_sl = trail_sl

        elif ptype == 1:  # SELL
            sl_dist  = (cur_sl - entry) if cur_sl > 0 else 1.0
            tp1_level = entry - RR_TP1 * sl_dist

            if "P1" in comment and (cur_sl > entry or cur_sl == 0):
                progress_pct = (entry - cur_price) / max(entry - cur_tp, 0.01)
                if progress_pct >= 0.75:
                    buffer = 5 * info.point if info else 0.1
                    new_sl = round(entry - buffer, decimals)

            if "P2" in comment and cur_price <= tp1_level:
                trail_sl = round(cur_price + ATR_TRAIL_MULT * atr, decimals)
                if cur_sl == 0 or trail_sl < cur_sl:
                    new_sl = trail_sl

        # Send SL update if changed
        if new_sl != cur_sl and new_sl > 0:
            request = {
                "action":   mt5.TRADE_ACTION_SLTP,
                "symbol":   sym,
                "position": ticket,
                "sl":       new_sl,
                "tp":       cur_tp,
            }
            res = mt5.order_send(request)
            if res.retcode == mt5.TRADE_RETCODE_DONE:
                log.info(f"SL updated for ticket {ticket}: {cur_sl:.2f} → {new_sl:.2f}")
            else:
                log.warning(f"SL update failed for {ticket}: {res.comment}")


# ──────────────────────────────────────────────────────────────────────────────
# AI VALIDATION LAYER (OpenRouter)
# ──────────────────────────────────────────────────────────────────────────────

def fetch_live_news(max_items: int = 5) -> str:
    """Fetch recent market headlines from RSS feeds."""
    headlines = []
    for url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:2]:
                headlines.append(f"• {entry.title}")
            if len(headlines) >= max_items:
                break
        except Exception:
            continue
    return "\n".join(headlines[:max_items]) if headlines else "(News unavailable)"


def fetch_economic_calendar() -> list[dict]:
    """
    Fetch high/medium USD impact events from ForexFactory XML.
    Returns list of {title, impact, time_utc}.
    """
    now_utc = datetime.datetime.now(timezone.utc)
    cache_exists = os.path.exists(CALENDAR_CACHE)

    # Use cache if < 2 hours old
    if cache_exists:
        mtime = os.path.getmtime(CALENDAR_CACHE)
        if (time.time() - mtime) / 3600 < 2:
            try:
                with open(CALENDAR_CACHE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                events = []
                for ev in data:
                    t = datetime.datetime.fromisoformat(ev["time_utc"])
                    if t >= now_utc - timedelta(hours=6):
                        events.append({"title": ev["title"], "impact": ev["impact"], "time_utc": t})
                return events
            except Exception:
                pass

    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"
    headers = {"User-Agent": "Mozilla/5.0 (compatible)"}
    events   = []
    cache_list = []

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            root = ET.fromstring(resp.read())

        for ev in root.findall("event"):
            title   = (ev.findtext("title") or "").strip()
            country = (ev.findtext("country") or "").strip()
            impact  = (ev.findtext("impact") or "Low").strip()
            date_s  = (ev.findtext("date") or "").strip()
            time_s  = (ev.findtext("time") or "").strip()

            if country not in ("USD", "ALL") or impact not in ("High", "Medium"):
                continue
            if not time_s or time_s.lower() in ("all day", "tentative", ""):
                continue
            try:
                dt = datetime.datetime.strptime(f"{date_s} {time_s}", "%m-%d-%Y %I:%M%p")
                dt = dt.replace(tzinfo=timezone.utc)
                cache_list.append({"title": title, "impact": impact, "time_utc": dt.isoformat()})
                if dt >= now_utc - timedelta(hours=6):
                    events.append({"title": title, "impact": impact, "time_utc": dt})
            except Exception:
                continue

        with open(CALENDAR_CACHE, "w", encoding="utf-8") as f:
            json.dump(cache_list, f, indent=2)

    except Exception as e:
        log.warning(f"Calendar fetch failed: {e}")

    return events


def is_news_blocked(calendar_events: list) -> tuple[bool, str]:
    """Check if we're in a news blackout window."""
    now_utc = datetime.datetime.now(timezone.utc)
    for ev in calendar_events:
        diff_min = (ev["time_utc"] - now_utc).total_seconds() / 60
        if ev["impact"] == "High":
            if -NEWS_BLOCK_AFTER_MIN <= diff_min <= NEWS_BLOCK_BEFORE_MIN:
                return True, f"{ev['title']} @ {ev['time_utc'].strftime('%H:%M UTC')} ({diff_min:.0f}m)"
        elif ev["impact"] == "Medium":
            if -5 <= diff_min <= 15:
                return True, f"{ev['title']} @ {ev['time_utc'].strftime('%H:%M UTC')} ({diff_min:.0f}m)"
    return False, ""


def validate_with_ai(
    signal: str,
    bias: str,
    price: float,
    atr: float,
    news: str,
    calendar_str: str,
    ob_level: float,
    fib_level: float,
    rsi_val: float,
    trigger_details: dict,
    symbol: str = "XAUUSD",
) -> tuple[bool, str]:
    """
    Calls OpenRouter (free model) to validate the technical signal against macro context.
    Returns (approved: bool, reason: str).
    Falls back to True (approve) if API is unavailable.
    """
    symbol_upper = symbol.upper()
    if "XAU" in symbol_upper or "GOLD" in symbol_upper:
        asset_desc = "Gold (XAUUSD)"
        macro_guidelines = """- USD strength generally drives Gold down (bearish).
- USD weakness generally drives Gold up (bullish).
- High geopolitical risk, inflation fear, or global uncertainty acts as safe-haven demand (bullish Gold).
- High-impact economic data like NFP, CPI, or FOMC can trigger massive volatility."""
    else:
        asset_desc = f"Forex pair {symbol_upper}"
        base_curr = symbol_upper[:3]
        quote_curr = symbol_upper[3:6] if len(symbol_upper) >= 6 else "USD"
        
        usd_rules = ""
        if quote_curr == "USD":
            usd_rules = "- USD strength drives the pair DOWN (bearish).\n- USD weakness drives the pair UP (bullish)."
        elif base_curr == "USD":
            usd_rules = "- USD strength drives the pair UP (bullish).\n- USD weakness drives the pair DOWN (bearish)."
        else:
            usd_rules = "- Check general USD and global market sentiment (risk-on vs risk-off)."

        jpy_rules = ""
        if quote_curr == "JPY":
            jpy_rules = "- JPY is a safe-haven currency. Risk-off sentiment or global stock selloffs drive JPY strength, sending JPY pairs DOWN (bearish).\n- Risk-on sentiment drives JPY pairs UP (bullish)."

        macro_guidelines = f"""- Base currency: {base_curr} | Quote currency: {quote_curr}
- Analyze macro context affecting both {base_curr} and {quote_curr}.
{usd_rules}
{jpy_rules}
- Look for central bank policy divergence, high-impact news, or economic releases (like interest rate decisions, GDP, inflation) for both currencies."""

    prompt = f"""You are a professional financial market and quantitative trading analyst.

A trading bot has generated a technical {signal} signal on {asset_desc} with the following analysis:
- Multi-TF Bias: {bias}
- Current Price: {price}
- ATR(14): {atr:.2f}
- Order Block Level: {ob_level:.2f}
- Fibonacci Level: {fib_level:.2f}
- RSI(14): {rsi_val:.1f}
- Entry Triggers: {trigger_details}

Recent Market News:
{news}

Upcoming Economic Events:
{calendar_str}

Macro & Sentiment Guidelines for {symbol_upper}:
{macro_guidelines}

Your job:
1. Does the macro context (news + upcoming events) support a {signal} on {symbol_upper}?
2. Are there any major conflicting factors or impending high-impact events that would make this setup HIGH RISK?

Answer ONLY in this JSON format (no markdown, no commentary):
{{"approved": true/false, "confidence": "HIGH/MEDIUM/LOW", "reason": "<1-2 sentence explanation>"}}"""

    try:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type":  "application/json",
            "HTTP-Referer":  "https://apex-gold-bot.local",
        }
        payload = {
            "model":    OPENROUTER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens":  1000,
        }
        resp = requests.post(
            f"{OPENROUTER_BASE}/chat/completions",
            headers=headers,
            json=payload,
            timeout=20
        )

        if resp.status_code == 200:
            msg = resp.json()["choices"][0]["message"]
            content = msg.get("content")
            if not content:
                content = msg.get("reasoning") or ""
            
            # Extract JSON block using robust start/end matching
            content_str = str(content).strip()
            start_idx = content_str.find('{')
            end_idx = content_str.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                json_str = content_str[start_idx:end_idx+1]
            else:
                json_str = content_str
                
            # Parse JSON response
            cleaned = json_str.replace("```json", "").replace("```", "").strip()
            data = json.loads(cleaned)
            approved = bool(data.get("approved", True))
            reason   = data.get("reason", "AI validation completed.")
            conf     = data.get("confidence", "MEDIUM")
            log.info(f"AI Validation: approved={approved} | conf={conf} | {reason}")
            return approved, reason

        else:
            log.warning(f"OpenRouter returned {resp.status_code}: {resp.text[:200]}")
            return True, "AI unavailable — proceeding on technical signal only."

    except Exception as e:
        log.warning(f"AI validation error: {e} — defaulting to approve.")
        return True, "AI unavailable — proceeding on technical signal only."


# ──────────────────────────────────────────────────────────────────────────────
# SIGNAL GENERATOR — COMBINES ALL LAYERS
# ──────────────────────────────────────────────────────────────────────────────

def generate_signal(data: dict, news: str, calendar_events: list, symbol: str) -> dict:
    """
    Master signal generation function.
    Runs through all 5 layers and returns a signal dict.
    """
    result = {
        "action":       "WAIT",
        "entry":        0.0,
        "sl":           0.0,
        "tp1":          0.0,
        "tp2":          0.0,
        "lots_p1":      0.0,
        "lots_p2":      0.0,
        "session":      "Unknown",
        "mtf_bias":     "NEUTRAL",
        "ob_level":     0.0,
        "fvg_level":    0.0,
        "fib_level":    0.0,
        "rsi":          50.0,
        "bos":          False,
        "engulfing":    False,
        "ai_validated": False,
        "reason":       "No setup",
    }

    df_m15 = data.get("M15")
    df_m5  = data.get("M5")
    df_h1  = data.get("H1")

    if df_m15 is None or df_h1 is None:
        result["reason"] = "Missing M15 or H1 data"
        return result

    # ── LAYER 2: Session filter ────────────────────────────────────────────
    session_name, in_kill_zone = get_active_session()
    result["session"] = session_name

    if not in_kill_zone:
        result["reason"] = f"Outside Kill Zone ({session_name}) — no trading"
        return result

    log.info(f"ACTIVE KILL ZONE: {session_name}")

    # ── LAYER 1: Multi-TF bias ─────────────────────────────────────────────
    mtf_bias = get_mtf_bias(data)
    result["mtf_bias"] = mtf_bias

    if mtf_bias == "NEUTRAL":
        result["reason"] = "MTF bias is NEUTRAL — conflicting timeframes"
        return result

    log.info(f"MTF Bias: {mtf_bias}")

    # ── Market data ────────────────────────────────────────────────────────
    price = float(df_m15.iloc[-1]["close"])
    atr   = compute_atr(df_m15)
    rsi   = float(df_m15.iloc[-1]["rsi14"])
    result["rsi"] = rsi
    info  = mt5.symbol_info(symbol)
    decimals = info.digits if info else 2

    # ── H1 structure for swing levels ─────────────────────────────────────
    h1_structure = detect_structure(df_h1, lookback=30)
    swing_high   = h1_structure["swing_high"]
    swing_low    = h1_structure["swing_low"]
    midpoint     = h1_structure["midpoint"]

    # Zone position
    zone_range = swing_high - swing_low
    zone_pct = (price - swing_low) / zone_range if zone_range > 0 else 0.5

    # Bias-zone alignment check
    if mtf_bias == "BULLISH" and zone_pct > 0.45:
        result["reason"] = (
            f"BULLISH bias but price at {zone_pct:.0%} of range — "
            f"not in discount zone (need < 45%). Waiting for pullback."
        )
        return result

    if mtf_bias == "BEARISH" and zone_pct < 0.55:
        result["reason"] = (
            f"BEARISH bias but price at {zone_pct:.0%} of range — "
            f"not in premium zone (need > 55%). Waiting for pullback."
        )
        return result

    # ── LAYER 3: Key levels ────────────────────────────────────────────────
    m15_obs = find_order_blocks(df_m15, mtf_bias, lookback=40, symbol=symbol)
    m15_fvgs = find_fair_value_gaps(df_m15, mtf_bias, lookback=40, symbol=symbol)
    fib_lvls = fibonacci_levels(swing_high, swing_low)
    psych_level = nearest_psychological_level(price)

    # Select best OB and FVG
    best_ob  = m15_obs[0]  if m15_obs  else None
    best_fvg = m15_fvgs[0] if m15_fvgs else None

    # Find nearest fibonacci golden pocket level
    golden_fibs = [fib_lvls["0.618"], fib_lvls["0.786"]]
    fib_distances = [(abs(price - f), f) for f in golden_fibs]
    fib_distances.sort()
    nearest_fib = fib_distances[0][1] if fib_distances else price

    # Count how many key levels are within 1×ATR of price
    confluence_levels = []
    if best_ob and abs(price - best_ob["mid"]) <= atr:
        confluence_levels.append(("Order Block", best_ob["mid"]))
        result["ob_level"] = best_ob["mid"]
    if best_fvg and abs(price - best_fvg["mid"]) <= atr * 1.5:
        confluence_levels.append(("FVG", best_fvg["mid"]))
        result["fvg_level"] = best_fvg["mid"]
    if abs(price - nearest_fib) <= atr:
        confluence_levels.append(("Fibonacci", nearest_fib))
        result["fib_level"] = nearest_fib
    if abs(price - psych_level) <= atr:
        confluence_levels.append(("Psych Level", psych_level))

    if len(confluence_levels) < 1:
        result["reason"] = (
            f"No key level confluence within ATR ({atr:.1f}) of price {price:.2f}. "
            f"Nearest: OB={result['ob_level']:.2f}, FVG={result['fvg_level']:.2f}, Fib={nearest_fib:.2f}"
        )
        return result

    log.info(f"Key Level Confluence: {confluence_levels}")

    # ── LAYER 4: Entry triggers ────────────────────────────────────────────
    trigger_count, trigger_details = count_triggers(df_m15, df_m5, mtf_bias)
    result["bos"]       = trigger_details.get("bos", False)
    result["engulfing"] = trigger_details.get("engulfing", False)

    if trigger_count < 2:
        result["reason"] = (
            f"Insufficient triggers ({trigger_count}/3, need 2+): {trigger_details}"
        )
        return result

    log.info(f"Entry Triggers ({trigger_count}/3): {trigger_details}")

    # ── RSI extreme filter ─────────────────────────────────────────────────
    if mtf_bias == "BULLISH" and rsi > 65:
        result["reason"] = f"RSI={rsi:.1f} too high for BUY entry (overbought). Wait for pullback."
        return result
    if mtf_bias == "BEARISH" and rsi < 35:
        result["reason"] = f"RSI={rsi:.1f} too low for SELL entry (oversold). Wait for pullback."
        return result

    # ── LAYER 5: Risk management — compute SL/TP ───────────────────────────
    if mtf_bias == "BULLISH":
        action = "BUY"
        # SL below best OB bottom or swing low (whichever is closest)
        sl_base = best_ob["bot"] if best_ob else swing_low
        sl = round(sl_base - ATR_SL_BUFFER * atr, decimals)

        # Hard cap: SL never more than 2×ATR below price
        max_sl_dist = ATR_MAX_SL_MULT * atr
        if (price - sl) > max_sl_dist:
            sl = round(price - max_sl_dist, decimals)

        sl_dist = price - sl
        tp1 = round(price + RR_TP1 * sl_dist, decimals)
        tp2 = round(price + RR_TP2 * sl_dist, decimals)

    else:  # BEARISH
        action = "SELL"
        # SL above best OB top or swing high (whichever is closest)
        sl_base = best_ob["top"] if best_ob else swing_high
        sl = round(sl_base + ATR_SL_BUFFER * atr, decimals)

        max_sl_dist = ATR_MAX_SL_MULT * atr
        if (sl - price) > max_sl_dist:
            sl = round(price + max_sl_dist, decimals)

        sl_dist = sl - price
        tp1 = round(price - RR_TP1 * sl_dist, decimals)
        tp2 = round(price - RR_TP2 * sl_dist, decimals)

    # Minimum SL distance sanity check
    min_sl_dist = 50 * info.point if info else (0.5 if "XAU" in symbol else 0.0005)
    if sl_dist < min_sl_dist:
        result["reason"] = f"SL distance ({sl_dist:.5f}) too small (min {min_sl_dist:.5f}) — likely data error. Skipping."
        return result

    # Position sizing (split 50/50 for TP1 / runner)
    total_lots = calculate_lot_size(price, sl, symbol=symbol)
    info_sym = info
    vol_min  = info_sym.volume_min  if info_sym else 0.01
    vol_step = info_sym.volume_step if info_sym else 0.01

    half_vol = round(round(total_lots / 2 / vol_step) * vol_step, 2)
    if half_vol >= vol_min:
        lots_p1 = half_vol
        lots_p2 = round(round((total_lots - lots_p1) / vol_step) * vol_step, 2)
        lots_p2 = max(lots_p2, vol_min)
    else:
        lots_p1 = total_lots
        lots_p2 = 0.0

    # ── AI Validation ──────────────────────────────────────────────────────
    cal_str = "\n".join([
        f"• {ev['title']} ({ev['impact']}) @ {ev['time_utc'].strftime('%H:%M UTC')}"
        for ev in calendar_events
    ]) or "(No high/medium impact events today)"

    ai_approved, ai_reason = validate_with_ai(
        signal=action,
        bias=mtf_bias,
        price=price,
        atr=atr,
        news=news,
        calendar_str=cal_str,
        ob_level=result["ob_level"],
        fib_level=result["fib_level"],
        rsi_val=rsi,
        trigger_details=trigger_details,
        symbol=symbol,
    )

    result.update({
        "action":        action,
        "entry":         price,
        "sl":            sl,
        "tp1":           tp1,
        "tp2":           tp2,
        "lots_p1":       lots_p1,
        "lots_p2":       lots_p2,
        "ai_validated":  ai_approved,
        "reason": (
            f"[{session_name}] MTF={mtf_bias} | Zone={zone_pct:.0%} | "
            f"Confluence={[x[0] for x in confluence_levels]} | "
            f"Triggers={trigger_count}/3 | RSI={rsi:.1f} | "
            f"SL={sl:.2f} TP1={tp1:.2f} TP2={tp2:.2f} | "
            f"AI: {ai_reason}"
        ),
    })

    if not ai_approved:
        result["action"] = "WAIT"
        result["reason"] = f"AI BLOCKED: {ai_reason} | Technical signal was: {action}"
        log.warning(f"Trade blocked by AI validation: {ai_reason}")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# TRADE EXECUTOR
# ──────────────────────────────────────────────────────────────────────────────

def execute_trade(signal: dict, news_blocked: bool, news_reason: str, trade_symbol: str) -> None:
    """
    Execute the trade signal from generate_signal().
    Handles news guard, position limits, daily loss limit, and split order execution.
    """
    action = signal.get("action", "WAIT")
    reason = signal.get("reason", "")

    # ── WAIT ──────────────────────────────────────────────────────────────
    if action == "WAIT":
        log.info(f"WAIT — {reason}")
        log_analysis(
            price=signal.get("entry", 0),
            session=signal.get("session", ""),
            mtf_bias=signal.get("mtf_bias", ""),
            ob=signal.get("ob_level", 0),
            fvg=signal.get("fvg_level", 0),
            fib=signal.get("fib_level", 0),
            rsi=signal.get("rsi", 50),
            bos=signal.get("bos", False),
            engulf=signal.get("engulfing", False),
            signal="WAIT",
            sl=0, tp1=0, tp2=0,
            ai_ok=True,
            reason=reason,
        )
        return

    entry = signal["entry"]
    sl    = signal["sl"]
    tp1   = signal["tp1"]
    tp2   = signal["tp2"]
    lp1   = signal["lots_p1"]
    lp2   = signal["lots_p2"]

    # ── News guard ─────────────────────────────────────────────────────────
    if news_blocked:
        log.warning(f"Trade BLOCKED by news filter: {news_reason}")
        log_trade(action, entry, sl, tp1, tp2, lp1 + lp2, "BLOCKED_NEWS")
        return

    # ── Daily loss limit ────────────────────────────────────────────────────
    limit_hit, limit_reason = check_daily_loss_limit()
    if limit_hit:
        log.warning(f"Trade BLOCKED by daily loss limit: {limit_reason}")
        log_trade(action, entry, sl, tp1, tp2, lp1 + lp2, "BLOCKED_DAILY_LOSS")
        return

    # ── Max positions ───────────────────────────────────────────────────────
    open_count = count_open_positions()
    if open_count >= MAX_POSITIONS:
        log.info(f"Max positions reached ({open_count}/{MAX_POSITIONS}). Skipping.")
        return

    # ── Get live price ──────────────────────────────────────────────────────
    tick = mt5.symbol_info_tick(trade_symbol)
    if tick is None:
        log.error(f"No tick data for {trade_symbol}. Trade aborted.")
        return

    live_price = tick.ask if action == "BUY" else tick.bid
    order_type = mt5.ORDER_TYPE_BUY if action == "BUY" else mt5.ORDER_TYPE_SELL

    info_sym = mt5.symbol_info(trade_symbol)
    dec = info_sym.digits if info_sym else 2

    log.info("=" * 60)
    log.info(f"  APEX SIGNAL: {action} on {trade_symbol}")
    log.info(f"  Entry={live_price:.{dec}f} | SL={sl:.{dec}f} | TP1={tp1:.{dec}f} | TP2={tp2:.{dec}f}")
    log.info(f"  Lots P1={lp1} | Lots P2={lp2} | Reason: {reason[:100]}")
    log.info("=" * 60)

    vol_min = info_sym.volume_min if info_sym else 0.01

    # ── Execute Part 1 (TP1 target) ─────────────────────────────────────────
    if lp1 >= vol_min:
        req1 = {
            "action":        mt5.TRADE_ACTION_DEAL,
            "symbol":        trade_symbol,
            "volume":        lp1,
            "type":          order_type,
            "price":         live_price,
            "sl":            sl,
            "tp":            tp1,
            "magic":         MAGIC,
            "comment":       "APEX-P1",
            "type_time":     mt5.ORDER_TIME_GTC,
            "type_filling":  mt5.ORDER_FILLING_IOC,
        }
        res1 = mt5.order_send(req1)
        if res1.retcode == mt5.TRADE_RETCODE_DONE:
            log.info(f"  P1 FILLED: {lp1} lots @ {live_price:.{dec}f} → TP1={tp1:.{dec}f}")
            log_trade(action, live_price, sl, tp1, tp2, lp1, "P1_SUCCESS", res1.retcode)
        else:
            log.error(f"  P1 FAILED: retcode={res1.retcode} | {res1.comment}")
            log_trade(action, live_price, sl, tp1, tp2, lp1, f"P1_FAILED_{res1.retcode}", res1.retcode)

    # ── Execute Part 2 (runner with no TP — managed by trailing stop) ───────
    if lp2 >= vol_min:
        req2 = {
            "action":        mt5.TRADE_ACTION_DEAL,
            "symbol":        trade_symbol,
            "volume":        lp2,
            "type":          order_type,
            "price":         live_price,
            "sl":            sl,
            "tp":            tp2,
            "magic":         MAGIC,
            "comment":       "APEX-P2",
            "type_time":     mt5.ORDER_TIME_GTC,
            "type_filling":  mt5.ORDER_FILLING_IOC,
        }
        res2 = mt5.order_send(req2)
        if res2.retcode == mt5.TRADE_RETCODE_DONE:
            log.info(f"  P2 FILLED: {lp2} lots @ {live_price:.{dec}f} → TP2={tp2:.{dec}f} (ATR trail active after TP1)")
            log_trade(action, live_price, sl, tp2, tp2, lp2, "P2_SUCCESS", res2.retcode)
        else:
            log.error(f"  P2 FAILED: retcode={res2.retcode} | {res2.comment}")

    # Log analysis
    log_analysis(
        price=live_price,
        session=signal.get("session", ""),
        mtf_bias=signal.get("mtf_bias", ""),
        ob=signal.get("ob_level", 0),
        fvg=signal.get("fvg_level", 0),
        fib=signal.get("fib_level", 0),
        rsi=signal.get("rsi", 50),
        bos=signal.get("bos", False),
        engulf=signal.get("engulfing", False),
        signal=action,
        sl=sl, tp1=tp1, tp2=tp2,
        ai_ok=signal.get("ai_validated", False),
        reason=reason,
    )


# ──────────────────────────────────────────────────────────────────────────────
# UTILITY
# ──────────────────────────────────────────────────────────────────────────────

def seconds_to_next_candle(candle_minutes: int = MAIN_MINS) -> int:
    """Seconds until the next M15 candle boundary."""
    now     = datetime.datetime.now(timezone.utc)
    elapsed = (now.minute % candle_minutes) * 60 + now.second
    return max(candle_minutes * 60 - elapsed, 1)


def print_banner(balance: float, equity: float) -> None:
    log.info("╔" + "═" * 58 + "╗")
    log.info("║       APEX GOLD — Professional XAUUSD Trading Bot      ║")
    log.info("║  Strategy: 5-Layer Multi-Confluence + AI Validation    ║")
    log.info(f"║  Balance: ${balance:>10.2f}   Equity: ${equity:>10.2f}        ║")
    log.info("╚" + "═" * 58 + "╝")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────────────────────────────────────

def main():
    # ── MT5 initialization ─────────────────────────────────────────────────
    login_str = os.getenv("MT5_LOGIN")
    password = os.getenv("MT5_PASSWORD", "")
    server = os.getenv("MT5_SERVER", "")
    terminal_path = os.getenv("MT5_TERMINAL_PATH")

    init_success = False
    if login_str:
        try:
            login = int(login_str)
            if terminal_path:
                log.info(f"Attempting credential-based login using terminal '{terminal_path}' in portable mode for account {login}...")
                init_success = mt5.initialize(path=terminal_path, login=login, password=password, server=server, portable=True)
            else:
                log.info(f"Attempting credential-based login to MT5 server '{server}' for account {login}...")
                init_success = mt5.initialize(login=login, password=password, server=server)
        except ValueError:
            log.error("MT5_LOGIN environment variable must be an integer.")
            sys.exit(1)
    else:
        if terminal_path:
            log.info(f"Connecting to MT5 terminal at '{terminal_path}' in portable mode...")
            init_success = mt5.initialize(path=terminal_path, portable=True)
        else:
            log.info("MT5_LOGIN not configured. Connecting to the currently active MT5 terminal account...")
            init_success = mt5.initialize()

    if not init_success:
        log.error(f"MT5 initialization failed: {mt5.last_error()}")
        sys.exit(1)

    mt5.symbol_select(SYMBOL, True)
    init_csv()

    account = mt5.account_info()
    print_banner(account.balance, account.equity)
    log.info(f"Account: {account.login} | Server: {account.server}")
    log.info(f"Symbol: {SYMBOL} | Risk: {RISK_PCT*100:.1f}% | Magic: {MAGIC}")
    log.info(f"Kill Zones: {[kz['name'] for kz in KILL_ZONES]}")
    log.info("")

    # Position management check interval (every 30 seconds)
    last_position_check = 0.0
    POSITION_CHECK_INTERVAL = 30

    try:
        while True:
            global _active_symbol
            now_utc = datetime.datetime.now(timezone.utc)
            account = mt5.account_info()
            if account is None:
                log.error("Cannot fetch account info. Retrying in 30s...")
                time.sleep(30)
                continue

            if time.time() - last_position_check >= POSITION_CHECK_INTERVAL:
                manage_open_positions()
                last_position_check = time.time()

            session_name, in_kill_zone = get_active_session()
            balance = account.balance
            phase = "FOREX" if balance < SWITCH_THRESHOLD else "GOLD"

            if not in_kill_zone:
                wait = seconds_to_next_candle()
                log.info(
                    f"Outside Kill Zone ({session_name}) | "
                    f"Phase={phase} | Balance=${balance:.2f} | "
                    f"Sleeping {wait // 60}m {wait % 60}s..."
                )
                time.sleep(min(wait, POSITION_CHECK_INTERVAL))
                last_position_check = time.time()
                manage_open_positions()
                continue

            calendar_events = fetch_economic_calendar()
            news_ok, news_reason = is_news_blocked(calendar_events)
            news_headlines = fetch_live_news()

            log.info(
                f"[{phase}] Session={session_name} | "
                f"Balance=${balance:.2f} | NewsBlocked={news_ok}"
            )

            if balance < SWITCH_THRESHOLD:
                # ══ FOREX PHASE ══════════════════════════════════════════
                log.info(f"Scanning Forex pairs: {FOREX_PAIRS}")
                best_signal, best_sym = None, None

                for sym in FOREX_PAIRS:
                    mt5.symbol_select(sym, True)
                    tf_data = get_all_timeframe_data(sym)
                    if tf_data is None:
                        continue
                    sig = generate_signal(tf_data, news_headlines, calendar_events, sym)
                    p = float(tf_data["M15"].iloc[-1]["close"])
                    log.info(f"  {sym}: {sig['action']} | {sig['reason'][:70]}")
                    if sig["action"] in ("BUY", "SELL") and best_signal is None:
                        best_signal = sig
                        best_sym    = sym

                if best_signal and best_sym:
                    _active_symbol = best_sym
                    execute_trade(best_signal, news_blocked=news_ok,
                                  news_reason=news_reason, trade_symbol=best_sym)
                else:
                    log.info("No qualifying Forex setup this cycle.")

            else:
                # ══ GOLD PHASE ════════════════════════════════════════════
                _active_symbol = GOLD_SYMBOL
                mt5.symbol_select(GOLD_SYMBOL, True)
                tf_data = get_all_timeframe_data(GOLD_SYMBOL)
                if tf_data is None:
                    log.warning("Failed to fetch Gold data. Retrying...")
                    time.sleep(60)
                    continue

                price = float(tf_data["M15"].iloc[-1]["close"])
                atr   = compute_atr(tf_data["M15"])
                rsi   = float(tf_data["M15"].iloc[-1]["rsi14"])
                log.info(
                    f"XAUUSD | Price={price:.2f} | ATR={atr:.2f} | RSI={rsi:.1f} | "
                    f"Positions={count_open_positions()}/{MAX_POSITIONS}"
                )
                signal = generate_signal(tf_data, news_headlines, calendar_events, GOLD_SYMBOL)
                execute_trade(signal, news_blocked=news_ok,
                              news_reason=news_reason, trade_symbol=GOLD_SYMBOL)

            wait = seconds_to_next_candle()
            log.info(f"Next candle in {wait // 60}m {wait % 60}s | Equity=${account.equity:.2f}\n")

            elapsed = 0
            while elapsed < wait:
                chunk = min(POSITION_CHECK_INTERVAL, wait - elapsed)
                time.sleep(chunk)
                elapsed += chunk
                manage_open_positions()
                last_position_check = time.time()

    except KeyboardInterrupt:
        log.info("APEX GOLD stopped by user (Ctrl+C).")
    except Exception as e:
        log.exception(f"Unexpected error in main loop: {e}")
    finally:
        mt5.shutdown()
        log.info("MT5 connection closed. APEX GOLD shutdown complete.")


if __name__ == "__main__":
    main()

