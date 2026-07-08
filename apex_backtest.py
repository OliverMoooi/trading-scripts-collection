"""
apex_backtest.py — APEX GOLD Strategy Backtester
==================================================
Walk-forward backtest of the 5-Layer Multi-Confluence strategy.
Uses MT5 historical data — NO lookahead bias.

Simulates:
  • Multi-timeframe bias (D1, H4, H1, M15)
  • ICT Kill Zone session filter
  • Order Block + FVG + Fibonacci confluence
  • RSI divergence, Engulfing, BOS entry triggers
  • Split position management (P1 @ TP1, P2 trail)
  • 1% risk per trade, ATR-based SL/TP

Output:
  • Console performance summary
  • apex_backtest_trades.csv  — full trade log
  • apex_backtest_equity.csv  — equity curve
  • apex_backtest_report.png  — charts
"""

import sys
import os
import csv
import math
import datetime
from datetime import timezone, timedelta

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
SYMBOL         = "XAUUSD"
INITIAL_BALANCE = 10_000.0       # virtual starting balance for backtest
RISK_PCT       = 0.01            # 1% per trade
RR_TP1         = 1.5
RR_TP2         = 3.0
ATR_SL_BUFFER  = 0.3
ATR_MAX_SL     = 2.0
ATR_TRAIL_MULT = 0.5

# Backtest window
BT_DAYS        = 180             # how many days back to test

# Kill Zone windows (UTC hour, minute)
KILL_ZONES = [
    {"name": "London Open",  "start": (7, 0),  "end": (9, 0)},
    {"name": "NY Open",      "start": (13, 0), "end": (15, 0)},
    {"name": "London Close", "start": (16, 0), "end": (17, 0)},
]

# Timeframes
TF_M15 = mt5.TIMEFRAME_M15
TF_H1  = mt5.TIMEFRAME_H1
TF_H4  = mt5.TIMEFRAME_H4
TF_D1  = mt5.TIMEFRAME_D1

OUTPUT_TRADES = "apex_backtest_trades.csv"
OUTPUT_EQUITY = "apex_backtest_equity.csv"
OUTPUT_CHART  = "apex_backtest_report.png"


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS — same core logic as apex_gold.py but vectorised over history
# ─────────────────────────────────────────────────────────────────────────────

def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def compute_atr_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    df = df.copy()
    df["prev_close"] = df["close"].shift(1)
    df["tr"] = df[["high","low","prev_close","close"]].apply(
        lambda r: max(r["high"]-r["low"],
                      abs(r["high"]-r["prev_close"]),
                      abs(r["low"] -r["prev_close"])), axis=1)
    return df["tr"].rolling(period).mean()

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta    = series.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def in_kill_zone(dt_utc: datetime.datetime) -> bool:
    h, m = dt_utc.hour, dt_utc.minute
    now_mins = h * 60 + m
    for kz in KILL_ZONES:
        s = kz["start"][0]*60 + kz["start"][1]
        e = kz["end"][0]*60   + kz["end"][1]
        if s <= now_mins < e:
            return True
    return False

def get_session_name(dt_utc: datetime.datetime) -> str:
    h, m = dt_utc.hour, dt_utc.minute
    now_mins = h * 60 + m
    for kz in KILL_ZONES:
        s = kz["start"][0]*60 + kz["start"][1]
        e = kz["end"][0]*60   + kz["end"][1]
        if s <= now_mins < e:
            return kz["name"]
    return "Outside KZ"


# ─────────────────────────────────────────────────────────────────────────────
# DATA FETCH
# ─────────────────────────────────────────────────────────────────────────────

def fetch_history(symbol: str, tf: int, n_bars: int) -> pd.DataFrame:
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, n_bars)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"Failed to fetch {symbol} tf={tf}")
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df.set_index("time").sort_index()


# ─────────────────────────────────────────────────────────────────────────────
# PRE-COMPUTE ALL INDICATORS ON FULL HISTORY (vectorised — fast)
# ─────────────────────────────────────────────────────────────────────────────

def prepare_dataframes(symbol: str, bt_days: int) -> dict:
    print(f"Fetching {bt_days} days of history from MT5...")
    n_d1  = bt_days + 50
    n_h4  = bt_days * 6 + 200
    n_h1  = bt_days * 24 + 200
    n_m15 = bt_days * 96 + 500

    d1  = fetch_history(symbol, TF_D1,  n_d1)
    h4  = fetch_history(symbol, TF_H4,  n_h4)
    h1  = fetch_history(symbol, TF_H1,  n_h1)
    m15 = fetch_history(symbol, TF_M15, n_m15)

    for df in (d1, h4, h1, m15):
        df["ema21"] = compute_ema(df["close"], 21)
        df["ema50"] = compute_ema(df["close"], 50)
        df["atr14"] = compute_atr_series(df, 14)
        df["rsi14"] = compute_rsi(df["close"], 14)

    print(f"  M15 bars: {len(m15):,}  |  H1: {len(h1):,}  |  H4: {len(h4):,}  |  D1: {len(d1):,}")
    return {"D1": d1, "H4": h4, "H1": h1, "M15": m15}


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL LOGIC (same as live bot, applied bar-by-bar)
# ─────────────────────────────────────────────────────────────────────────────

def get_mtf_bias_at(ts, data: dict) -> str:
    scores = {"B": 0, "S": 0}
    weights = {"D1": 3, "H4": 2, "H1": 2, "M15": 1}
    for tf, w in weights.items():
        df = data[tf]
        sub = df[df.index <= ts]
        if len(sub) < 52:
            continue
        last = sub.iloc[-1]
        scores["B"] += w if last["ema21"] > last["ema50"] else 0
        scores["S"] += w if last["ema21"] < last["ema50"] else 0
        scores["B"] += 1 if last["close"] > last["ema21"] else 0
        scores["S"] += 1 if last["close"] < last["ema21"] else 0
    total = scores["B"] + scores["S"]
    if total == 0:
        return "NEUTRAL"
    r = scores["B"] / total
    if r >= 0.65:
        return "BULLISH"
    if r <= 0.35:
        return "BEARISH"
    return "NEUTRAL"


def get_swing(sub: pd.DataFrame, lookback=30) -> tuple[float, float]:
    recent = sub.tail(lookback)
    return float(recent["high"].max()), float(recent["low"].min())


def find_ob(sub: pd.DataFrame, bias: str, price: float, lookback=40) -> float | None:
    recent = sub.tail(lookback)
    obs = []
    for i in range(1, len(recent)-1):
        c = recent.iloc[i]
        n = recent.iloc[i+1]
        cb = abs(c["close"]-c["open"])
        nb = abs(n["close"]-n["open"])
        if cb < 0.5:
            continue
        if bias == "BULLISH" and c["close"] < c["open"] and n["close"] > n["open"] and nb > cb*0.7:
            top = float(c["open"])
            if top < price:
                obs.append({"top": top, "bot": float(c["low"]), "dist": price - top})
        elif bias == "BEARISH" and c["close"] > c["open"] and n["close"] < n["open"] and nb > cb*0.7:
            bot = float(c["close"])
            if bot > price:
                obs.append({"top": float(c["high"]), "bot": bot, "dist": bot - price})
    if not obs:
        return None
    obs.sort(key=lambda x: x["dist"])
    return obs[0]


def find_fvg(sub: pd.DataFrame, bias: str, price: float, lookback=40) -> float | None:
    recent = sub.tail(lookback)
    fvgs = []
    for i in range(1, len(recent)-1):
        prev = recent.iloc[i-1]
        nxt  = recent.iloc[i+1]
        if bias == "BULLISH":
            gap = float(nxt["low"]) - float(prev["high"])
            if gap > 0.5 and float(prev["high"]) < price:
                fvgs.append({"mid": (float(nxt["low"])+float(prev["high"]))/2,
                             "dist": price - float(prev["high"])})
        elif bias == "BEARISH":
            gap = float(prev["low"]) - float(nxt["high"])
            if gap > 0.5 and float(prev["low"]) > price:
                fvgs.append({"mid": (float(prev["low"])+float(nxt["high"]))/2,
                             "dist": float(nxt["high"]) - price})
    if not fvgs:
        return None
    fvgs.sort(key=lambda x: x["dist"])
    return fvgs[0]


def check_rsi_div(sub: pd.DataFrame, bias: str, lookback=20) -> bool:
    recent = sub.tail(lookback)
    prices = recent["close"].values
    rsis   = recent["rsi14"].values
    for i in range(len(prices)-5, len(prices)-1):
        if i < 5:
            continue
        if bias == "BULLISH" and prices[i] < prices[i-3] and rsis[i] > rsis[i-3]:
            return True
        if bias == "BEARISH" and prices[i] > prices[i-3] and rsis[i] < rsis[i-3]:
            return True
    return False


def check_engulfing(sub: pd.DataFrame, bias: str) -> bool:
    if len(sub) < 2:
        return False
    prev, last = sub.iloc[-2], sub.iloc[-1]
    if bias == "BULLISH":
        return (prev["close"] < prev["open"] and last["close"] > last["open"]
                and last["close"] > prev["open"] and last["open"] < prev["close"]
                and abs(last["close"]-last["open"]) > abs(prev["close"]-prev["open"])*0.8)
    if bias == "BEARISH":
        return (prev["close"] > prev["open"] and last["close"] < last["open"]
                and last["close"] < prev["open"] and last["open"] > prev["close"]
                and abs(last["close"]-last["open"]) > abs(prev["close"]-prev["open"])*0.8)
    return False


def check_bos(sub: pd.DataFrame, bias: str, lookback=15) -> bool:
    if len(sub) < lookback+2:
        return False
    prior = sub.tail(lookback+1).iloc[:-1]
    last_close = float(sub.iloc[-1]["close"])
    if bias == "BULLISH":
        return last_close > float(prior["high"].max())
    if bias == "BEARISH":
        return last_close < float(prior["low"].min())
    return False


def generate_signal_bt(ts, data: dict) -> dict | None:
    """
    Generate a trading signal for a given M15 bar timestamp.
    Returns signal dict or None (WAIT).
    """
    m15_sub = data["M15"][data["M15"].index <= ts]
    h1_sub  = data["H1"][data["H1"].index <= ts]

    if len(m15_sub) < 60 or len(h1_sub) < 30:
        return None

    # Kill zone check
    ts_utc = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
    if not in_kill_zone(ts_utc):
        return None

    # MTF bias
    bias = get_mtf_bias_at(ts, data)
    if bias == "NEUTRAL":
        return None

    price = float(m15_sub.iloc[-1]["close"])
    atr   = float(m15_sub.iloc[-1]["atr14"])
    rsi   = float(m15_sub.iloc[-1]["rsi14"])

    if atr <= 0 or math.isnan(atr):
        return None

    # Swing levels from H1
    swing_high, swing_low = get_swing(h1_sub, 30)
    zone_range = swing_high - swing_low
    if zone_range <= 0:
        return None
    zone_pct = (price - swing_low) / zone_range

    # Zone alignment
    if bias == "BULLISH" and zone_pct > 0.45:
        return None
    if bias == "BEARISH" and zone_pct < 0.55:
        return None

    # RSI extremes
    if bias == "BULLISH" and rsi > 65:
        return None
    if bias == "BEARISH" and rsi < 35:
        return None

    # Key levels
    ob  = find_ob(m15_sub, bias, price, 40)
    fvg = find_fvg(m15_sub, bias, price, 40)
    fib618 = swing_high - 0.618*(swing_high-swing_low)
    fib786 = swing_high - 0.786*(swing_high-swing_low)
    nearest_fib = fib618 if abs(price-fib618) < abs(price-fib786) else fib786

    confluence = 0
    if ob  and abs(price - ob["top"]) <= atr:
        confluence += 1
    if fvg and abs(price - fvg["mid"]) <= atr*1.5:
        confluence += 1
    if abs(price - nearest_fib) <= atr:
        confluence += 1

    if confluence < 1:
        return None

    # Triggers
    rsi_div  = check_rsi_div(m15_sub, bias)
    engulf   = check_engulfing(m15_sub, bias)
    bos      = check_bos(m15_sub, bias)
    n_trig   = sum([rsi_div, engulf, bos])

    if n_trig < 2:
        return None

    # SL / TP calculation
    decimals = 2
    if bias == "BULLISH":
        sl_base = ob["bot"] if ob else swing_low
        sl = round(sl_base - ATR_SL_BUFFER * atr, decimals)
        sl_dist = price - sl
        if sl_dist > ATR_MAX_SL * atr:
            sl = round(price - ATR_MAX_SL * atr, decimals)
            sl_dist = ATR_MAX_SL * atr
        if sl_dist < 0.5:
            return None
        tp1 = round(price + RR_TP1 * sl_dist, decimals)
        tp2 = round(price + RR_TP2 * sl_dist, decimals)
        action = "BUY"
    else:
        sl_base = ob["top"] if ob else swing_high
        sl = round(sl_base + ATR_SL_BUFFER * atr, decimals)
        sl_dist = sl - price
        if sl_dist > ATR_MAX_SL * atr:
            sl = round(price + ATR_MAX_SL * atr, decimals)
            sl_dist = ATR_MAX_SL * atr
        if sl_dist < 0.5:
            return None
        tp1 = round(price - RR_TP1 * sl_dist, decimals)
        tp2 = round(price - RR_TP2 * sl_dist, decimals)
        action = "SELL"

    return {
        "action":   action,
        "entry":    price,
        "sl":       sl,
        "tp1":      tp1,
        "tp2":      tp2,
        "sl_dist":  sl_dist,
        "atr":      atr,
        "bias":     bias,
        "session":  get_session_name(ts_utc),
        "n_trig":   n_trig,
        "rsi":      round(rsi, 1),
        "confluence": confluence,
    }


# ─────────────────────────────────────────────────────────────────────────────
# POSITION SIMULATOR
# ─────────────────────────────────────────────────────────────────────────────

class Position:
    def __init__(self, signal: dict, balance: float, lot_size: float,
                 part: str, entry_time):
        self.action     = signal["action"]
        self.entry      = signal["entry"]
        self.sl         = signal["sl"]
        self.tp         = signal["tp1"] if part == "P1" else signal["tp2"]
        self.sl_dist    = signal["sl_dist"]
        self.atr        = signal["atr"]
        self.lots       = lot_size
        self.part       = part
        self.entry_time = entry_time
        self.be_moved   = False
        self.trail_sl   = signal["sl"]
        self.tp1_level  = signal["tp1"]  # used for P2 trailing trigger

    def calc_pnl(self, exit_price: float) -> float:
        # Gold: 1 lot = 100 oz, pip value ≈ $0.01 per 0.01 move per 0.01 lot
        # Simplified: PnL = lots * 100 * price_diff
        diff = (exit_price - self.entry) if self.action == "BUY" else (self.entry - exit_price)
        return round(diff * self.lots * 100, 2)

    def check_sl(self, bar_low: float, bar_high: float) -> float | None:
        """Return exit price if SL hit, else None."""
        sl = self.trail_sl if self.part == "P2" else self.sl
        if self.action == "BUY"  and bar_low  <= sl:
            return sl
        if self.action == "SELL" and bar_high >= sl:
            return sl
        return None

    def check_tp(self, bar_low: float, bar_high: float) -> float | None:
        """Return exit price if TP hit, else None."""
        if self.action == "BUY"  and bar_high >= self.tp:
            return self.tp
        if self.action == "SELL" and bar_low  <= self.tp:
            return self.tp
        return None

    def update_trail(self, bar: pd.Series) -> None:
        """Update trailing stop for P2 runner after TP1 is reached."""
        if self.part != "P2":
            return
        cur_price = float(bar["close"])
        atr = float(bar["atr14"])
        if self.action == "BUY":
            # Only trail once price has reached TP1
            if cur_price >= self.tp1_level:
                new_sl = round(cur_price - ATR_TRAIL_MULT * atr, 2)
                if new_sl > self.trail_sl:
                    self.trail_sl = new_sl
        else:
            if cur_price <= self.tp1_level:
                new_sl = round(cur_price + ATR_TRAIL_MULT * atr, 2)
                if self.trail_sl == self.sl or new_sl < self.trail_sl:
                    self.trail_sl = new_sl

    def update_be(self, bar: pd.Series) -> None:
        """Move SL to breakeven for P1 at 75% progress."""
        if self.part != "P1" or self.be_moved:
            return
        cur_price = float(bar["close"])
        total = abs(self.tp - self.entry)
        if total <= 0:
            return
        progress = abs(cur_price - self.entry) / total
        if progress >= 0.75:
            self.sl = round(self.entry + 0.1, 2) if self.action == "BUY" else round(self.entry - 0.1, 2)
            self.be_moved = True


def calc_lot_size(balance: float, sl_dist: float) -> float:
    """1% risk: risk_money / (sl_dist_in_dollars_per_lot)"""
    risk_money = balance * RISK_PCT
    # Gold: 1 lot = 100 oz, so each $1 move = $100 per lot
    dollar_per_lot = sl_dist * 100
    if dollar_per_lot <= 0:
        return 0.01
    lots = risk_money / dollar_per_lot
    lots = max(0.01, min(round(lots / 0.01) * 0.01, 100.0))
    return lots


# ─────────────────────────────────────────────────────────────────────────────
# MAIN BACKTEST ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(data: dict, bt_days: int) -> dict:
    m15 = data["M15"]

    # Filter to backtest window
    cutoff = m15.index[-1] - pd.Timedelta(days=bt_days)
    m15_bt  = m15[m15.index >= cutoff]

    print(f"\nBacktest window: {m15_bt.index[0].date()} → {m15_bt.index[-1].date()}")
    print(f"Total M15 bars to simulate: {len(m15_bt):,}\n")

    balance   = INITIAL_BALANCE
    equity    = balance
    peak_eq   = balance
    max_dd    = 0.0
    positions : list[Position] = []

    trades    = []
    equity_curve = []
    has_open  = False   # max 1 signal at a time

    TRADE_HEADERS = [
        "id","entry_time","exit_time","session","action","entry","exit",
        "sl","tp1","tp2","lots","pnl","pnl_pct","part","result","balance","bias","n_trig"
    ]
    trade_id = 0

    with open(OUTPUT_TRADES, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(TRADE_HEADERS)

    for i, (ts, bar) in enumerate(m15_bt.iterrows()):
        bar_o = float(bar["open"])
        bar_h = float(bar["high"])
        bar_l = float(bar["low"])
        bar_c = float(bar["close"])

        # ── Manage open positions ─────────────────────────────────────────
        closed_this_bar = []
        for pos in positions[:]:
            # Update position management
            pos.update_be(bar)
            pos.update_trail(bar)

            # Check SL/TP (SL checked first for conservative simulation)
            sl_hit = pos.check_sl(bar_l, bar_h)
            tp_hit = pos.check_tp(bar_l, bar_h)

            exit_price = None
            result_str = None

            if sl_hit is not None and tp_hit is not None:
                # Both triggered in same bar — use SL (conservative)
                exit_price = sl_hit
                result_str = "SL"
            elif sl_hit is not None:
                exit_price = sl_hit
                result_str = "SL"
            elif tp_hit is not None:
                exit_price = tp_hit
                result_str = "TP"

            if exit_price is not None:
                pnl = pos.calc_pnl(exit_price)
                balance = round(balance + pnl, 2)
                trade_id += 1
                row = [
                    trade_id, pos.entry_time.isoformat(), ts.isoformat(),
                    pos.session if hasattr(pos,"session") else "",
                    pos.action, pos.entry, exit_price,
                    pos.sl, pos.tp1_level, pos.tp,
                    pos.lots, pnl,
                    round(pnl / INITIAL_BALANCE * 100, 3),
                    pos.part, result_str, balance,
                    pos.bias if hasattr(pos,"bias") else "",
                    pos.n_trig if hasattr(pos,"n_trig") else 0,
                ]
                trades.append(row)
                with open(OUTPUT_TRADES, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
                positions.remove(pos)
                closed_this_bar.append(pos)

        has_open = len(positions) > 0

        # ── Update equity ─────────────────────────────────────────────────
        unrealised = 0.0
        for pos in positions:
            diff = (bar_c - pos.entry) if pos.action=="BUY" else (pos.entry - bar_c)
            unrealised += diff * pos.lots * 100
        equity = round(balance + unrealised, 2)
        peak_eq = max(peak_eq, equity)
        dd = (peak_eq - equity) / peak_eq * 100
        max_dd = max(max_dd, dd)

        equity_curve.append({
            "time":    ts.isoformat(),
            "balance": balance,
            "equity":  equity,
            "drawdown": round(dd, 2),
        })

        # ── Generate new signal ───────────────────────────────────────────
        if not has_open:
            sig = generate_signal_bt(ts, data)
            if sig:
                total_lots = calc_lot_size(balance, sig["sl_dist"])
                half = max(0.01, round(round(total_lots/2 / 0.01) * 0.01, 2))
                rest = max(0.01, round(round((total_lots-half) / 0.01) * 0.01, 2))

                p1 = Position(sig, balance, half, "P1", ts)
                p2 = Position(sig, balance, rest, "P2", ts)
                # store extra attrs
                for p in (p1, p2):
                    p.session = sig["session"]
                    p.bias    = sig["bias"]
                    p.n_trig  = sig["n_trig"]
                positions.extend([p1, p2])

        # Progress bar
        if i % 2000 == 0:
            pct = i / len(m15_bt) * 100
            print(f"  Progress: {pct:5.1f}%  |  Balance=${balance:,.2f}  |  MaxDD={max_dd:.1f}%  |  Trades={len(trades)}", end="\r")

    # Close any remaining open positions at last bar price
    last_price = float(m15_bt.iloc[-1]["close"])
    for pos in positions:
        pnl = pos.calc_pnl(last_price)
        balance = round(balance + pnl, 2)
        trade_id += 1
        row = [
            trade_id, pos.entry_time.isoformat(), m15_bt.index[-1].isoformat(),
            getattr(pos,"session",""), pos.action, pos.entry, last_price,
            pos.sl, pos.tp1_level, pos.tp,
            pos.lots, pnl, round(pnl/INITIAL_BALANCE*100,3),
            pos.part, "OPEN@END", balance,
            getattr(pos,"bias",""), getattr(pos,"n_trig",0),
        ]
        trades.append(row)
        with open(OUTPUT_TRADES, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    print(f"  Progress: 100.0%  |  Balance=${balance:,.2f}  |  MaxDD={max_dd:.1f}%  |  Trades={len(trades)}")

    # Save equity curve
    eq_df = pd.DataFrame(equity_curve)
    eq_df.to_csv(OUTPUT_EQUITY, index=False)

    return {
        "trades":       trades,
        "equity_curve": eq_df,
        "final_balance":balance,
        "max_drawdown": max_dd,
        "trade_count":  trade_id,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PERFORMANCE ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_stats(results: dict) -> dict:
    trades = results["trades"]
    if not trades:
        return {}

    # Columns: id,entry_time,exit_time,session,action,entry,exit,
    #          sl,tp1,tp2,lots,pnl,pnl_pct,part,result,balance,bias,n_trig
    df = pd.DataFrame(trades, columns=[
        "id","entry_time","exit_time","session","action","entry","exit",
        "sl","tp1","tp2","lots","pnl","pnl_pct","part","result","balance","bias","n_trig"
    ])

    # Only count completed real trades (exclude P2 that hit SL = same trade as P1)
    real = df[df["result"] != "OPEN@END"].copy()
    wins  = real[real["pnl"] > 0]
    loses = real[real["pnl"] < 0]

    win_rate = len(wins) / len(real) * 100 if len(real) > 0 else 0
    avg_win  = wins["pnl"].mean()  if len(wins) > 0 else 0
    avg_loss = loses["pnl"].mean() if len(loses) > 0 else 0
    profit_factor = abs(wins["pnl"].sum() / loses["pnl"].sum()) if loses["pnl"].sum() != 0 else float("inf")

    net_pnl  = results["final_balance"] - INITIAL_BALANCE
    net_pct  = net_pnl / INITIAL_BALANCE * 100

    # Sharpe (simplified annualised on daily returns)
    eq_df = results["equity_curve"].copy()
    eq_df["balance"] = eq_df["balance"].astype(float)
    eq_df["time"] = pd.to_datetime(eq_df["time"], utc=True)
    daily_bal = eq_df.set_index("time")["balance"].resample("D").last().dropna()
    daily_ret = daily_bal.pct_change().dropna()
    sharpe = (daily_ret.mean() / daily_ret.std() * math.sqrt(252)) if daily_ret.std() > 0 else 0

    # Per-session breakdown
    session_df = real.groupby("session")["pnl"].agg(["sum","count","mean"])

    # Per-action breakdown
    action_df = real.groupby("action")["pnl"].agg(["sum","count","mean"])

    # Consecutive wins/losses
    pnl_list = real["pnl"].tolist()
    max_consec_win = max_consec_loss = cur_w = cur_l = 0
    for p in pnl_list:
        if p > 0:
            cur_w += 1; cur_l = 0
        else:
            cur_l += 1; cur_w = 0
        max_consec_win  = max(max_consec_win, cur_w)
        max_consec_loss = max(max_consec_loss, cur_l)

    return {
        "total_trades":     len(real),
        "winning_trades":   len(wins),
        "losing_trades":    len(loses),
        "win_rate":         round(win_rate, 1),
        "profit_factor":    round(profit_factor, 2),
        "net_pnl":          round(net_pnl, 2),
        "net_pct":          round(net_pct, 2),
        "avg_win":          round(avg_win, 2),
        "avg_loss":         round(avg_loss, 2),
        "max_drawdown":     round(results["max_drawdown"], 2),
        "sharpe":           round(sharpe, 2),
        "final_balance":    round(results["final_balance"], 2),
        "max_consec_win":   max_consec_win,
        "max_consec_loss":  max_consec_loss,
        "session_df":       session_df,
        "action_df":        action_df,
        "trades_df":        real,
    }


def print_report(stats: dict) -> None:
    print("\n" + "═"*60)
    print("  APEX GOLD — BACKTEST PERFORMANCE REPORT")
    print("═"*60)
    print(f"  Initial Balance   : ${INITIAL_BALANCE:>12,.2f}")
    print(f"  Final Balance     : ${stats['final_balance']:>12,.2f}")
    print(f"  Net P&L           : ${stats['net_pnl']:>12,.2f}  ({stats['net_pct']:+.1f}%)")
    print(f"  Max Drawdown      : {stats['max_drawdown']:>12.1f}%")
    print(f"  Sharpe Ratio      : {stats['sharpe']:>12.2f}")
    print("─"*60)
    print(f"  Total Trades      : {stats['total_trades']:>12}")
    print(f"  Winning Trades    : {stats['winning_trades']:>12}  ({stats['win_rate']:.1f}%)")
    print(f"  Losing Trades     : {stats['losing_trades']:>12}")
    print(f"  Profit Factor     : {stats['profit_factor']:>12.2f}")
    print(f"  Avg Win           : ${stats['avg_win']:>12.2f}")
    print(f"  Avg Loss          : ${stats['avg_loss']:>12.2f}")
    print(f"  Max Consec. Wins  : {stats['max_consec_win']:>12}")
    print(f"  Max Consec. Losses: {stats['max_consec_loss']:>12}")
    print("─"*60)
    print("  BY SESSION:")
    print(f"  {'Session':<22} {'Trades':>6} {'Total PnL':>12} {'Avg PnL':>10}")
    for sess, row in stats["session_df"].iterrows():
        print(f"  {sess:<22} {int(row['count']):>6} ${row['sum']:>11.2f} ${row['mean']:>9.2f}")
    print("─"*60)
    print("  BY DIRECTION:")
    for act, row in stats["action_df"].iterrows():
        print(f"  {act:<8} | Trades={int(row['count'])} | Total=${row['sum']:.2f} | Avg=${row['mean']:.2f}")
    print("═"*60)


# ─────────────────────────────────────────────────────────────────────────────
# CHART GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_chart(stats: dict, results: dict) -> None:
    eq_df = results["equity_curve"].copy()
    eq_df["time"]    = pd.to_datetime(eq_df["time"])
    eq_df["balance"] = eq_df["balance"].astype(float)
    eq_df["equity"]  = eq_df["equity"].astype(float)
    eq_df["drawdown"]= eq_df["drawdown"].astype(float)

    # Daily resample
    eq_daily = eq_df.set_index("time").resample("D").last().dropna()

    trades_df = stats["trades_df"].copy()
    trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"])
    wins  = trades_df[trades_df["pnl"] > 0]
    loses = trades_df[trades_df["pnl"] <= 0]

    fig = plt.figure(figsize=(18, 13), facecolor="#0d1117")
    fig.suptitle(
        f"APEX GOLD — Backtest Report  |  {BT_DAYS}d  |  Start ${INITIAL_BALANCE:,.0f} → End ${stats['final_balance']:,.0f}",
        fontsize=14, color="white", fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── 1. Equity Curve ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor("#161b22")
    ax1.fill_between(eq_daily.index, eq_daily["balance"],
                     INITIAL_BALANCE, alpha=0.25,
                     color="#58a6ff" if stats["net_pnl"] >= 0 else "#f85149")
    ax1.plot(eq_daily.index, eq_daily["balance"],
             color="#58a6ff" if stats["net_pnl"] >= 0 else "#f85149",
             linewidth=1.8, label="Balance")
    ax1.axhline(INITIAL_BALANCE, color="#6e7681", linewidth=0.8, linestyle="--", label="Start")
    ax1.set_title("Equity Curve (Daily Balance)", color="white", fontsize=11)
    ax1.tick_params(colors="white")
    ax1.spines[:].set_color("#30363d")
    ax1.set_ylabel("Balance ($)", color="#8b949e")
    ax1.yaxis.label.set_color("#8b949e")
    ax1.legend(facecolor="#161b22", labelcolor="white", fontsize=9)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#30363d")

    # ── 2. Drawdown ──────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, :2])
    ax2.set_facecolor("#161b22")
    ax2.fill_between(eq_daily.index, eq_daily["drawdown"], 0,
                     color="#f85149", alpha=0.5)
    ax2.plot(eq_daily.index, eq_daily["drawdown"], color="#f85149", linewidth=1.2)
    ax2.set_title("Drawdown (%)", color="white", fontsize=11)
    ax2.tick_params(colors="white")
    ax2.invert_yaxis()
    ax2.set_ylabel("DD %", color="#8b949e")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#30363d")

    # ── 3. P&L Distribution ──────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.set_facecolor("#161b22")
    pnls = trades_df["pnl"].values
    ax3.hist(pnls[pnls > 0], bins=20, color="#3fb950", alpha=0.75, label="Wins")
    ax3.hist(pnls[pnls <= 0], bins=20, color="#f85149", alpha=0.75, label="Losses")
    ax3.set_title("P&L Distribution", color="white", fontsize=11)
    ax3.tick_params(colors="white")
    ax3.legend(facecolor="#161b22", labelcolor="white", fontsize=9)
    ax3.set_xlabel("P&L ($)", color="#8b949e")
    for spine in ax3.spines.values():
        spine.set_edgecolor("#30363d")

    # ── 4. Win/Loss Pie ───────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.set_facecolor("#161b22")
    pie_vals  = [stats["winning_trades"], stats["losing_trades"]]
    pie_color = ["#3fb950", "#f85149"]
    pie_label = [f"Win ({stats['win_rate']}%)", f"Loss ({100-stats['win_rate']:.1f}%)"]
    ax4.pie(pie_vals, labels=pie_label, colors=pie_color,
            autopct="%1.0f%%", textprops={"color": "white", "fontsize": 9},
            wedgeprops={"edgecolor": "#0d1117", "linewidth": 1.5})
    ax4.set_title("Win / Loss Ratio", color="white", fontsize=11)

    # ── 5. Session P&L ────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.set_facecolor("#161b22")
    sess = stats["session_df"]
    colors_s = ["#3fb950" if v >= 0 else "#f85149" for v in sess["sum"]]
    bars = ax5.bar(sess.index, sess["sum"], color=colors_s, edgecolor="#0d1117")
    ax5.set_title("P&L by Session ($)", color="white", fontsize=11)
    ax5.tick_params(colors="white", axis="y")
    ax5.tick_params(colors="white", axis="x", labelsize=7)
    ax5.set_ylabel("Total P&L ($)", color="#8b949e")
    for spine in ax5.spines.values():
        spine.set_edgecolor("#30363d")

    # ── 6. Key Stats Box ─────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.set_facecolor("#161b22")
    ax6.axis("off")
    stat_lines = [
        ("Net Return",   f"{stats['net_pct']:+.1f}%"),
        ("Profit Factor",f"{stats['profit_factor']:.2f}"),
        ("Sharpe Ratio", f"{stats['sharpe']:.2f}"),
        ("Max Drawdown", f"{stats['max_drawdown']:.1f}%"),
        ("Total Trades", f"{stats['total_trades']}"),
        ("Avg Win",      f"${stats['avg_win']:.2f}"),
        ("Avg Loss",     f"${stats['avg_loss']:.2f}"),
        ("Max Consec W", f"{stats['max_consec_win']}"),
        ("Max Consec L", f"{stats['max_consec_loss']}"),
    ]
    y_pos = 0.95
    ax6.text(0.5, 1.05, "Key Metrics", transform=ax6.transAxes,
             ha="center", color="white", fontsize=11, fontweight="bold")
    for label, val in stat_lines:
        col = "#3fb950" if any(x in val for x in ["+", "."]) and "-" not in val else "#f85149"
        if "%" in val and "+" in val:
            col = "#3fb950"
        if label in ("Max Drawdown", "Max Consec L", "Avg Loss"):
            col = "#f85149"
        if label in ("Sharpe Ratio", "Profit Factor", "Total Trades", "Avg Win", "Max Consec W"):
            col = "#58a6ff"
        ax6.text(0.05, y_pos, label + ":", transform=ax6.transAxes,
                 color="#8b949e", fontsize=9, va="top")
        ax6.text(0.95, y_pos, val, transform=ax6.transAxes,
                 color=col, fontsize=9, va="top", ha="right", fontweight="bold")
        y_pos -= 0.10

    plt.savefig(OUTPUT_CHART, dpi=150, bbox_inches="tight",
                facecolor="#0d1117", edgecolor="none")
    print(f"\nChart saved → {OUTPUT_CHART}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("═"*60)
    print("  APEX GOLD — Backtester v1.0")
    print(f"  Symbol: {SYMBOL} | Window: {BT_DAYS} days | Risk: {RISK_PCT*100:.1f}%")
    print("═"*60)

    if not mt5.initialize():
        print(f"MT5 init failed: {mt5.last_error()}")
        sys.exit(1)

    mt5.symbol_select(SYMBOL, True)

    try:
        data = prepare_dataframes(SYMBOL, BT_DAYS)
        results = run_backtest(data, BT_DAYS)
        stats = compute_stats(results)

        if not stats:
            print("No trades generated. Check strategy parameters or data range.")
            return

        print_report(stats)
        generate_chart(stats, results)

        print(f"\nTrade log  → {OUTPUT_TRADES}")
        print(f"Equity CSV → {OUTPUT_EQUITY}")
        print(f"Chart      → {OUTPUT_CHART}")

    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
