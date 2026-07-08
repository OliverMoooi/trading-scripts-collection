"""
news_straddle_backtest.py — Historical Backtest for News Straddling Strategy
Tests the bot's exact logic against past high-impact USD events using MT5 M1 bar data.

Starting Account : $20  |  Leverage: 1:500  |  Symbol: XAUUSD
"""

import os
import sys
import datetime
from datetime import timezone, timedelta
import warnings
warnings.filterwarnings('ignore')

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

# ── Strategy Parameters (identical to live bot) ───────────────────────────────
OFFSET_PIPS      = 15.0   # Pips above/below price to place bracket orders
SL_PIPS          = 15.0   # Stop loss distance in pips  ← reduced from 20
TP_PIPS          = 30.0   # Take profit distance in pips ← reduced from 60 (2:1 RR)
TRAILING_TRIGGER = 10.0   # Move SL to break-even after this many profit pips ← reduced from 15
TRAILING_STEP    = 8.0    # Trail distance in pips ← reduced from 10
RISK_FACTOR      = 0.0005 # Lots per $ of account balance
MIN_LOTS         = 0.01
MAX_LOTS         = 1.0
STARTING_BALANCE = 20.0
SYMBOL           = "XAUUSD"
LEVERAGE         = 500
SPREAD_PIPS      = 2.0    # Simulated fixed spread (conservative for XAUUSD)
PIP_SIZE         = 0.10   # 1 pip = $0.10 price move for XAUUSD (2-decimal pricing)
PIP_VALUE_PER_LOT= 10.0   # $10 per pip per lot for XAUUSD (100 oz * $0.10)
SLIPPAGE_PIPS    = 1.0    # 1 pip slippage simulation on entry
MARGIN_PER_LOT   = 8.0    # Approximate margin for 0.01 lot at ~$4000 and 1:500 leverage

# ── Historical High-Impact USD Events ────────────────────────────────────────
# Sources: BLS/Fed schedules, ForexFactory archive
HISTORICAL_EVENTS = [
    # ── 2025 ──
    {"title": "Core PCE Dec 2024",      "time_utc": "2025-01-31 13:30:00"},
    {"title": "NFP Jan 2025",           "time_utc": "2025-02-07 13:30:00"},
    {"title": "CPI Jan 2025",           "time_utc": "2025-02-12 13:30:00"},
    {"title": "Core PCE Jan 2025",      "time_utc": "2025-02-28 13:30:00"},
    {"title": "NFP Feb 2025",           "time_utc": "2025-03-07 13:30:00"},
    {"title": "CPI Feb 2025",           "time_utc": "2025-03-12 13:30:00"},
    {"title": "FOMC Mar 2025",          "time_utc": "2025-03-19 18:00:00"},
    {"title": "Core PCE Feb 2025",      "time_utc": "2025-03-28 12:30:00"},
    {"title": "NFP Mar 2025",           "time_utc": "2025-04-04 12:30:00"},
    {"title": "CPI Mar 2025",           "time_utc": "2025-04-10 12:30:00"},
    {"title": "Core PCE Mar 2025",      "time_utc": "2025-04-25 12:30:00"},
    {"title": "GDP Q1 Advance 2025",    "time_utc": "2025-04-30 12:30:00"},
    {"title": "NFP Apr 2025",           "time_utc": "2025-05-02 12:30:00"},
    {"title": "FOMC May 2025",          "time_utc": "2025-05-07 18:00:00"},
    {"title": "CPI Apr 2025",           "time_utc": "2025-05-13 12:30:00"},
    {"title": "Retail Sales Apr 2025",  "time_utc": "2025-05-15 12:30:00"},
    {"title": "Core PCE Apr 2025",      "time_utc": "2025-05-30 12:30:00"},
    {"title": "NFP May 2025",           "time_utc": "2025-06-06 12:30:00"},
    {"title": "CPI May 2025",           "time_utc": "2025-06-11 12:30:00"},
    {"title": "FOMC Jun 2025",          "time_utc": "2025-06-18 18:00:00"},
    {"title": "GDP Q1 Final 2025",      "time_utc": "2025-06-26 12:30:00"},
    {"title": "Core PCE May 2025",      "time_utc": "2025-06-27 12:30:00"},
    {"title": "NFP Jun 2025",           "time_utc": "2025-07-03 12:30:00"},
    {"title": "CPI Jun 2025",           "time_utc": "2025-07-15 12:30:00"},
    {"title": "FOMC Jul 2025",          "time_utc": "2025-07-30 18:00:00"},
    {"title": "Core PCE Jun 2025",      "time_utc": "2025-07-25 12:30:00"},
    {"title": "NFP Jul 2025",           "time_utc": "2025-08-01 12:30:00"},
    {"title": "CPI Jul 2025",           "time_utc": "2025-08-13 12:30:00"},
    {"title": "Core PCE Jul 2025",      "time_utc": "2025-08-29 12:30:00"},
    {"title": "NFP Aug 2025",           "time_utc": "2025-09-05 12:30:00"},
    {"title": "CPI Aug 2025",           "time_utc": "2025-09-10 12:30:00"},
    {"title": "FOMC Sep 2025",          "time_utc": "2025-09-17 18:00:00"},
    {"title": "Core PCE Aug 2025",      "time_utc": "2025-09-26 12:30:00"},
    {"title": "NFP Sep 2025",           "time_utc": "2025-10-03 12:30:00"},
    {"title": "CPI Sep 2025",           "time_utc": "2025-10-15 12:30:00"},
    {"title": "Core PCE Sep 2025",      "time_utc": "2025-10-31 12:30:00"},
    {"title": "NFP Oct 2025",           "time_utc": "2025-11-07 13:30:00"},
    {"title": "FOMC Nov 2025",          "time_utc": "2025-11-07 19:00:00"},
    {"title": "CPI Oct 2025",           "time_utc": "2025-11-12 13:30:00"},
    {"title": "Core PCE Oct 2025",      "time_utc": "2025-11-26 13:30:00"},
    {"title": "NFP Nov 2025",           "time_utc": "2025-12-05 13:30:00"},
    {"title": "CPI Nov 2025",           "time_utc": "2025-12-10 13:30:00"},
    {"title": "FOMC Dec 2025",          "time_utc": "2025-12-17 19:00:00"},
    {"title": "Core PCE Nov 2025",      "time_utc": "2025-12-19 13:30:00"},
    # ── 2026 ──
    {"title": "NFP Dec 2025",           "time_utc": "2026-01-09 13:30:00"},
    {"title": "CPI Dec 2025",           "time_utc": "2026-01-15 13:30:00"},
    {"title": "Core PCE Dec 2025",      "time_utc": "2026-01-30 13:30:00"},
    {"title": "FOMC Jan 2026",          "time_utc": "2026-01-28 19:00:00"},
    {"title": "NFP Jan 2026",           "time_utc": "2026-02-06 13:30:00"},
    {"title": "CPI Jan 2026",           "time_utc": "2026-02-12 13:30:00"},
    {"title": "Core PCE Jan 2026",      "time_utc": "2026-02-27 13:30:00"},
    {"title": "NFP Feb 2026",           "time_utc": "2026-03-06 13:30:00"},
    {"title": "CPI Feb 2026",           "time_utc": "2026-03-11 12:30:00"},
    {"title": "FOMC Mar 2026",          "time_utc": "2026-03-18 18:00:00"},
    {"title": "Core PCE Feb 2026",      "time_utc": "2026-03-27 12:30:00"},
    {"title": "NFP Mar 2026",           "time_utc": "2026-04-03 12:30:00"},
    {"title": "CPI Mar 2026",           "time_utc": "2026-04-10 12:30:00"},
    {"title": "Core PCE Mar 2026",      "time_utc": "2026-03-27 12:30:00"},
    {"title": "GDP Q1 Advance 2026",    "time_utc": "2026-04-29 12:30:00"},
    {"title": "Core PCE Apr 2026",      "time_utc": "2026-04-30 12:30:00"},
    {"title": "NFP Apr 2026",           "time_utc": "2026-05-01 12:30:00"},
    {"title": "FOMC May 2026",          "time_utc": "2026-05-06 18:00:00"},
    {"title": "CPI Apr 2026",           "time_utc": "2026-05-13 12:30:00"},
    {"title": "Core PCE May 2026",      "time_utc": "2026-05-28 12:30:00"},
    {"title": "GDP Q1 Prelim 2026",     "time_utc": "2026-05-28 12:30:00"},
]


# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════

def calc_lot_size(balance: float) -> float:
    """Mirror the live bot's dynamic lot sizing."""
    lot = balance * RISK_FACTOR
    lot = max(MIN_LOTS, min(lot, MAX_LOTS))
    return round(lot, 2)


def pips_to_price(pips: float) -> float:
    return pips * PIP_SIZE


def pip_profit(pips: float, lots: float) -> float:
    """Dollar profit for a given pip move and lot size."""
    return pips * PIP_VALUE_PER_LOT * lots


def simulate_trade(entry_price: float, direction: str, lot_size: float,
                   bars_after: pd.DataFrame) -> dict:
    """
    Simulate a single trade through the post-event M1 bars.

    Parameters
    ----------
    entry_price : actual fill price (after slippage)
    direction   : 'BUY' or 'SELL'
    lot_size    : lot size for this trade
    bars_after  : DataFrame of M1 bars after entry (columns: open,high,low,close)

    Returns dict with: outcome, pips, profit, bars_held, exit_price
    """
    sl_dist   = SL_PIPS * PIP_SIZE
    tp_dist   = TP_PIPS * PIP_SIZE
    trail_trig= TRAILING_TRIGGER * PIP_SIZE
    trail_step= TRAILING_STEP * PIP_SIZE

    if direction == 'BUY':
        sl_price  = entry_price - sl_dist
        tp_price  = entry_price + tp_dist
    else:
        sl_price  = entry_price + sl_dist
        tp_price  = entry_price - tp_dist

    be_active = False

    for i, row in enumerate(bars_after.itertuples()):
        if direction == 'BUY':
            # Price for profit calc is the bid (= close of bid bar)
            current_high = row.high
            current_low  = row.low

            # Check TP hit
            if current_high >= tp_price:
                exit_price = tp_price
                pips_gained = (exit_price - entry_price) / PIP_SIZE
                return {
                    "outcome": "TP",
                    "pips": round(pips_gained, 1),
                    "profit": round(pip_profit(pips_gained, lot_size), 2),
                    "bars_held": i + 1,
                    "exit_price": exit_price,
                }

            # Check SL hit
            if current_low <= sl_price:
                exit_price = sl_price
                pips_lost  = (entry_price - exit_price) / PIP_SIZE
                return {
                    "outcome": "BE" if be_active else "SL",
                    "pips": round(-pips_lost, 1),
                    "profit": round(-pip_profit(pips_lost, lot_size), 2),
                    "bars_held": i + 1,
                    "exit_price": exit_price,
                }

            # Break-even logic
            profit_pips = (row.close - entry_price) / PIP_SIZE
            if profit_pips >= TRAILING_TRIGGER and not be_active:
                sl_price  = entry_price  # move SL to break-even
                be_active = True

            # Trailing stop
            if profit_pips >= TRAILING_TRIGGER + TRAILING_STEP:
                new_sl = row.close - trail_step
                if new_sl > sl_price:
                    sl_price = new_sl

        else:  # SELL
            current_high = row.high
            current_low  = row.low

            # Check TP hit
            if current_low <= tp_price:
                exit_price = tp_price
                pips_gained = (entry_price - exit_price) / PIP_SIZE
                return {
                    "outcome": "TP",
                    "pips": round(pips_gained, 1),
                    "profit": round(pip_profit(pips_gained, lot_size), 2),
                    "bars_held": i + 1,
                    "exit_price": exit_price,
                }

            # Check SL hit
            if current_high >= sl_price:
                exit_price = sl_price
                pips_lost  = (exit_price - entry_price) / PIP_SIZE
                return {
                    "outcome": "BE" if be_active else "SL",
                    "pips": round(-pips_lost, 1),
                    "profit": round(-pip_profit(pips_lost, lot_size), 2),
                    "bars_held": i + 1,
                    "exit_price": exit_price,
                }

            # Break-even logic
            profit_pips = (entry_price - row.close) / PIP_SIZE
            if profit_pips >= TRAILING_TRIGGER and not be_active:
                sl_price  = entry_price
                be_active = True

            # Trailing stop
            if profit_pips >= TRAILING_TRIGGER + TRAILING_STEP:
                new_sl = row.close + trail_step
                if new_sl < sl_price:
                    sl_price = new_sl

    # Trade still open at end of data window — close at last bar close
    last_close = bars_after.iloc[-1]['close']
    if direction == 'BUY':
        pips = (last_close - entry_price) / PIP_SIZE
    else:
        pips = (entry_price - last_close) / PIP_SIZE
    return {
        "outcome": "TIMEOUT",
        "pips": round(pips, 1),
        "profit": round(pip_profit(abs(pips), lot_size) * (1 if pips > 0 else -1), 2),
        "bars_held": len(bars_after),
        "exit_price": last_close,
    }


# ════════════════════════════════════════════════════════════════════════════
# CORE BACKTEST LOOP
# ════════════════════════════════════════════════════════════════════════════

def run_backtest():
    print("=" * 70)
    print("  NEWS STRADDLE BACKTEST — XAUUSD | $20 Start | 1:500 | SL=15pip TP=30pip (2:1 RR)")
    print("=" * 70)

    if not mt5.initialize():
        print(f"[ERROR] MT5 init failed: {mt5.last_error()}")
        sys.exit(1)

    if not mt5.symbol_select(SYMBOL, True):
        print(f"[ERROR] Cannot select symbol {SYMBOL}")
        mt5.shutdown()
        sys.exit(1)

    balance       = STARTING_BALANCE
    trades        = []
    skipped       = 0
    seen_dates    = set()  # Deduplicate events on same day+time

    for ev in sorted(HISTORICAL_EVENTS, key=lambda x: x["time_utc"]):
        title    = ev["title"]
        ev_time  = datetime.datetime.strptime(ev["time_utc"], "%Y-%m-%d %H:%M:%S")
        ev_time  = ev_time.replace(tzinfo=timezone.utc)

        # Skip future events
        if ev_time >= datetime.datetime.now(timezone.utc):
            continue

        # Deduplicate same timestamp
        ts_key = ev["time_utc"]
        if ts_key in seen_dates:
            continue
        seen_dates.add(ts_key)

        # ── Fetch M1 bars: 5 min before and 60 min after the event ───────
        fetch_from = ev_time - timedelta(minutes=5)
        fetch_to   = ev_time + timedelta(minutes=61)

        rates = mt5.copy_rates_range(SYMBOL, mt5.TIMEFRAME_M1,
                                     fetch_from, fetch_to)

        if rates is None or len(rates) < 10:
            print(f"  [SKIP] {title} — insufficient M1 data")
            skipped += 1
            continue

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
        df.set_index('time', inplace=True)

        # ── Pre-event price: last bar before news_time ───────────────────
        pre_event = df[df.index < ev_time]
        if pre_event.empty:
            print(f"  [SKIP] {title} — no pre-event bars")
            skipped += 1
            continue

        ref_close = pre_event.iloc[-1]['close']
        ref_time  = pre_event.index[-1]

        # Simulate bid/ask (MT5 bars are bid-based)
        half_spread = (SPREAD_PIPS * PIP_SIZE) / 2
        sim_bid     = ref_close
        sim_ask     = ref_close + (SPREAD_PIPS * PIP_SIZE)

        # ── Bracket levels ────────────────────────────────────────────────
        offset         = OFFSET_PIPS * PIP_SIZE
        buy_stop_price = sim_ask + offset    # Buy Stop above ask
        sell_stop_price= sim_bid - offset    # Sell Stop below bid
        sl_slip        = SLIPPAGE_PIPS * PIP_SIZE

        # ── Lot size based on current balance ────────────────────────────
        lot = calc_lot_size(balance)

        # Margin check: need at least $8 per 0.01 lot, plus a buffer
        required_margin = (lot / 0.01) * MARGIN_PER_LOT
        if required_margin > balance * 0.5:
            print(f"  [SKIP] {title} — margin ${required_margin:.2f} > 50% balance ${balance:.2f}")
            skipped += 1
            continue

        # ── Post-event bars ───────────────────────────────────────────────
        post_bars = df[df.index >= ev_time].copy()
        if post_bars.empty or len(post_bars) < 2:
            print(f"  [SKIP] {title} — no post-event bars")
            skipped += 1
            continue

        # ── Determine which bracket triggered first ───────────────────────
        direction      = None
        entry_price    = None
        bars_to_trigger= 0

        for bar_i, row in enumerate(post_bars.itertuples()):
            hit_buy  = row.high >= buy_stop_price
            hit_sell = row.low  <= sell_stop_price

            if hit_buy and hit_sell:
                # Whipsaw bar — determine direction from body
                if row.close >= row.open:
                    direction   = 'BUY'
                    entry_price = buy_stop_price + sl_slip
                else:
                    direction   = 'SELL'
                    entry_price = sell_stop_price - sl_slip
                bars_to_trigger = bar_i + 1
                break
            elif hit_buy:
                direction   = 'BUY'
                entry_price = buy_stop_price + sl_slip
                bars_to_trigger = bar_i + 1
                break
            elif hit_sell:
                direction   = 'SELL'
                entry_price = sell_stop_price - sl_slip
                bars_to_trigger = bar_i + 1
                break

        if direction is None:
            print(f"  [MISS] {title} @ {ev_time.strftime('%Y-%m-%d %H:%M')} UTC — "
                  f"neither bracket triggered in {len(post_bars)} bars "
                  f"(Price range: {post_bars['high'].max():.2f}-{post_bars['low'].min():.2f}, "
                  f"Buy Stop: {buy_stop_price:.2f}, Sell Stop: {sell_stop_price:.2f})")
            continue

        # ── Simulate the trade from trigger point ─────────────────────────
        # Bars after trigger (skip the trigger bar itself for clean logic)
        after_trigger = post_bars.iloc[bars_to_trigger:].copy()
        if after_trigger.empty:
            after_trigger = post_bars.iloc[-1:].copy()

        result = simulate_trade(entry_price, direction, lot, after_trigger)

        prev_balance = balance
        balance     += result["profit"]
        balance      = round(max(0, balance), 2)

        trades.append({
            "date":          ev_time.strftime("%Y-%m-%d"),
            "time":          ev_time.strftime("%H:%M"),
            "event":         title,
            "direction":     direction,
            "lots":          lot,
            "entry":         round(entry_price, 2),
            "exit":          round(result["exit_price"], 2),
            "outcome":       result["outcome"],
            "pips":          result["pips"],
            "profit":        result["profit"],
            "balance":       balance,
            "bars_to_trig":  bars_to_trigger,
        })

        icon = "✅" if result["profit"] >= 0 else "❌"
        print(f"  {icon} {title:35s} | {direction:4s} {lot:.2f}L | "
              f"Entry: {entry_price:.2f} | {result['outcome']:7s} | "
              f"{result['pips']:+.1f} pips | ${result['profit']:+.2f} | "
              f"Balance: ${balance:.2f}")

    mt5.shutdown()
    return trades, skipped


# ════════════════════════════════════════════════════════════════════════════
# REPORT & CHARTS
# ════════════════════════════════════════════════════════════════════════════

def generate_report(trades: list, skipped: int):
    if not trades:
        print("\n[!] No trades to report.")
        return

    df = pd.DataFrame(trades)

    # ── Statistics ────────────────────────────────────────────────────────
    total_trades  = len(df)
    wins          = df[df['profit'] > 0]
    losses        = df[df['profit'] < 0]
    be_trades     = df[df['outcome'] == 'BE']
    tp_trades     = df[df['outcome'] == 'TP']
    sl_trades     = df[df['outcome'] == 'SL']
    timeout_trades= df[df['outcome'] == 'TIMEOUT']

    win_rate      = len(wins) / total_trades * 100
    total_profit  = df['profit'].sum()
    gross_profit  = wins['profit'].sum() if len(wins) > 0 else 0
    gross_loss    = losses['profit'].sum() if len(losses) > 0 else 0
    profit_factor = abs(gross_profit / gross_loss) if gross_loss != 0 else float('inf')
    avg_win       = wins['profit'].mean() if len(wins) > 0 else 0
    avg_loss      = losses['profit'].mean() if len(losses) > 0 else 0
    best_trade    = df['profit'].max()
    worst_trade   = df['profit'].min()
    avg_pips      = df['pips'].mean()
    final_balance = df['balance'].iloc[-1]
    roi_pct       = (final_balance - STARTING_BALANCE) / STARTING_BALANCE * 100

    # Max drawdown
    equity_curve  = [STARTING_BALANCE] + df['balance'].tolist()
    peak          = equity_curve[0]
    max_dd        = 0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak * 100
        if dd > max_dd:
            max_dd = dd

    print("\n" + "=" * 70)
    print("  BACKTEST RESULTS SUMMARY")
    print("=" * 70)
    print(f"  Period        : {df['date'].iloc[0]}  →  {df['date'].iloc[-1]}")
    print(f"  Starting Bal  : ${STARTING_BALANCE:.2f}")
    print(f"  Final Balance : ${final_balance:.2f}")
    print(f"  Total Return  : {roi_pct:+.1f}%")
    print(f"  Total Trades  : {total_trades}  (skipped: {skipped})")
    print(f"  Win Rate      : {win_rate:.1f}%")
    print(f"  TP Hits       : {len(tp_trades)}  |  SL Hits: {len(sl_trades)}  |  "
          f"BE: {len(be_trades)}  |  Timeout: {len(timeout_trades)}")
    print(f"  Profit Factor : {profit_factor:.2f}")
    print(f"  Avg Win       : ${avg_win:.2f}")
    print(f"  Avg Loss      : ${avg_loss:.2f}")
    print(f"  Best Trade    : ${best_trade:.2f}")
    print(f"  Worst Trade   : ${worst_trade:.2f}")
    print(f"  Avg Pips/Trade: {avg_pips:+.1f}")
    print(f"  Max Drawdown  : {max_dd:.1f}%")
    print("=" * 70)

    # ── Chart ─────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 11), facecolor='#0d1117')
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    ax_equity   = fig.add_subplot(gs[0, :])   # Full width equity curve
    ax_pips     = fig.add_subplot(gs[1, 0])   # Pips per trade bar
    ax_monthly  = fig.add_subplot(gs[1, 1])   # Monthly P&L
    ax_dist     = fig.add_subplot(gs[2, 0])   # Profit distribution
    ax_stats    = fig.add_subplot(gs[2, 1])   # Stats text box

    for ax in [ax_equity, ax_pips, ax_monthly, ax_dist, ax_stats]:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e', labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')

    # Color palette
    GREEN  = '#3fb950'
    RED    = '#f85149'
    GOLD   = '#d29922'
    BLUE   = '#58a6ff'
    PURPLE = '#bc8cff'
    BG     = '#0d1117'
    GRID   = '#21262d'

    # ── 1. Equity Curve ───────────────────────────────────────────────────
    equity_vals  = [STARTING_BALANCE] + df['balance'].tolist()
    equity_dates = [df['date'].iloc[0]] + df['date'].tolist()
    x_idx        = list(range(len(equity_vals)))

    ax_equity.fill_between(x_idx, STARTING_BALANCE, equity_vals,
                           where=[v >= STARTING_BALANCE for v in equity_vals],
                           color=GREEN, alpha=0.2)
    ax_equity.fill_between(x_idx, STARTING_BALANCE, equity_vals,
                           where=[v < STARTING_BALANCE for v in equity_vals],
                           color=RED, alpha=0.2)
    ax_equity.plot(x_idx, equity_vals, color=GOLD, linewidth=2, zorder=3)
    ax_equity.axhline(STARTING_BALANCE, color='#30363d', linewidth=1, linestyle='--')
    ax_equity.scatter(x_idx[0], equity_vals[0], color=BLUE, s=60, zorder=5)
    ax_equity.scatter(x_idx[-1], equity_vals[-1], color=GOLD, s=80, zorder=5)

    ax_equity.set_title('Equity Curve', color='#e6edf3', fontsize=12, fontweight='bold', pad=8)
    ax_equity.set_xlabel('Trade #', color='#8b949e', fontsize=9)
    ax_equity.set_ylabel('Balance ($)', color='#8b949e', fontsize=9)
    ax_equity.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax_equity.set_axisbelow(True)

    # Annotate start/end
    ax_equity.annotate(f'Start: ${STARTING_BALANCE:.2f}',
                       xy=(0, STARTING_BALANCE), xytext=(2, STARTING_BALANCE * 1.05),
                       color=BLUE, fontsize=8)
    ax_equity.annotate(f'End: ${final_balance:.2f}',
                       xy=(len(equity_vals)-1, final_balance),
                       xytext=(len(equity_vals)-5, final_balance * 1.02),
                       color=GOLD, fontsize=8)

    # ── 2. Pips per trade bar chart ───────────────────────────────────────
    colors_pips = [GREEN if p >= 0 else RED for p in df['pips']]
    ax_pips.bar(range(len(df)), df['pips'], color=colors_pips, width=0.8, alpha=0.85)
    ax_pips.axhline(0, color='#30363d', linewidth=1)
    ax_pips.set_title('Pips per Trade', color='#e6edf3', fontsize=10, fontweight='bold', pad=6)
    ax_pips.set_xlabel('Trade #', color='#8b949e', fontsize=8)
    ax_pips.set_ylabel('Pips', color='#8b949e', fontsize=8)
    ax_pips.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax_pips.set_axisbelow(True)

    # ── 3. Monthly P&L ────────────────────────────────────────────────────
    df['month'] = pd.to_datetime(df['date']).dt.to_period('M').astype(str)
    monthly     = df.groupby('month')['profit'].sum().reset_index()
    m_colors    = [GREEN if v >= 0 else RED for v in monthly['profit']]
    ax_monthly.bar(range(len(monthly)), monthly['profit'], color=m_colors, width=0.7, alpha=0.85)
    ax_monthly.axhline(0, color='#30363d', linewidth=1)
    ax_monthly.set_title('Monthly P&L ($)', color='#e6edf3', fontsize=10, fontweight='bold', pad=6)
    ax_monthly.set_xticks(range(len(monthly)))
    ax_monthly.set_xticklabels(
        [m[-5:] for m in monthly['month']],
        rotation=45, ha='right', color='#8b949e', fontsize=7
    )
    ax_monthly.set_ylabel('Profit ($)', color='#8b949e', fontsize=8)
    ax_monthly.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax_monthly.set_axisbelow(True)

    # ── 4. Profit distribution histogram ─────────────────────────────────
    ax_dist.hist(df['profit'], bins=20, color=PURPLE, edgecolor='#30363d', alpha=0.85)
    ax_dist.axvline(0, color=RED, linewidth=1, linestyle='--')
    ax_dist.axvline(df['profit'].mean(), color=GOLD, linewidth=1.5, linestyle='-',
                    label=f"Avg: ${df['profit'].mean():.2f}")
    ax_dist.set_title('Profit Distribution', color='#e6edf3', fontsize=10, fontweight='bold', pad=6)
    ax_dist.set_xlabel('Profit ($)', color='#8b949e', fontsize=8)
    ax_dist.set_ylabel('Count', color='#8b949e', fontsize=8)
    ax_dist.legend(fontsize=8, facecolor='#161b22', edgecolor='#30363d', labelcolor='#8b949e')
    ax_dist.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax_dist.set_axisbelow(True)

    # ── 5. Stats text box ─────────────────────────────────────────────────
    ax_stats.axis('off')
    stats_text = (
        f"  📊 STRATEGY STATISTICS\n"
        f"  {'─'*32}\n"
        f"  Start Balance   :  ${STARTING_BALANCE:.2f}\n"
        f"  Final Balance   :  ${final_balance:.2f}\n"
        f"  Total Return    :  {roi_pct:+.1f}%\n"
        f"  Total Trades    :  {total_trades}\n"
        f"  Win Rate        :  {win_rate:.1f}%\n"
        f"  Profit Factor   :  {profit_factor:.2f}\n"
        f"  Avg Win         :  ${avg_win:.2f}\n"
        f"  Avg Loss        :  ${avg_loss:.2f}\n"
        f"  Best Trade      :  ${best_trade:.2f}\n"
        f"  Worst Trade     :  ${worst_trade:.2f}\n"
        f"  Max Drawdown    :  {max_dd:.1f}%\n"
        f"  Avg Pips/Trade  :  {avg_pips:+.1f}\n"
        f"  {'─'*32}\n"
        f"  TP:{len(tp_trades)}  SL:{len(sl_trades)}  "
        f"BE:{len(be_trades)}  TO:{len(timeout_trades)}\n"
    )
    ax_stats.text(0.02, 0.98, stats_text, transform=ax_stats.transAxes,
                  verticalalignment='top', fontsize=9,
                  fontfamily='monospace',
                  color='#e6edf3',
                  bbox=dict(boxstyle='round,pad=0.5', facecolor='#161b22',
                            edgecolor='#30363d', alpha=0.9))

    fig.suptitle('News Straddle Bot — Backtest v2 (XAUUSD, $20 Start | SL=15pip / TP=30pip)',  
                 color='#e6edf3', fontsize=14, fontweight='bold', y=0.98)

    out_path = r'c:\Temp\news_straddle_backtest_report_v2.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=BG)
    print(f"\n  Chart saved → {out_path}")

    # Save trade log CSV
    csv_path = r'c:\Temp\news_straddle_backtest_trades_v2.csv'
    df.to_csv(csv_path, index=False)
    print(f"  Trade log  → {csv_path}")


# ════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    trades, skipped = run_backtest()
    generate_report(trades, skipped)
