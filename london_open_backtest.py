"""
london_open_backtest.py — 15-Minute London Open Breakout Strategy Backtester
=============================================================================
Combines MT5 data access, New York Close timezone correction, and precise
bar-by-bar backtesting of the London Open Breakout (ORB) strategy.

Key features:
  • Correctly maps MT5 server time to UTC
  • Consolidation Range: 07:00 - 08:00 UTC (Frankfurt session)
  • Trading Window: 08:00 - 12:00 UTC (London Morning session)
  • Entry options: Candle Close vs Intraday Touch
  • Stop Loss options: Range Opposite, Range Mid, Fixed Pips, Breakout Candle Extreme
  • Take Profit options: Risk-to-Reward (1:1.5, 1:2, 1:3), Range Height projection
  • Dynamic lot sizing based on account balance & risk percentage
  • EOD Exit: Force-closes any open trade at 18:00 UTC
  • Visual Dashboard: Plots equity, drawdown, P&L distribution, and key statistics
"""

import sys
import os
import csv
import math
import argparse
import datetime
import shutil
from datetime import timezone, timedelta
from zoneinfo import ZoneInfo

# Reconfigure stdout to support UTF-8 (prevents UnicodeEncodeError on Windows terminals)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG & DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_SYMBOL = "XAUUSD"
DEFAULT_DAYS = 180
DEFAULT_INITIAL_BALANCE = 10000.0
DEFAULT_RISK_PCT = 1.0  # 1% risk per trade

# Use absolute paths based on the script's directory (MT5 can change the CWD on init)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_TRADES = os.path.join(SCRIPT_DIR, "london_open_trades.csv")
OUTPUT_EQUITY = os.path.join(SCRIPT_DIR, "london_open_equity.csv")
OUTPUT_CHART = os.path.join(SCRIPT_DIR, "london_open_report.png")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_server_to_utc_offset(df: pd.DataFrame) -> int:
    """
    MT5 server time is aligned with New York Close (US Eastern Time + 7 hours).
    We convert server time to UTC by:
      1. Converting server timestamp to UTC naive (raw timestamp).
      2. Subtracting 7 hours to get NY naive time.
      3. Localizing NY naive time to 'America/New_York' timezone (handling DST).
      4. Converting NY timezone-aware datetime to UTC timezone-aware datetime.
    This function tests if zoneinfo works and returns the timezone corrected series.
    """
    try:
        ny_tz = ZoneInfo("America/New_York")
        utc_tz = ZoneInfo("UTC")
        # Subtract 7 hours from the raw integer timestamp (in seconds)
        ny_naive = pd.to_datetime(df["time"] - 7 * 3600, unit="s")
        # Localize to NY, then convert to UTC
        times_utc = ny_naive.dt.tz_localize("America/New_York", ambiguous="NaT").dt.tz_convert("UTC")
        # Forward fill any NaT created during DST transitions
        times_utc = times_utc.ffill()
        return times_utc
    except Exception as e:
        print(f"[WARNING] Timezone localization failed: {e}. Falling back to default UTC+3 offset.")
        # Fallback to simple +3 hours offset (common for EEST)
        return pd.to_datetime(df["time"] - 3 * 3600, unit="s", utc=True)


# ─────────────────────────────────────────────────────────────────────────────
# BACKTEST ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame, symbol: str, args) -> dict:
    print(f"\n[RUN] Running backtest simulation on {len(df):,} bars...")
    
    # Get MT5 symbol parameters for correct lot sizing and PnL calculation
    sym_info = mt5.symbol_info(symbol)
    if sym_info is None:
        print(f"[WARNING] Symbol {symbol} not found in MT5. Using standard defaults based on name.")
        # Detect if Forex pair or Gold to apply correct settings
        is_forex = any(pair in symbol for pair in ["EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY"])
        if is_forex and "XAU" not in symbol:
            tick_size = 0.00001
            tick_value = 1.0
            min_lot = 0.01
            max_lot = 100.0
            contract_size = 100000.0
        else:
            tick_size = 0.01
            tick_value = 1.0
            min_lot = 0.01
            max_lot = 100.0
            contract_size = 100.0
    else:
        tick_size = sym_info.trade_tick_size
        tick_value = sym_info.trade_tick_value
        min_lot = sym_info.volume_min
        max_lot = sym_info.volume_max
        contract_size = sym_info.trade_contract_size
        print(f"  MT5 Symbol Settings: Tick Size={tick_size}, Tick Value={tick_value}, Contract Size={contract_size}")

    balance = args.initial_balance
    peak_eq = balance
    max_dd = 0.0
    
    trades = []
    equity_curve = []
    
    # Group the historical M15 data by UTC day
    df["utc_date"] = df["time_utc"].dt.date
    grouped = df.groupby("utc_date")
    
    trade_id = 0
    
    print(f"  Total trading days to scan: {len(grouped)}")
    
    for date, day_df in grouped:
        # We need to make sure the day has enough candles
        if len(day_df) < 15:
            continue
        
        # Sort candles by UTC time
        day_df = day_df.sort_index()
        
        # 1. Identify the consolidation range: 07:00 UTC to 08:00 UTC (exclusive of 08:00)
        # That means candles starting at 07:00, 07:15, 07:30, and 07:45 UTC
        range_candles = day_df[(day_df["time_utc"].dt.hour == 7)]
        
        if len(range_candles) < 4:
            # Not enough data for the range
            continue
            
        range_high = float(range_candles["high"].max())
        range_low = float(range_candles["low"].min())
        range_height = range_high - range_low
        
        # 2. Trading window: 08:00 UTC to 12:00 UTC (inclusive of 08:00, up to 11:45 candle)
        trading_candles = day_df[(day_df["time_utc"].dt.hour >= 8) & (day_df["time_utc"].dt.hour < 12)]
        
        if len(trading_candles) == 0:
            continue
            
        # 3. Rest of the day for managing open trades: up to 18:00 UTC
        # We can scan candles sequentially starting from 08:00 UTC
        all_bars_from_open = day_df[day_df["time_utc"].dt.hour >= 8]
        
        active_trade = None
        traded_today = False
        
        for idx, bar in all_bars_from_open.iterrows():
            bar_time = bar["time_utc"]
            h, m = bar_time.hour, bar_time.minute
            
            # Record equity at each bar (equity = balance + floating PnL)
            floating_pnl = 0.0
            if active_trade:
                # Calculate floating PnL
                if active_trade["direction"] == "BUY":
                    diff = bar["close"] - active_trade["entry_price"]
                else:
                    diff = active_trade["entry_price"] - bar["close"]
                floating_pnl = active_trade["lots"] * (diff / tick_size) * tick_value
                
            equity = round(balance + floating_pnl, 2)
            peak_eq = max(peak_eq, equity)
            dd = (peak_eq - equity) / peak_eq * 100
            max_dd = max(max_dd, dd)
            
            equity_curve.append({
                "time": bar_time.isoformat(),
                "balance": balance,
                "equity": equity,
                "drawdown": round(dd, 2),
            })
            
            # A. If in trade, manage it
            if active_trade:
                closed = False
                exit_price = 0.0
                exit_reason = ""
                
                # Check for SL or TP hits
                if active_trade["direction"] == "BUY":
                    # Check SL hit
                    if bar["low"] <= active_trade["sl"]:
                        closed = True
                        exit_price = active_trade["sl"]
                        exit_reason = "SL"
                    # Check TP hit
                    elif bar["high"] >= active_trade["tp"]:
                        closed = True
                        exit_price = active_trade["tp"]
                        exit_reason = "TP"
                else:  # SELL
                    # Check SL hit
                    if bar["high"] >= active_trade["sl"]:
                        closed = True
                        exit_price = active_trade["sl"]
                        exit_reason = "SL"
                    # Check TP hit
                    elif bar["low"] <= active_trade["tp"]:
                        closed = True
                        exit_price = active_trade["tp"]
                        exit_reason = "TP"
                
                # Force close at EOD (18:00 UTC)
                if not closed and h >= 18:
                    closed = True
                    exit_price = bar["close"]
                    exit_reason = "EOD"
                    
                if closed:
                    # Calculate final PnL
                    if active_trade["direction"] == "BUY":
                        pnl = active_trade["lots"] * ((exit_price - active_trade["entry_price"]) / tick_size) * tick_value
                    else:
                        pnl = active_trade["lots"] * ((active_trade["entry_price"] - exit_price) / tick_size) * tick_value
                    
                    balance = round(balance + pnl, 2)
                    
                    # Log the trade
                    trade_id += 1
                    trades.append([
                        trade_id,
                        active_trade["entry_time"].isoformat(),
                        bar_time.isoformat(),
                        active_trade["direction"],
                        active_trade["entry_price"],
                        exit_price,
                        active_trade["sl"],
                        active_trade["tp"],
                        active_trade["lots"],
                        round(pnl, 2),
                        round(pnl / args.initial_balance * 100, 2),
                        exit_reason,
                        balance,
                        round(range_height, 2)
                    ])
                    
                    active_trade = None
                    # Do not enter any more trades today
                    continue
                    
            # B. Look for breakout entries if we haven't traded yet today and are in the trading window (08:00 - 12:00 UTC)
            if not traded_today and not active_trade and (8 <= h < 12):
                signal = None
                entry_price = 0.0
                breakout_bar = bar
                
                if args.entry_style == "close":
                    # Wait for M15 candle close outside the range
                    if bar["close"] > range_high:
                        signal = "BUY"
                        entry_price = bar["close"]
                    elif bar["close"] < range_low:
                        signal = "SELL"
                        entry_price = bar["close"]
                else:
                    # Touch entry: if bar high/low breaches the range boundary
                    # To be conservative, check if open is inside range
                    if bar["open"] <= range_high and bar["high"] > range_high:
                        signal = "BUY"
                        entry_price = range_high
                    elif bar["open"] >= range_low and bar["low"] < range_low:
                        signal = "SELL"
                        entry_price = range_low
                
                if signal:
                    # Calculate Stop Loss (SL)
                    if args.sl_style == "opposite_range":
                        sl = range_low if signal == "BUY" else range_high
                    elif args.sl_style == "mid_range":
                        sl = (range_high + range_low) / 2
                    elif args.sl_style == "fixed":
                        pips_to_price = args.sl_fixed_pips * (10 * tick_size if "XAU" in symbol else tick_size)
                        sl = entry_price - pips_to_price if signal == "BUY" else entry_price + pips_to_price
                    elif args.sl_style == "breakout_candle" and args.entry_style == "close":
                        sl = bar["low"] if signal == "BUY" else bar["high"]
                    else:
                        sl = range_low if signal == "BUY" else range_high
                    
                    # Round SL to tick size
                    sl = round(round(sl / tick_size) * tick_size, 5)
                    
                    # Calculate Take Profit (TP)
                    sl_dist = abs(entry_price - sl)
                    if sl_dist == 0:
                        continue  # Avoid divide by zero
                        
                    # Check if tp_style is rr_X_Y or X.Y
                    is_numeric_rr = False
                    if args.tp_style.startswith("rr_"):
                        is_numeric_rr = True
                    else:
                        try:
                            float(args.tp_style)
                            is_numeric_rr = True
                        except ValueError:
                            pass
                            
                    if is_numeric_rr:
                        try:
                            if args.tp_style.startswith("rr_"):
                                mult_str = args.tp_style[3:].replace("_", ".")
                            else:
                                mult_str = args.tp_style
                            mult = float(mult_str)
                        except ValueError:
                            mult = 1.5
                        tp = entry_price + mult * sl_dist if signal == "BUY" else entry_price - mult * sl_dist
                    elif args.tp_style == "range_height":
                        tp = entry_price + range_height if signal == "BUY" else entry_price - range_height
                    else:
                        tp = entry_price + 1.5 * sl_dist if signal == "BUY" else entry_price - 1.5 * sl_dist
                    
                    # Round TP to tick size
                    tp = round(round(tp / tick_size) * tick_size, 5)
                    
                    # Calculate Lot Size (Risk-based)
                    risk_usd = balance * (args.risk / 100.0)
                    lots = risk_usd / ((sl_dist / tick_size) * tick_value)
                    lots = max(min_lot, min(round(lots, 2), max_lot))
                    
                    active_trade = {
                        "direction": signal,
                        "entry_price": entry_price,
                        "sl": sl,
                        "tp": tp,
                        "lots": lots,
                        "entry_time": bar_time
                    }
                    traded_today = True

    # If any trade remains open at the very end of the backtest
    if active_trade:
        last_bar = df.iloc[-1]
        exit_price = last_bar["close"]
        if active_trade["direction"] == "BUY":
            pnl = active_trade["lots"] * ((exit_price - active_trade["entry_price"]) / tick_size) * tick_value
        else:
            pnl = active_trade["lots"] * ((active_trade["entry_price"] - exit_price) / tick_size) * tick_value
            
        balance = round(balance + pnl, 2)
        trade_id += 1
        trades.append([
            trade_id,
            active_trade["entry_time"].isoformat(),
            last_bar["time_utc"].isoformat(),
            active_trade["direction"],
            active_trade["entry_price"],
            exit_price,
            active_trade["sl"],
            active_trade["tp"],
            active_trade["lots"],
            round(pnl, 2),
            round(pnl / args.initial_balance * 100, 2),
            "EOD_END",
            balance,
            0.0
        ])
        
    eq_df = pd.DataFrame(equity_curve)
    eq_df.to_csv(OUTPUT_EQUITY, index=False)
    
    # Save trades to CSV
    headers = [
        "id", "entry_time", "exit_time", "action", "entry", "exit",
        "sl", "tp", "lots", "pnl", "pnl_pct", "result", "balance", "range_height"
    ]
    with open(OUTPUT_TRADES, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(trades)
        
    return {
        "trades": trades,
        "equity_curve": eq_df,
        "final_balance": balance,
        "max_drawdown": max_dd,
        "trade_count": trade_id,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_stats(results: dict, args) -> dict:
    trades_raw = results["trades"]
    if not trades_raw:
        return {}
        
    df = pd.DataFrame(trades_raw, columns=[
        "id", "entry_time", "exit_time", "action", "entry", "exit",
        "sl", "tp", "lots", "pnl", "pnl_pct", "result", "balance", "range_height"
    ])
    
    wins = df[df["pnl"] > 0]
    losses = df[df["pnl"] <= 0]
    
    win_rate = len(wins) / len(df) * 100 if len(df) > 0 else 0
    avg_win = wins["pnl"].mean() if len(wins) > 0 else 0
    avg_loss = losses["pnl"].mean() if len(losses) > 0 else 0
    
    gross_wins = wins["pnl"].sum()
    gross_losses = abs(losses["pnl"].sum())
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    
    net_pnl = results["final_balance"] - args.initial_balance
    net_pct = net_pnl / args.initial_balance * 100
    
    # Sharpe (simplified annualized on daily returns)
    eq_df = results["equity_curve"].copy()
    eq_df["balance"] = eq_df["balance"].astype(float)
    eq_df["time"] = pd.to_datetime(eq_df["time"], utc=True)
    daily_bal = eq_df.set_index("time")["balance"].resample("D").last().dropna()
    daily_ret = daily_bal.pct_change().dropna()
    
    # Using 252 trading days per year
    sharpe = (daily_ret.mean() / daily_ret.std() * math.sqrt(252)) if daily_ret.std() > 0 else 0
    
    # Consecutive wins/losses
    pnl_list = df["pnl"].tolist()
    max_consec_win = max_consec_loss = cur_w = cur_l = 0
    for p in pnl_list:
        if p > 0:
            cur_w += 1
            cur_l = 0
        else:
            cur_l += 1
            cur_w = 0
        max_consec_win = max(max_consec_win, cur_w)
        max_consec_loss = max(max_consec_loss, cur_l)
        
    # Stats by direction
    action_df = df.groupby("action")["pnl"].agg(["sum", "count", "mean"])
    
    # Stats by exit reason
    reason_df = df.groupby("result")["pnl"].agg(["sum", "count"])
    
    return {
        "total_trades": len(df),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "net_pnl": round(net_pnl, 2),
        "net_pct": round(net_pct, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "max_drawdown": round(results["max_drawdown"], 2),
        "sharpe": round(sharpe, 2),
        "final_balance": round(results["final_balance"], 2),
        "max_consec_win": max_consec_win,
        "max_consec_loss": max_consec_loss,
        "action_df": action_df,
        "reason_df": reason_df,
        "trades_df": df
    }


def print_report(stats: dict, args) -> None:
    print("\n" + "═"*60)
    print("  15-MIN LONDON OPEN BREAKOUT — PERFORMANCE REPORT")
    print("═"*60)
    print(f"  Initial Balance   : ${args.initial_balance:>12,.2f}")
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
    print("  BY DIRECTION:")
    for act, row in stats["action_df"].iterrows():
         print(f"  {act:<8} | Trades={int(row['count']):>3} | Total=${row['sum']:>9.2f} | Avg=${row['mean']:>7.2f}")
    print("─"*60)
    print("  BY EXIT REASON:")
    for res, row in stats["reason_df"].iterrows():
         print(f"  {res:<8} | Trades={int(row['count']):>3} | Total PnL=${row['sum']:>9.2f}")
    print("═"*60)


# ─────────────────────────────────────────────────────────────────────────────
# PLOT REPORT
# ─────────────────────────────────────────────────────────────────────────────

def generate_chart(stats: dict, results: dict, args) -> None:
    eq_df = results["equity_curve"].copy()
    eq_df["time"] = pd.to_datetime(eq_df["time"])
    eq_df["balance"] = eq_df["balance"].astype(float)
    eq_df["equity"] = eq_df["equity"].astype(float)
    eq_df["drawdown"] = eq_df["drawdown"].astype(float)
    
    # Resample to daily for smoother plot
    eq_daily = eq_df.set_index("time").resample("D").last().dropna()
    
    trades_df = stats["trades_df"].copy()
    trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"])
    
    fig = plt.figure(figsize=(16, 12), facecolor="#0d1117")
    fig.suptitle(
        f"15m London Open Breakout Strategy  |  {args.symbol}  |  {args.days} Days\n"
        f"Start ${args.initial_balance:,.0f} → End ${stats['final_balance']:,.0f} ({stats['net_pct']:+.1f}%)",
        fontsize=14, color="white", fontweight="bold", y=0.97
    )
    
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.3)
    
    # 1. Equity Curve
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor("#161b22")
    ax1.fill_between(eq_daily.index, eq_daily["balance"],
                     args.initial_balance, alpha=0.2,
                     color="#58a6ff" if stats["net_pnl"] >= 0 else "#f85149")
    ax1.plot(eq_daily.index, eq_daily["balance"],
             color="#58a6ff" if stats["net_pnl"] >= 0 else "#f85149",
             linewidth=2.0, label="Closed Balance")
    ax1.plot(eq_daily.index, eq_daily["equity"],
             color="#3fb950" if stats["net_pnl"] >= 0 else "#f77f00",
             linewidth=1.0, linestyle=":", alpha=0.6, label="Floating Equity")
    ax1.axhline(args.initial_balance, color="#8b949e", linewidth=0.8, linestyle="--", alpha=0.5, label="Initial")
    ax1.set_title("Equity Curve (Daily)", color="white", fontsize=11, fontweight="bold")
    ax1.tick_params(colors="#8b949e")
    ax1.spines[:].set_color("#30363d")
    ax1.grid(color="#30363d", alpha=0.2)
    ax1.set_ylabel("Balance ($)", color="#8b949e")
    ax1.legend(facecolor="#161b22", labelcolor="white", edgecolor="#30363d", fontsize=9)
    
    # 2. Drawdown
    ax2 = fig.add_subplot(gs[1, :2])
    ax2.set_facecolor("#161b22")
    ax2.fill_between(eq_daily.index, eq_daily["drawdown"], 0,
                     color="#f85149", alpha=0.4)
    ax2.plot(eq_daily.index, eq_daily["drawdown"], color="#f85149", linewidth=1.2)
    ax2.set_title("Drawdown Curve (%)", color="white", fontsize=11, fontweight="bold")
    ax2.tick_params(colors="#8b949e")
    ax2.invert_yaxis()
    ax2.grid(color="#30363d", alpha=0.2)
    ax2.spines[:].set_color("#30363d")
    ax2.set_ylabel("Drawdown %", color="#8b949e")
    
    # 3. P&L Histogram
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.set_facecolor("#161b22")
    pnls = trades_df["pnl"].values
    ax3.hist(pnls[pnls > 0], bins=15, color="#3fb950", alpha=0.8, label="Wins", edgecolor="#161b22")
    ax3.hist(pnls[pnls <= 0], bins=15, color="#f85149", alpha=0.8, label="Losses", edgecolor="#161b22")
    ax3.set_title("P&L Distribution", color="white", fontsize=11, fontweight="bold")
    ax3.tick_params(colors="#8b949e")
    ax3.legend(facecolor="#161b22", labelcolor="white", edgecolor="#30363d", fontsize=9)
    ax3.set_xlabel("Trade P&L ($)", color="#8b949e")
    ax3.spines[:].set_color("#30363d")
    ax3.grid(color="#30363d", alpha=0.2)
    
    # 4. Win / Loss Pie
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.set_facecolor("#161b22")
    pie_vals = [stats["winning_trades"], stats["losing_trades"]]
    pie_colors = ["#3fb950", "#f85149"]
    pie_labels = [f"Win ({stats['win_rate']}%)", f"Loss ({100-stats['win_rate']:.1f}%)"]
    ax4.pie(pie_vals, labels=pie_labels, colors=pie_colors,
            autopct="%1.0f%%", textprops={"color": "white", "fontsize": 9},
            wedgeprops={"edgecolor": "#0d1117", "linewidth": 1.5})
    ax4.set_title("Win / Loss Ratio", color="white", fontsize=11, fontweight="bold")
    
    # 5. Exit Reason breakdown
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.set_facecolor("#161b22")
    reason_data = stats["reason_df"]
    if not reason_data.empty:
        bars = ax5.bar(reason_data.index, reason_data["count"], color="#58a6ff", edgecolor="#0d1117")
        ax5.set_title("Trades by Exit Reason", color="white", fontsize=11, fontweight="bold")
        ax5.tick_params(colors="#8b949e")
        ax5.set_ylabel("Number of Trades", color="#8b949e")
        ax5.grid(color="#30363d", alpha=0.2, axis="y")
        for bar in bars:
            height = bar.get_height()
            ax5.annotate(f"{int(height)}",
                         xy=(bar.get_x() + bar.get_width() / 2, height),
                         xytext=(0, 3),
                         textcoords="offset points",
                         ha="center", va="bottom", color="white", fontsize=8)
    ax5.spines[:].set_color("#30363d")
    
    # 6. Metrics Summary Table
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.set_facecolor("#161b22")
    ax6.axis("off")
    stat_lines = [
        ("Net Return", f"{stats['net_pct']:+.1f}%"),
        ("Profit Factor", f"{stats['profit_factor']:.2f}"),
        ("Sharpe Ratio", f"{stats['sharpe']:.2f}"),
        ("Max Drawdown", f"{stats['max_drawdown']:.1f}%"),
        ("Total Trades", f"{stats['total_trades']}"),
        ("Avg Win", f"${stats['avg_win']:.2f}"),
        ("Avg Loss", f"${stats['avg_loss']:.2f}"),
        ("Max Consec Win", f"{stats['max_consec_win']}"),
        ("Max Consec Loss", f"{stats['max_consec_loss']}"),
    ]
    y_pos = 0.95
    ax6.text(0.5, 1.05, "Key Metrics Summary", transform=ax6.transAxes,
             ha="center", color="white", fontsize=11, fontweight="bold")
             
    for label, val in stat_lines:
        col = "#58a6ff"
        if label in ("Net Return", "Avg Win") and stats["net_pnl"] >= 0:
            col = "#3fb950"
        elif label in ("Max Drawdown", "Avg Loss", "Max Consec Loss"):
            col = "#f85149"
            
        ax6.text(0.05, y_pos, label + ":", transform=ax6.transAxes,
                 color="#8b949e", fontsize=9, va="top")
        ax6.text(0.95, y_pos, val, transform=ax6.transAxes,
                 color=col, fontsize=9, va="top", ha="right", fontweight="bold")
        y_pos -= 0.10
        
    plt.savefig(OUTPUT_CHART, dpi=150, bbox_inches="tight",
                facecolor="#0d1117", edgecolor="none")
    print(f"\n[CHART] Saved -> {OUTPUT_CHART}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="15m London Open Breakout Strategy Backtester")
    parser.add_argument("--symbol", type=str, default=DEFAULT_SYMBOL, help="Symbol to trade")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Number of historical days to test")
    parser.add_argument("--initial-balance", type=float, default=DEFAULT_INITIAL_BALANCE, help="Initial balance ($)")
    parser.add_argument("--risk", type=float, default=DEFAULT_RISK_PCT, help="Risk percentage per trade")
    parser.add_argument("--entry-style", type=str, choices=["close", "touch"], default="close",
                        help="Entry trigger (close: M15 candle close, touch: intraday touch)")
    parser.add_argument("--sl-style", type=str, choices=["opposite_range", "mid_range", "fixed", "breakout_candle"],
                        default="opposite_range", help="Stop Loss placement style")
    parser.add_argument("--sl-fixed-pips", type=float, default=20.0, help="Stop Loss distance in pips (if sl-style=fixed)")
    parser.add_argument("--tp-style", type=str, default="rr_1_5",
                        help="Take Profit target style (e.g. rr_1_5, rr_2, rr_2_5, 2.5, range_height)")
    parser.add_argument("--copy-to", type=str, default=None, help="Copy results to this directory")
    args = parser.parse_args()

    print("═"*60)
    print("  15-MIN LONDON OPEN BREAKOUT BACKTESTER")
    print("═"*60)
    print(f"  Symbol           : {args.symbol}")
    print(f"  Days             : {args.days}")
    print(f"  Initial Balance  : ${args.initial_balance:,.2f}")
    print(f"  Risk per Trade   : {args.risk}%")
    print(f"  Entry Style      : {args.entry_style.upper()}")
    print(f"  SL Style         : {args.sl_style.upper()} {f'({args.sl_fixed_pips} pips)' if args.sl_style == 'fixed' else ''}")
    print(f"  TP Style         : {args.tp_style.upper()}")
    print("═"*60)

    # 1. Connect to MT5
    if not mt5.initialize():
        print(f"[ERROR] MT5 initialization failed: {mt5.last_error()}")
        sys.exit(1)
        
    print("[OK] Connected to MT5 terminal.")
    
    # 2. Sync symbol in Market Watch
    if not mt5.symbol_select(args.symbol, True):
        print(f"[ERROR] Symbol {args.symbol} could not be selected in Market Watch.")
        mt5.shutdown()
        sys.exit(1)
        
    # 3. Fetch data
    n_bars = int(args.days * 96 * 1.5)
    print(f"[DOWNLOAD] Fetching {n_bars:,} bars on TIMEFRAME_M15...")
    
    rates = mt5.copy_rates_from_pos(args.symbol, mt5.TIMEFRAME_M15, 0, n_bars)
    if rates is None or len(rates) == 0:
        print(f"[ERROR] Failed to fetch rates from MT5: {mt5.last_error()}")
        mt5.shutdown()
        sys.exit(1)
        
    # 4. Construct DataFrame & convert timezones
    df = pd.DataFrame(rates)
    df["time_utc"] = get_server_to_utc_offset(df)
    df = df.set_index(pd.DatetimeIndex(df["time_utc"])).sort_index()
    
    print(f"  Data Span: {df.index[0].strftime('%Y-%m-%d %H:%M:%S UTC')} -> {df.index[-1].strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"  First bar server time: {datetime.datetime.fromtimestamp(rates[0]['time'])}")
    print(f"  First bar UTC time   : {df.iloc[0]['time_utc']}")

    # 5. Run backtest simulation
    try:
        results = run_backtest(df, args.symbol, args)
        stats = compute_stats(results, args)
        
        if not stats or stats["total_trades"] == 0:
            print("[WARNING] No trades were executed during this period. Please verify strategy settings.")
        else:
            print_report(stats, args)
            generate_chart(stats, results, args)
            
            print(f"\n[OK] Trades log saved to: {OUTPUT_TRADES}")
            print(f"[OK] Equity curve saved to: {OUTPUT_EQUITY}")
            print(f"[OK] Report chart saved to: {OUTPUT_CHART}")
            
            if args.copy_to:
                try:
                    os.makedirs(args.copy_to, exist_ok=True)
                    shutil.copy(OUTPUT_TRADES, os.path.join(args.copy_to, "london_open_trades.csv"))
                    shutil.copy(OUTPUT_EQUITY, os.path.join(args.copy_to, "london_open_equity.csv"))
                    shutil.copy(OUTPUT_CHART, os.path.join(args.copy_to, "london_open_report.png"))
                    print(f"[OK] Copied results to: {args.copy_to}")
                except Exception as ex:
                    print(f"[WARNING] Failed to copy results to {args.copy_to}: {ex}")
            
    except Exception as e:
        import traceback
        print(f"[ERROR] Exception occurred in backtest: {e}")
        traceback.print_exc()
    finally:
        mt5.shutdown()
        print("\nDisconnected from MT5.")


if __name__ == "__main__":
    main()
