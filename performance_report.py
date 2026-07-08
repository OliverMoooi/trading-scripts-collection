"""
performance_report.py -- Gold Bot Weekly Performance Analyzer
Run this anytime to get a full report of the bot's trading performance.
Usage: python performance_report.py
"""

import csv
import os
import sys
from datetime import datetime, timedelta
from collections import defaultdict

# Fix encoding for Windows terminal
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

TRADES_FILE   = r"c:\Temp\gold_trades.csv"
ANALYSIS_FILE = r"c:\Temp\gold_analysis.csv"

LINE  = "=" * 60
DLINE = "-" * 40

def load_trades():
    if not os.path.exists(TRADES_FILE):
        print(f"ERROR: {TRADES_FILE} not found. Has the bot run yet?")
        return []
    with open(TRADES_FILE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def load_analysis():
    if not os.path.exists(ANALYSIS_FILE):
        return []
    with open(ANALYSIS_FILE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def parse_dt(s):
    try:
        return datetime.strptime(s.strip(), "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None

def this_week_trades(trades):
    """Filter trades from Monday of current week to now."""
    now    = datetime.now()
    monday = now - timedelta(days=now.weekday())
    monday = monday.replace(hour=0, minute=0, second=0, microsecond=0)
    return [t for t in trades if parse_dt(t["timestamp"]) and parse_dt(t["timestamp"]) >= monday]

def print_report():
    all_trades   = load_trades()
    all_analysis = load_analysis()

    if not all_trades:
        print("No trade data found.")
        return

    week_trades = this_week_trades(all_trades)

    print(LINE)
    print("   GOLD BOT -- PERFORMANCE REPORT")
    print(f"   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(LINE)

    # ── ALL-TIME SUMMARY ──────────────────────────────────────────
    print("\n[TRADE SUMMARY - ALL TIME]")
    print(DLINE)
    successful = [t for t in all_trades if t["result"].startswith("SUCCESS")]
    rejected   = [t for t in all_trades if t["result"] == "REJECTED_RR_RATIO"]
    failed     = [t for t in all_trades if t["result"].startswith("FAILED")]
    skipped    = [t for t in all_trades if t["result"] == "SKIPPED_DUPLICATE"]

    buys  = [t for t in successful if t["action"] == "BUY"]
    sells = [t for t in successful if t["action"] == "SELL"]

    print(f"  Total attempts    : {len(all_trades)}")
    print(f"  [OK] Executed     : {len(successful)}  (BUY: {len(buys)} | SELL: {len(sells)})")
    print(f"  [--] Rejected(RR) : {len(rejected)}")
    print(f"  [!!] Failed       : {len(failed)}")
    print(f"  [>>] Skipped(dup) : {len(skipped)}")

    # Balance tracking
    balances = []
    for t in all_trades:
        try:
            b  = float(t["balance_before"])
            dt = parse_dt(t["timestamp"])
            if dt:
                balances.append((dt, b))
        except Exception:
            pass

    if balances:
        balances.sort()
        start_bal = balances[0][1]
        last_bal  = balances[-1][1]
        pnl       = last_bal - start_bal
        pnl_pct   = (pnl / start_bal) * 100 if start_bal else 0
        direction = "UP" if pnl >= 0 else "DOWN"
        print(f"\n  Starting Balance  : ${start_bal:.2f}")
        print(f"  Last Known Bal    : ${last_bal:.2f}")
        print(f"  Net P&L           : [{direction}] ${pnl:+.2f} ({pnl_pct:+.1f}%)")

    # ── THIS WEEK ─────────────────────────────────────────────────
    print(f"\n[THIS WEEK'S TRADES]")
    print(DLINE)
    if not week_trades:
        print("  No trades placed yet this week.")
    else:
        w_success  = [t for t in week_trades if t["result"].startswith("SUCCESS")]
        w_rejected = [t for t in week_trades if t["result"] == "REJECTED_RR_RATIO"]
        w_buys     = [t for t in w_success if t["action"] == "BUY"]
        w_sells    = [t for t in w_success if t["action"] == "SELL"]

        print(f"  Total attempts    : {len(week_trades)}")
        print(f"  [OK] Executed     : {len(w_success)}  (BUY: {len(w_buys)} | SELL: {len(w_sells)})")
        print(f"  [--] Rejected(RR) : {len(w_rejected)}")

        w_balances = []
        for t in week_trades:
            try:
                b  = float(t["balance_before"])
                dt = parse_dt(t["timestamp"])
                if dt:
                    w_balances.append((dt, b))
            except Exception:
                pass

        if w_balances:
            w_balances.sort()
            w_start = w_balances[0][1]
            w_last  = w_balances[-1][1]
            w_pnl   = w_last - w_start
            w_pct   = (w_pnl / w_start) * 100 if w_start else 0
            direction = "UP" if w_pnl >= 0 else "DOWN"
            print(f"\n  Week Start Bal    : ${w_start:.2f}")
            print(f"  Last Known Bal    : ${w_last:.2f}")
            print(f"  Week P&L          : [{direction}] ${w_pnl:+.2f} ({w_pct:+.1f}%)")

    # ── DAILY BREAKDOWN ───────────────────────────────────────────
    print(f"\n[DAILY BREAKDOWN - ALL TIME]")
    print(DLINE)
    daily = defaultdict(list)
    for t in all_trades:
        dt = parse_dt(t["timestamp"])
        if dt:
            daily[dt.strftime("%Y-%m-%d")].append(t)

    for day in sorted(daily.keys()):
        day_trades = daily[day]
        day_ok     = sum(1 for t in day_trades if t["result"].startswith("SUCCESS"))
        day_rej    = sum(1 for t in day_trades if t["result"] == "REJECTED_RR_RATIO")
        day_buys   = sum(1 for t in day_trades if t["result"].startswith("SUCCESS") and t["action"] == "BUY")
        day_sells  = sum(1 for t in day_trades if t["result"].startswith("SUCCESS") and t["action"] == "SELL")
        # Grab start balance for the day
        day_bals = []
        for t in day_trades:
            try:
                day_bals.append(float(t["balance_before"]))
            except Exception:
                pass
        bal_str = f"  Bal: ${day_bals[0]:.2f}" if day_bals else ""
        print(f"  {day}  | Executed: {day_ok:2d} (B:{day_buys} S:{day_sells})  | Rejected: {day_rej:2d} | Total: {len(day_trades):2d}{bal_str}")

    # ── AI vs RULE-BASED ──────────────────────────────────────────
    print(f"\n[AI vs RULE-BASED SIGNALS]")
    print(DLINE)
    if all_analysis:
        rule_based = [a for a in all_analysis if "Rule-based fallback" in a.get("ai_reason", "")]
        ai_based   = [a for a in all_analysis if "Rule-based fallback" not in a.get("ai_reason", "")]
        print(f"  AI signals        : {len(ai_based)}")
        print(f"  Rule-based signals: {len(rule_based)}")

        actions = defaultdict(int)
        for a in all_analysis:
            actions[a.get("ai_action", "UNKNOWN")] += 1
        print(f"  Signal breakdown:")
        for act, cnt in sorted(actions.items()):
            print(f"    {act:<8}: {cnt}")
    else:
        print("  No analysis data found.")

    # ── RISK MANAGEMENT ───────────────────────────────────────────
    print(f"\n[RISK MANAGEMENT]")
    print(DLINE)
    lots_list = []
    for t in successful:
        try:
            lots_list.append(float(t["lots"]))
        except Exception:
            pass
    if lots_list:
        print(f"  Avg lot size      : {sum(lots_list)/len(lots_list):.3f}")
        print(f"  Min lot size      : {min(lots_list):.3f}")
        print(f"  Max lot size      : {max(lots_list):.3f}")
    else:
        print("  No lot size data available.")

    print(f"\n{LINE}")
    print("  Run this script anytime for an updated snapshot.")
    print(LINE)

if __name__ == "__main__":
    print_report()
