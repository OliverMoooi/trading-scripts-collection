"""
news_straddle_bot.py — MT5 News Straddling & Momentum Spike Trading Bot
Optimized for scaling small accounts ($20 to $500) using 1:500 leverage.
"""

import os
import sys
import json
import time
import logging
import datetime
from datetime import timezone, timedelta
import urllib.request
import xml.etree.ElementTree as ET
import threading

import MetaTrader5 as mt5
import pandas as pd
from dotenv import load_dotenv

# ── Terminal Encoding Fix ────────────────────────────────────────────────────
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# ── Load Environment Variables ───────────────────────────────────────────────
load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────
MAGIC           = 202609            # Unique magic number for bot trades
CALENDAR_CACHE  = "news_calendar.json"
DEFAULT_SYMBOL  = "XAUUSD"          # Fallback if scanner fails
CANDIDATE_SYMBOLS = ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "BTCUSD"]

# ── Strategy Parameters (Optimized for Gold) ──────────────────────────────────
OFFSET_PIPS     = 15.0              # Offset distance from current price to place pending orders
SL_PIPS         = 15.0              # Stop loss distance (15 pips = $1.50 on Gold at 0.01L)
TP_PIPS         = 30.0              # Take profit distance (30 pips = $3.00 on Gold, 2:1 RR)
TRAILING_TRIGGER= 10.0              # Move SL to break-even when price moves this many pips in profit ← from 15
TRAILING_STEP   = 8.0               # Trail SL by this many pips behind the price ← from 10

# ── Sizing settings for $20 Account ──────────────────────────────────────────
# At 1:500 leverage, 0.01 lot of Gold (XAUUSD) requires ~$4 margin.
# We risk a fixed 0.01 lot for accounts under $50, and scale linearly to compound.
RISK_FACTOR     = 0.0005            # Lots per dollar of account balance (e.g. $100 -> 0.05 lot)
MIN_LOTS        = 0.01
MAX_LOTS        = 1.0

# ── Logging Setup ────────────────────────────────────────────────────────────
log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
file_handler  = logging.FileHandler("news_bot.log", encoding="utf-8")
console_handler = logging.StreamHandler(sys.stdout)
for h in (file_handler, console_handler):
    h.setFormatter(log_formatter)

log = logging.getLogger("news_bot")
log.setLevel(logging.INFO)
log.addHandler(file_handler)
log.addHandler(console_handler)

# Global manual event schedule for user testing
manual_events = []

# ════════════════════════════════════════════════════════════════════════════
# ECONOMIC CALENDAR PARSER
# ════════════════════════════════════════════════════════════════════════════

def fetch_economic_calendar() -> list:
    """
    Fetch high impact USD economic events for the week from Forex Factory XML feed.
    Caches results locally to avoid redundant network requests.
    """
    now_utc = datetime.datetime.now(timezone.utc)
    
    # Check cache first
    if os.path.exists(CALENDAR_CACHE):
        try:
            mtime = os.path.getmtime(CALENDAR_CACHE)
            # Cache is valid for 4 hours
            if (time.time() - mtime) / 3600.0 < 4.0:
                with open(CALENDAR_CACHE, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                
                events = []
                for ev in cached_data:
                    ev_time = datetime.datetime.fromisoformat(ev["time_utc"])
                    if ev_time >= now_utc - timedelta(hours=2):
                        events.append({
                            "title": ev["title"],
                            "impact": ev["impact"],
                            "time_utc": ev_time
                        })
                return sorted(events, key=lambda x: x["time_utc"])
        except Exception as e:
            log.warning(f"Error reading calendar cache: {e}")

    # Fetch from XML feed
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"
    headers = {'User-Agent': 'Mozilla/5.0'}
    events = []
    try:
        log.info("Fetching fresh economic calendar data...")
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            xml_data = response.read()
        
        root = ET.fromstring(xml_data)
        cache_list = []
        
        for event in root.findall('event'):
            title = event.find('title').text or "Unknown"
            country = event.find('country').text or "Unknown"
            date_str = event.find('date').text or ""
            time_str = event.find('time').text or ""
            impact = event.find('impact').text or "Low"
            
            # We strictly focus on USD High Impact events (e.g. CPI, NFP, FOMC)
            if country in ('USD', 'ALL') and impact == 'High':
                if not time_str or time_str.lower() in ('all day', 'tentative'):
                    continue
                try:
                    dt_str = f"{date_str} {time_str}"
                    event_dt = datetime.datetime.strptime(dt_str, "%m-%d-%Y %I:%M%p")
                    event_dt = event_dt.replace(tzinfo=timezone.utc)
                    
                    cache_list.append({
                        "title": title,
                        "impact": impact,
                        "time_utc": event_dt.isoformat()
                    })
                    
                    if event_dt >= now_utc - timedelta(hours=2):
                        events.append({
                            "title": title,
                            "impact": impact,
                            "time_utc": event_dt
                        })
                except Exception:
                    continue
                    
        # Save cache
        with open(CALENDAR_CACHE, "w", encoding="utf-8") as f:
            json.dump(cache_list, f, indent=2)
            
    except Exception as e:
        log.warning(f"Could not fetch online economic calendar: {e}")
        # Fallback to expired cache if available
        if os.path.exists(CALENDAR_CACHE):
            try:
                with open(CALENDAR_CACHE, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                events = []
                for ev in cached_data:
                    ev_time = datetime.datetime.fromisoformat(ev["time_utc"])
                    if ev_time >= now_utc - timedelta(hours=2):
                        events.append({
                            "title": ev["title"],
                            "impact": ev["impact"],
                            "time_utc": ev_time
                        })
            except Exception:
                pass
                
    return sorted(events, key=lambda x: x["time_utc"])

# ════════════════════════════════════════════════════════════════════════════
# TRADING & ORDER EXECUTION
# ════════════════════════════════════════════════════════════════════════════

def get_symbol_digits(symbol: str) -> int:
    """Get the price digit precision of a symbol (e.g. XAUUSD is usually 2)."""
    info = mt5.symbol_info(symbol)
    return info.digits if info else 2

def get_point_value(symbol: str) -> float:
    """Get the point value (tick size) of a symbol."""
    info = mt5.symbol_info(symbol)
    return info.point if info else 0.01

def calculate_pip_value(symbol: str) -> float:
    """
    Calculate pip size.
    For Gold (XAUUSD), 1 pip = 0.10 USD (which is 10 points/digits).
    For Forex, 1 pip = 0.0001 (10 points).
    For Bitcoin, 1 pip = 10.0 USD.
    For Ethereum, 1 pip = 1.0 USD.
    """
    if "BTC" in symbol:
        return 10.0
    elif "ETH" in symbol:
        return 1.0
    digits = get_symbol_digits(symbol)
    if digits == 2 or digits == 3:  # Gold or JPY pairs
        return 0.1
    else:  # Standard Forex
        return 0.0001

def get_filling_type(symbol: str) -> int:
    """Detect the supported order filling type for the broker/symbol."""
    info = mt5.symbol_info(symbol)
    if info is None:
        return mt5.ORDER_FILLING_FOK
    
    filling = info.filling_mode
    # In MT5 Python API:
    # SYMBOL_FILLING_FOK = 1
    # SYMBOL_FILLING_IOC = 2
    if filling & 1:
        return mt5.ORDER_FILLING_FOK
    elif filling & 2:
        return mt5.ORDER_FILLING_IOC
    else:
        return mt5.ORDER_FILLING_RETURN

def get_dynamic_lot_size(symbol: str) -> float:
    """
    Calculate the appropriate lot size.
    For a small $20 account, we default to 0.01.
    If the account grows, we scale up to compound our gains.
    """
    account = mt5.account_info()
    if account is None:
        return MIN_LOTS
    
    balance = account.balance
    lot_size = balance * RISK_FACTOR
    lot_size = max(MIN_LOTS, min(lot_size, MAX_LOTS))
    
    # Snap to volume steps
    info = mt5.symbol_info(symbol)
    if info:
        step = info.volume_step
        lot_size = round(lot_size / step) * step
        lot_size = max(info.volume_min, min(lot_size, info.volume_max))
        
    return round(lot_size, 2)


def scan_and_select_best_symbol() -> tuple[str, float] | tuple[None, None]:
    """
    Scans CANDIDATE_SYMBOLS list, calculates liquidity & volatility scores,
    and returns the best symbol and its ATR value.
    Score = ATR_14 (in pips) / Current Spread (in pips).
    """
    best_symbol = None
    best_score = -1.0
    best_atr = None
    
    account = mt5.account_info()
    free_margin = account.margin_free if account else 20.0
    
    log.info("--- Starting Symbol Scan ---")
    for sym in CANDIDATE_SYMBOLS:
        # Select symbol in MarketWatch
        if not mt5.symbol_select(sym, True):
            log.warning(f"Symbol {sym} not available/selectable.")
            continue
            
        tick = mt5.symbol_info_tick(sym)
        info = mt5.symbol_info(sym)
        if tick is None or info is None:
            continue
            
        # Check if trade mode is disabled
        if info.trade_mode == mt5.SYMBOL_TRADE_MODE_DISABLED:
            log.warning(f"Symbol {sym} trading is disabled.")
            continue
            
        pip_size = calculate_pip_value(sym)
        spread_pips = (tick.ask - tick.bid) / pip_size
        
        if spread_pips <= 0:
            log.warning(f"Symbol {sym} has invalid spread: {spread_pips}")
            continue
            
        # Calculate Margin for minimum lot (0.01)
        margin = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, MIN_LOTS, tick.ask)
        if margin is None:
            # Fallback estimation
            margin = (tick.ask * info.trade_contract_size * MIN_LOTS) / 500.0
            
        if margin > free_margin * 0.8: # Must not use more than 80% of free margin
            log.info(f"Symbol {sym} skipped: required margin ${margin:.2f} > 80% of free margin ${free_margin:.2f}")
            continue
            
        # Fetch 15 M15 candles to calculate ATR(14)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 15)
        if rates is None or len(rates) < 15:
            log.warning(f"Symbol {sym} has insufficient historical data to compute ATR.")
            continue
            
        df = pd.DataFrame(rates)
        df['prev_close'] = df['close'].shift(1)
        df['tr'] = df.apply(
            lambda r: max(
                r['high'] - r['low'],
                abs(r['high'] - r['prev_close']) if not pd.isna(r['prev_close']) else 0,
                abs(r['low'] - r['prev_close']) if not pd.isna(r['prev_close']) else 0
            ), axis=1
        )
        atr = df['tr'].tail(14).mean()
        atr_pips = atr / pip_size
        
        score = atr_pips / spread_pips
        
        log.info(
            f"Symbol: {sym:8} | Spread: {spread_pips:5.2f} pips | "
            f"ATR(14): {atr_pips:5.2f} pips | Margin: ${margin:5.2f} | Score: {score:5.2f}"
        )
        
        if score > best_score:
            best_score = score
            best_symbol = sym
            best_atr = atr
            
    log.info(f"Scan complete. Best symbol: {best_symbol} (Score: {best_score:.2f})")
    log.info("----------------------------")
    return best_symbol, best_atr

def place_straddle_bracket(symbol: str, lot_size: float) -> dict | None:
    """
    Place Buy Stop and Sell Stop pending orders just outside the current market spread.
    """
    # Force symbol select
    mt5.symbol_select(symbol, True)
    
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        log.error(f"Cannot retrieve current tick for {symbol}. Bracket placement failed.")
        return None
        
    pip_size = calculate_pip_value(symbol)
    digits = get_symbol_digits(symbol)
    filling = get_filling_type(symbol)
    
    offset = OFFSET_PIPS * pip_size
    sl_dist = SL_PIPS * pip_size
    tp_dist = TP_PIPS * pip_size
    
    buy_stop_price = round(tick.ask + offset, digits)
    buy_sl         = round(buy_stop_price - sl_dist, digits)
    buy_tp         = round(buy_stop_price + tp_dist, digits)
    
    sell_stop_price = round(tick.bid - offset, digits)
    sell_sl          = round(sell_stop_price + sl_dist, digits)
    sell_tp          = round(sell_stop_price - tp_dist, digits)
    
    log.info(f"Placing Straddle Bracket for {symbol} | Lot Size: {lot_size}")
    log.info(f"Current Bid: {tick.bid} | Ask: {tick.ask}")
    log.info(f"BUY STOP:  Price={buy_stop_price} | SL={buy_sl} | TP={buy_tp}")
    log.info(f"SELL STOP: Price={sell_stop_price} | SL={sell_sl} | TP={sell_tp}")
    
    # 1. Buy Stop Order Request
    buy_request = {
        "action": mt5.TRADE_ACTION_PENDING,
        "symbol": symbol,
        "volume": lot_size,
        "type": mt5.ORDER_TYPE_BUY_STOP,
        "price": buy_stop_price,
        "sl": buy_sl,
        "tp": buy_tp,
        "magic": MAGIC,
        "comment": "News Straddle BUY",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling
    }
    
    # 2. Sell Stop Order Request
    sell_request = {
        "action": mt5.TRADE_ACTION_PENDING,
        "symbol": symbol,
        "volume": lot_size,
        "type": mt5.ORDER_TYPE_SELL_STOP,
        "price": sell_stop_price,
        "sl": sell_sl,
        "tp": sell_tp,
        "magic": MAGIC,
        "comment": "News Straddle SELL",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling
    }
    
    buy_res = mt5.order_send(buy_request)
    sell_res = mt5.order_send(sell_request)
    
    orders = {}
    
    if buy_res.retcode == mt5.TRADE_RETCODE_DONE:
        orders["buy_ticket"] = buy_res.order
        log.info(f"BUY STOP order successfully placed! Ticket: {buy_res.order}")
    else:
        log.error(f"BUY STOP failed: {buy_res.comment} (Code: {buy_res.retcode})")
        
    if sell_res.retcode == mt5.TRADE_RETCODE_DONE:
        orders["sell_ticket"] = sell_res.order
        log.info(f"SELL STOP order successfully placed! Ticket: {sell_res.order}")
    else:
        log.error(f"SELL STOP failed: {sell_res.comment} (Code: {sell_res.retcode})")
        
    return orders

def cancel_pending_order(ticket: int) -> bool:
    """Cancel a pending order by ticket number."""
    request = {
        "action": mt5.TRADE_ACTION_REMOVE,
        "order": ticket,
    }
    res = mt5.order_send(request)
    if res.retcode == mt5.TRADE_RETCODE_DONE:
        log.info(f"Successfully cancelled pending order: {ticket}")
        return True
    else:
        log.error(f"Failed to cancel pending order {ticket}: {res.comment}")
        return False

# ════════════════════════════════════════════════════════════════════════════
# ACTIVE TRADE MONITORING & MANAGEMENT
# ════════════════════════════════════════════════════════════════════════════

def find_position_for_order(order_ticket: int, symbol: str, retries: int = 20) -> int | None:
    """
    After a pending order fills, find the resulting open position ticket.
    MT5 can take a few milliseconds to register the position, so we retry.
    """
    for _ in range(retries):
        positions = mt5.positions_get(symbol=symbol)
        if positions:
            for p in positions:
                # The position ticket matches the order ticket that opened it
                if p.ticket == order_ticket and p.magic == MAGIC:
                    return p.ticket
                # Also search by comment as a fallback
                if p.magic == MAGIC and p.comment in ("News Straddle BUY", "News Straddle SELL"):
                    return p.ticket
        time.sleep(0.05)
    return None


def monitor_bracket_execution(tickets: dict, news_time: datetime.datetime, symbol: str):
    """
    Monitor bracket pending orders right after news release using HIGH-SPEED
    orders_get disappearance detection.

    Logic:
      - We know both pending order tickets upfront.
      - We poll mt5.orders_get() every 10ms (instead of waiting for a position to appear).
      - The INSTANT one of our tickets disappears from the pending list, it has filled.
      - We immediately cancel the OTHER pending order — before it can also fill.
      - Then we resolve the resulting position ticket for trade management.
      - If neither triggers within 30 seconds, both brackets are cancelled.
    """
    buy_ticket  = tickets.get("buy_ticket")
    sell_ticket = tickets.get("sell_ticket")

    log.info(f"News event triggered on {symbol}! HIGH-SPEED bracket monitoring active...")
    log.info(f"  Watching pending tickets → BUY: {buy_ticket} | SELL: {sell_ticket}")

    timeout_time = news_time + datetime.timedelta(seconds=30)
    filled_ticket   = None   # The order ticket that got filled
    cancelled_ticket = None  # The order ticket we need to cancel

    while datetime.datetime.now(timezone.utc) < timeout_time:
        # Fetch current pending orders for this symbol from our bot (by magic number)
        pending = mt5.orders_get(symbol=symbol)
        current_tickets = set()
        if pending:
            for o in pending:
                if o.magic == MAGIC:
                    current_tickets.add(o.ticket)

        # Check if BUY STOP has disappeared (= filled or cancelled externally)
        if buy_ticket and buy_ticket not in current_tickets:
            log.info(f"⚡ BUY STOP (Ticket: {buy_ticket}) has FILLED! Cancelling SELL STOP immediately...")
            filled_ticket    = buy_ticket
            cancelled_ticket = sell_ticket
            break

        # Check if SELL STOP has disappeared (= filled or cancelled externally)
        if sell_ticket and sell_ticket not in current_tickets:
            log.info(f"⚡ SELL STOP (Ticket: {sell_ticket}) has FILLED! Cancelling BUY STOP immediately...")
            filled_ticket    = sell_ticket
            cancelled_ticket = buy_ticket
            break

        time.sleep(0.01)  # 10ms — 5x faster than before

    # ── Cancel the opposite bracket immediately ──────────────────────────────
    if cancelled_ticket:
        cancel_pending_order(cancelled_ticket)

    # ── Handle timeout: no fill occurred ────────────────────────────────────
    if not filled_ticket:
        log.info("News event passed with no bracket execution. Cancelling remaining brackets...")
        if buy_ticket:
            cancel_pending_order(buy_ticket)
        if sell_ticket:
            cancel_pending_order(sell_ticket)
        return

    # ── Resolve the position that was opened by the filled order ────────────
    log.info(f"Resolving open position for filled order {filled_ticket}...")
    position_ticket = find_position_for_order(filled_ticket, symbol)

    if position_ticket:
        log.info(f"Position confirmed: Ticket {position_ticket}. Entering trade management...")
        manage_active_trade(position_ticket, symbol)
    else:
        log.warning(
            f"Could not resolve position for filled order {filled_ticket}. "
            f"Trade may have closed instantly (slippage/TP hit). Check MT5 history."
        )

def manage_active_trade(position_ticket: int, symbol: str):
    """
    Manage the active position:
    - Implement trailing stop loss.
    - Implement moving SL to break-even once a target is hit.
    """
    log.info(f"Monitoring active trade position {position_ticket} on {symbol}...")
    pip_size = calculate_pip_value(symbol)
    digits = get_symbol_digits(symbol)
    
    be_active = False
    
    while True:
        positions = mt5.positions_get(ticket=position_ticket)
        if not positions or len(positions) == 0:
            log.info(f"Position {position_ticket} has been closed (hit TP or SL).")
            break
            
        pos = positions[0]
        entry_price = pos.price_open
        current_sl = pos.sl
        pos_type = pos.type  # 0 = BUY, 1 = SELL
        
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            time.sleep(0.5)
            continue
            
        current_price = tick.bid if pos_type == 0 else tick.ask
        
        # Calculate profit in pips
        if pos_type == 0:  # BUY
            profit_pips = (current_price - entry_price) / pip_size
        else:  # SELL
            profit_pips = (entry_price - current_price) / pip_size
            
        # 1. Break-even logic (move SL to entry price once trailing trigger is hit)
        if profit_pips >= TRAILING_TRIGGER and not be_active:
            # Determine if current SL is already at or better than entry
            needs_update = False
            if pos_type == 0 and current_sl < entry_price:
                needs_update = True
            elif pos_type == 1 and (current_sl > entry_price or current_sl == 0):
                needs_update = True
                
            if needs_update:
                request = {
                    "action": mt5.TRADE_ACTION_SLTP,
                    "position": position_ticket,
                    "symbol": symbol,
                    "sl": round(entry_price, digits),
                    "tp": pos.tp
                }
                res = mt5.order_send(request)
                if res.retcode == mt5.TRADE_RETCODE_DONE:
                    log.info(f"SL moved to BREAK-EVEN ({entry_price}) for ticket {position_ticket}")
                    be_active = True
                else:
                    log.error(f"Failed to move SL to BE: {res.comment}")
                    
        # 2. Trailing Stop logic
        if profit_pips >= TRAILING_TRIGGER + TRAILING_STEP:
            target_sl = 0.0
            if pos_type == 0:  # BUY
                # Trail SL behind current bid price
                calculated_sl = current_price - (TRAILING_STEP * pip_size)
                if calculated_sl > current_sl:
                    target_sl = round(calculated_sl, digits)
            else:  # SELL
                # Trail SL behind current ask price
                calculated_sl = current_price + (TRAILING_STEP * pip_size)
                if current_sl == 0 or calculated_sl < current_sl:
                    target_sl = round(calculated_sl, digits)
                    
            if target_sl > 0:
                request = {
                    "action": mt5.TRADE_ACTION_SLTP,
                    "position": position_ticket,
                    "symbol": symbol,
                    "sl": target_sl,
                    "tp": pos.tp
                }
                res = mt5.order_send(request)
                if res.retcode == mt5.TRADE_RETCODE_DONE:
                    log.info(f"Trailed SL to {target_sl} for ticket {position_ticket}")
                else:
                    # Don't flood log for minor errors during quick movements
                    pass
                    
        time.sleep(0.2)  # Check every 200ms

# ════════════════════════════════════════════════════════════════════════════
# CORE ENGINE SCHEDULER
# ════════════════════════════════════════════════════════════════════════════

def check_upcoming_news(events: list) -> dict | None:
    """Find the next high-impact USD economic event in the calendar."""
    now_utc = datetime.datetime.now(timezone.utc)
    
    # Combined list of parsed web events and manually entered test events
    all_events = sorted(events + manual_events, key=lambda x: x["time_utc"])
    
    for ev in all_events:
        ev_time = ev["time_utc"]
        if ev_time > now_utc:
            return ev
    return None

def manual_input_listener():
    """Background thread allowing user to schedule manual test events."""
    global manual_events
    while True:
        try:
            line = sys.stdin.readline().strip()
            if not line:
                continue
            
            # Formats:
            # "test 60" -> Schedules a high impact dummy event in 60 seconds
            # "test 120" -> Schedules a high impact dummy event in 120 seconds
            if line.startswith("test"):
                parts = line.split()
                seconds = 60
                if len(parts) > 1:
                    try:
                        seconds = int(parts[1])
                    except ValueError:
                        pass
                
                dummy_time = datetime.datetime.now(timezone.utc) + datetime.timedelta(seconds=seconds)
                dummy_event = {
                    "title": f"MANUAL TEST EVENT ({seconds}s countdown)",
                    "impact": "High",
                    "time_utc": dummy_time
                }
                manual_events.append(dummy_event)
                print(f"\n[SYSTEM] Successfully scheduled manual test event in {seconds} seconds!")
                print(f"Test Event Time: {dummy_time.strftime('%H:%M:%S UTC')}\n")
            elif line.lower() == "help":
                print("\n=== Console Commands ===")
                print("test <seconds> : Schedule a test news event in X seconds (e.g., 'test 45')")
                print("help           : Show this help message")
                print("========================\n")
        except Exception as e:
            time.sleep(1)

def run_main_loop():
    """Main execution loop for scheduling and execution."""
    if not mt5.initialize():
        log.error(f"MT5 initialization failed: {mt5.last_error()}")
        sys.exit(1)
        
    acc = mt5.account_info()
    login = acc.login if acc else "Unknown"
    log.info("=" * 60)
    log.info("  News Straddle Bot Active — Option A (Momentum Spike)")
    log.info(f"  Account: {login} | Leverage: 1:500")
    log.info(f"  Dynamic lot size for small accounts loaded.")
    log.info(f"  Monitoring symbols: {CANDIDATE_SYMBOLS}")
    log.info("  Type 'test 45' to schedule a test bracket in 45 seconds.")
    log.info("=" * 60)
    
    # Start manual input listener thread
    t = threading.Thread(target=manual_input_listener, daemon=True)
    t.start()
    
    calendar_events = fetch_economic_calendar()
    last_calendar_fetch = time.time()
    
    selected_symbol = DEFAULT_SYMBOL
    scanned_for_current_event = False
    consecutive_failures = 0
    
    while True:
        # Re-fetch calendar every 4 hours
        if time.time() - last_calendar_fetch > 14400:
            calendar_events = fetch_economic_calendar()
            last_calendar_fetch = time.time()
            
        next_event = check_upcoming_news(calendar_events)
        now_utc = datetime.datetime.now(timezone.utc)
        
        # Safe balance retrieval and auto-reconnect
        acc_info = mt5.account_info()
        if acc_info is None:
            consecutive_failures += 1
            if consecutive_failures >= 3:
                log.warning("MT5 connection lost in News Straddle Bot. Attempting to reconnect...")
                mt5.shutdown()
                time.sleep(2)
                if mt5.initialize():
                    log.info("Successfully reconnected to MT5.")
                    consecutive_failures = 0
                else:
                    log.error("Re-initialization failed.")
            balance = 0.0
        else:
            consecutive_failures = 0
            balance = acc_info.balance
        
        if next_event:
            ev_time = next_event["time_utc"]
            time_diff = (ev_time - now_utc).total_seconds()
            
            # Reset scan flag if it's a new event countdown
            if time_diff > 35.0:
                scanned_for_current_event = False
                
            # Dynamic Scan Phase: 25-30 seconds before the event
            if 10.0 < time_diff <= 30.0 and not scanned_for_current_event:
                log.info(f"Scanning symbols for upcoming event '{next_event['title']}'...")
                scanned, _ = scan_and_select_best_symbol()
                if scanned:
                    selected_symbol = scanned
                else:
                    selected_symbol = DEFAULT_SYMBOL
                log.info(f"Selected symbol for news straddle: {selected_symbol}")
                scanned_for_current_event = True
                
            # Status line
            sys.stdout.write(
                f"\r[STATUS] Next Event: '{next_event['title']}' in {time_diff:.1f}s | "
                f"Selected: {selected_symbol} | Balance: ${balance:.2f} "
            )
            sys.stdout.flush()
            
            # Bracket order trigger phase: 10 seconds before the event
            if time_diff <= 10.0 and time_diff > 0.0:
                print(f"\n[TRIGGER] Event '{next_event['title']}' is 10 seconds away. Placing brackets on {selected_symbol}...")
                
                lot_size = get_dynamic_lot_size(selected_symbol)
                brackets = place_straddle_bracket(selected_symbol, lot_size)
                
                if brackets and ("buy_ticket" in brackets or "sell_ticket" in brackets):
                    # Enter high-frequency monitor state for execution
                    # Sleep slightly to align with the event trigger
                    time.sleep(max(0.0, time_diff))
                    monitor_bracket_execution(brackets, ev_time, selected_symbol)
                else:
                    log.error("Failed to place bracket orders. Aborting news cycle.")
                
                # Sleep a few seconds to let event settle before scheduling check resumes
                time.sleep(10)
                scanned_for_current_event = False  # Reset for next event
                
            elif time_diff <= 0.0:
                # Event is in the past, clean it from list if it was a manual test
                if next_event in manual_events:
                    manual_events.remove(next_event)
                time.sleep(1)
            else:
                # Sleep dynamic duration based on countdown:
                # If event is far away, sleep 10s. If closer, sleep 1s.
                sleep_time = 1.0 if time_diff < 60.0 else 5.0
                time.sleep(sleep_time)
        else:
            sys.stdout.write(
                f"\r[STATUS] No upcoming high impact news. Checking calendar... | "
                f"Balance: ${balance:.2f} "
            )
            sys.stdout.flush()
            time.sleep(10)

# ════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

def main():
    try:
        run_main_loop()
    except KeyboardInterrupt:
        log.info("Bot deactivated by user (Ctrl+C).")
    finally:
        mt5.shutdown()
        log.info("MT5 connection closed.")

if __name__ == "__main__":
    main()
