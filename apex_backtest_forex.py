"""
apex_backtest_forex.py  — APEX GOLD/FOREX Backtester  ($20 Account)
=====================================================================
Simulates the dynamic switching strategy:
  • Balance < $200  → Scan EURUSD, GBPUSD, AUDUSD (Forex Phase)
  • Balance >= $200 → Trade XAUUSD (Gold Phase)

Starting balance: $20
Risk per trade:   1%  (always hits broker minimum lot — we show real risk %)
"""

import sys, os, csv, math, datetime
from datetime import timezone, timedelta

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─── CONFIG ───────────────────────────────────────────────────────────────────
INITIAL_BALANCE  = 21.41
RISK_PCT         = 0.01
SWITCH_THRESHOLD = 200.0
FOREX_PAIRS      = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "EURGBP", "EURJPY", "GBPJPY", "CHFJPY", "CADJPY", "AUDJPY"]
GOLD_SYMBOL      = "XAUUSD"
BT_DAYS          = 30
RR_TP1, RR_TP2  = 1.5, 3.0
ATR_SL_BUF       = 0.3
ATR_MAX_SL        = 2.0
ATR_TRAIL         = 0.5

TF_M15 = mt5.TIMEFRAME_M15
TF_H1  = mt5.TIMEFRAME_H1
TF_H4  = mt5.TIMEFRAME_H4
TF_D1  = mt5.TIMEFRAME_D1

KILL_ZONES = [
    {"name": "London Open",  "start": (7,0),  "end": (9,0)},
    {"name": "NY Open",      "start": (13,0), "end": (15,0)},
    {"name": "London Close", "start": (16,0), "end": (17,0)},
]

OUT_TRADES = "apex_bt_forex_trades.csv"
OUT_EQUITY = "apex_bt_forex_equity.csv"
OUT_CHART  = "apex_bt_forex_report.png"

# ─── INDICATORS ───────────────────────────────────────────────────────────────
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def atr_series(df, n=14):
    df = df.copy()
    df["pc"] = df["close"].shift(1)
    df["tr"] = df.apply(lambda r: max(r["high"]-r["low"],
                                      abs(r["high"]-r["pc"]),
                                      abs(r["low"]-r["pc"])), axis=1)
    return df["tr"].rolling(n).mean()

def rsi_series(s, n=14):
    d = s.diff(); g = d.clip(lower=0); l = (-d).clip(lower=0)
    ag = g.ewm(alpha=1/n, adjust=False).mean()
    al = l.ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100/(1 + ag/al.replace(0,np.nan))

# ─── TIME ─────────────────────────────────────────────────────────────────────
def in_kz(dt):
    m = dt.hour*60+dt.minute
    return any(kz["start"][0]*60+kz["start"][1] <= m < kz["end"][0]*60+kz["end"][1]
               for kz in KILL_ZONES)

def kz_name(dt):
    m = dt.hour*60+dt.minute
    for kz in KILL_ZONES:
        if kz["start"][0]*60+kz["start"][1] <= m < kz["end"][0]*60+kz["end"][1]:
            return kz["name"]
    return "Outside KZ"

# ─── DATA ─────────────────────────────────────────────────────────────────────
def fetch(sym, tf, n):
    r = mt5.copy_rates_from_pos(sym, tf, 0, n)
    if r is None or len(r) < 10: return None
    df = pd.DataFrame(r)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df.set_index("time").sort_index()

def prepare(sym, days):
    n_d1=days+50; n_h4=days*6+200; n_h1=days*24+200; n_m15=days*96+500
    data = {}
    for name, tf, n in [("D1",TF_D1,n_d1),("H4",TF_H4,n_h4),
                         ("H1",TF_H1,n_h1),("M15",TF_M15,n_m15)]:
        df = fetch(sym, tf, n)
        if df is None:
            if name in ("H1","M15"): return None
            continue
        df["ema21"] = ema(df["close"],21)
        df["ema50"] = ema(df["close"],50)
        df["atr14"] = atr_series(df,14)
        df["rsi14"] = rsi_series(df["close"],14)
        data[name] = df
    return data

# ─── SIGNAL LOGIC ─────────────────────────────────────────────────────────────
def mtf_bias(ts, data):
    sc = {"B":0,"S":0}
    for tf,w in [("D1",3),("H4",2),("H1",2),("M15",1)]:
        df = data.get(tf)
        if df is None: continue
        sub = df[df.index <= ts]
        if len(sub) < 52: continue
        l = sub.iloc[-1]
        sc["B"] += w if l["ema21"]>l["ema50"] else 0
        sc["S"] += w if l["ema21"]<l["ema50"] else 0
        sc["B"] += 1 if l["close"]>l["ema21"] else 0
        sc["S"] += 1 if l["close"]<l["ema21"] else 0
    t = sc["B"]+sc["S"]
    if t==0: return "NEUTRAL"
    r = sc["B"]/t
    return "BULLISH" if r>=0.65 else "BEARISH" if r<=0.35 else "NEUTRAL"

def find_ob(sub, bias, price, sym, lb=40):
    recent = sub.tail(lb)
    min_body = 1.0 if "XAU" in sym else 0.0005
    obs = []
    for i in range(1,len(recent)-1):
        c,n = recent.iloc[i], recent.iloc[i+1]
        cb = abs(c["close"]-c["open"]); nb = abs(n["close"]-n["open"])
        if cb < min_body: continue
        if bias=="BULLISH" and c["close"]<c["open"] and n["close"]>n["open"] and nb>cb*0.7:
            top=float(c["open"])
            if top<price: obs.append({"top":top,"bot":float(c["low"]),"dist":price-top})
        elif bias=="BEARISH" and c["close"]>c["open"] and n["close"]<n["open"] and nb>cb*0.7:
            bot=float(c["close"])
            if bot>price: obs.append({"top":float(c["high"]),"bot":bot,"dist":bot-price})
    obs.sort(key=lambda x:x["dist"])
    return obs[0] if obs else None

def find_fvg(sub, bias, price, sym, lb=40):
    recent = sub.tail(lb); min_gap = 0.5 if "XAU" in sym else 0.00005
    fvgs=[]
    for i in range(1,len(recent)-1):
        p,n = recent.iloc[i-1], recent.iloc[i+1]
        if bias=="BULLISH":
            g = float(n["low"])-float(p["high"])
            if g>min_gap and float(p["high"])<price:
                fvgs.append({"mid":(float(n["low"])+float(p["high"]))/2,"dist":price-float(p["high"])})
        elif bias=="BEARISH":
            g = float(p["low"])-float(n["high"])
            if g>min_gap and float(p["low"])>price:
                fvgs.append({"mid":(float(p["low"])+float(n["high"]))/2,"dist":float(n["high"])-price})
    fvgs.sort(key=lambda x:x["dist"])
    return fvgs[0] if fvgs else None

def rsi_div(sub, bias, lb=20):
    r=sub.tail(lb); p=r["close"].values; rs=r["rsi14"].values
    for i in range(len(p)-5,len(p)-1):
        if i<5: continue
        if bias=="BULLISH" and p[i]<p[i-3] and rs[i]>rs[i-3]: return True
        if bias=="BEARISH" and p[i]>p[i-3] and rs[i]<rs[i-3]: return True
    return False

def engulf(sub, bias):
    if len(sub)<2: return False
    pv,la = sub.iloc[-2], sub.iloc[-1]
    if bias=="BULLISH":
        return (pv["close"]<pv["open"] and la["close"]>la["open"]
                and la["close"]>pv["open"] and la["open"]<pv["close"]
                and abs(la["close"]-la["open"])>abs(pv["close"]-pv["open"])*0.8)
    if bias=="BEARISH":
        return (pv["close"]>pv["open"] and la["close"]<la["open"]
                and la["close"]<pv["open"] and la["open"]>pv["close"]
                and abs(la["close"]-la["open"])>abs(pv["close"]-pv["open"])*0.8)
    return False

def bos(sub, bias, lb=15):
    if len(sub)<lb+2: return False
    prior=sub.tail(lb+1).iloc[:-1]; lc=float(sub.iloc[-1]["close"])
    return lc>float(prior["high"].max()) if bias=="BULLISH" else lc<float(prior["low"].min())

def signal_for(ts, sym, data):
    m15 = data["M15"][data["M15"].index<=ts]
    h1  = data["H1"][data["H1"].index<=ts]
    if len(m15)<60 or len(h1)<30: return None

    ts_dt = ts.to_pydatetime()
    if not in_kz(ts_dt): return None

    bias = mtf_bias(ts, data)
    if bias=="NEUTRAL": return None

    price = float(m15.iloc[-1]["close"])
    atr   = float(m15.iloc[-1]["atr14"])
    rv    = float(m15.iloc[-1]["rsi14"])
    if atr<=0 or math.isnan(atr): return None

    # swing
    sh = float(h1.tail(30)["high"].max()); sl_sw = float(h1.tail(30)["low"].min())
    rng = sh-sl_sw
    if rng<=0: return None
    zp = (price-sl_sw)/rng

    if bias=="BULLISH" and zp>0.45: return None
    if bias=="BEARISH" and zp<0.55: return None
    if bias=="BULLISH" and rv>65: return None
    if bias=="BEARISH" and rv<35: return None

    ob  = find_ob(m15, bias, price, sym)
    fvg = find_fvg(m15, bias, price, sym)
    f618 = sh-0.618*(sh-sl_sw); f786 = sh-0.786*(sh-sl_sw)
    nf   = f618 if abs(price-f618)<abs(price-f786) else f786

    conf = sum([
        ob  is not None and abs(price-ob["top"])<=atr,
        fvg is not None and abs(price-fvg["mid"])<=atr*1.5,
        abs(price-nf)<=atr,
    ])
    if conf<1: return None

    n_trig = sum([rsi_div(m15,bias), engulf(m15,bias), bos(m15,bias)])
    if n_trig<2: return None

    dec = 5 if "XAU" not in sym else 2
    if bias=="BULLISH":
        sl_base = ob["bot"] if ob else sl_sw
        sl = round(sl_base - ATR_SL_BUF*atr, dec)
        sl_d = price-sl
        if sl_d>ATR_MAX_SL*atr: sl=round(price-ATR_MAX_SL*atr,dec); sl_d=ATR_MAX_SL*atr
        if sl_d<(0.5 if "XAU" in sym else 0.0003): return None
        tp1=round(price+RR_TP1*sl_d,dec); tp2=round(price+RR_TP2*sl_d,dec)
        act="BUY"
    else:
        sl_base = ob["top"] if ob else sh
        sl = round(sl_base + ATR_SL_BUF*atr, dec)
        sl_d = sl-price
        if sl_d>ATR_MAX_SL*atr: sl=round(price+ATR_MAX_SL*atr,dec); sl_d=ATR_MAX_SL*atr
        if sl_d<(0.5 if "XAU" in sym else 0.0003): return None
        tp1=round(price-RR_TP1*sl_d,dec); tp2=round(price-RR_TP2*sl_d,dec)
        act="SELL"

    return {"action":act,"entry":price,"sl":sl,"tp1":tp1,"tp2":tp2,
            "sl_d":sl_d,"atr":atr,"bias":bias,"sym":sym,
            "session":kz_name(ts_dt),"n_trig":n_trig}

# ─── LOT SIZING ───────────────────────────────────────────────────────────────
def lot_size(balance, sl_d, sym):
    info = mt5.symbol_info(sym)
    if info is None: return 0.01
    active_risk_pct = 0.075 if balance < SWITCH_THRESHOLD else RISK_PCT
    risk_money   = balance * active_risk_pct
    risk_per_lot = (sl_d / info.trade_tick_size) * info.trade_tick_value
    if risk_per_lot <= 0: return info.volume_min
    lots = risk_money / risk_per_lot
    lots = round(round(lots/info.volume_step)*info.volume_step, 2)
    return max(info.volume_min, min(lots, info.volume_max))

def actual_risk_pct(balance, lots, sl_d, sym):
    info = mt5.symbol_info(sym)
    if info is None or balance<=0: return 0
    risk = (sl_d / info.trade_tick_size) * info.trade_tick_value * lots
    return risk / balance * 100

# ─── POSITION CLASS ───────────────────────────────────────────────────────────
class Pos:
    def __init__(self, sig, lots, part, ts):
        self.act    = sig["action"]; self.entry = sig["entry"]
        self.sl     = sig["sl"];     self.tp = sig["tp1"] if part=="P1" else sig["tp2"]
        self.tp1l   = sig["tp1"];    self.sl_d = sig["sl_d"]
        self.atr    = sig["atr"];    self.lots = lots; self.part = part
        self.ts     = ts;            self.sym = sig["sym"]
        self.sess   = sig["session"]; self.bias = sig["bias"]
        self.trail  = sig["sl"];     self.be_done = False

    def pnl(self, xp):
        d = (xp-self.entry) if self.act=="BUY" else (self.entry-xp)
        info = mt5.symbol_info(self.sym)
        if info:
            return round(d/info.trade_tick_size*info.trade_tick_value*self.lots, 2)
        # fallback gold
        return round(d*self.lots*100, 2)

    def sl_hit(self, lo, hi):
        s = self.trail if self.part=="P2" else self.sl
        return s if (self.act=="BUY" and lo<=s) or (self.act=="SELL" and hi>=s) else None

    def tp_hit(self, lo, hi):
        return self.tp if (self.act=="BUY" and hi>=self.tp) or (self.act=="SELL" and lo<=self.tp) else None

    def upd_be(self, bar):
        if self.be_done or self.part!="P1": return
        dist = abs(self.tp-self.entry)
        if dist<=0: return
        prog = abs(float(bar["close"])-self.entry)/dist
        if prog>=0.75:
            info = mt5.symbol_info(self.sym)
            point = info.point if info else (0.01 if "XAU" in self.sym else 0.00001)
            decimals = info.digits if info else (2 if "XAU" in self.sym else 5)
            buffer = 5 * point
            self.sl = round(self.entry + (buffer if self.act=="BUY" else -buffer), decimals)
            self.be_done = True

    def upd_trail(self, bar):
        if self.part!="P2": return
        cur = float(bar["close"]); atr = float(bar["atr14"])
        info = mt5.symbol_info(self.sym)
        decimals = info.digits if info else (2 if "XAU" in self.sym else 5)
        if self.act=="BUY" and cur>=self.tp1l:
            ns = round(cur-ATR_TRAIL*atr, decimals)
            if ns>self.trail: self.trail=ns
        elif self.act=="SELL" and cur<=self.tp1l:
            ns = round(cur+ATR_TRAIL*atr, decimals)
            if self.trail==self.sl or ns<self.trail: self.trail=ns


# ─── BACKTEST ENGINE ──────────────────────────────────────────────────────────
def run(all_data):
    balance  = INITIAL_BALANCE
    peak     = balance; max_dd = 0.0
    positions= []; trades=[]; eq_curve=[]
    trade_id = 0

    # Get M15 bars for EURUSD as the time spine
    spine_sym = FOREX_PAIRS[0]
    m15_spine = all_data[spine_sym]["M15"]
    cutoff    = m15_spine.index[-1] - pd.Timedelta(days=BT_DAYS)
    m15_bt    = m15_spine[m15_spine.index>=cutoff]

    print(f"\nBacktest: {m15_bt.index[0].date()} -> {m15_bt.index[-1].date()}")
    print(f"M15 bars: {len(m15_bt):,}  |  Start balance: ${balance:.2f}\n")

    with open(OUT_TRADES,"w",newline="",encoding="utf-8") as f:
        csv.writer(f).writerow([
            "id","ts","exit_ts","sym","sess","act","entry","exit",
            "sl","tp","lots","pnl","real_risk_pct","part","result","balance","phase"
        ])

    for i,(ts,bar) in enumerate(m15_bt.iterrows()):
        bh=float(bar["high"]); bl=float(bar["low"]); bc=float(bar["close"])

        # manage positions
        for pos in positions[:]:
            pos.upd_be(bar); pos.upd_trail(bar)
            sh=pos.sl_hit(bl,bh); th=pos.tp_hit(bl,bh)
            xp=None; res=None
            if sh and th: xp=sh; res="SL"
            elif sh:       xp=sh; res="SL"
            elif th:       xp=th; res="TP"
            if xp:
                p=pos.pnl(xp); balance=round(balance+p,4)
                phase = "FOREX" if balance<SWITCH_THRESHOLD else "GOLD"
                trade_id+=1
                row=[trade_id, pos.ts.isoformat(), ts.isoformat(), pos.sym,
                     pos.sess, pos.act, pos.entry, xp,
                     pos.sl, pos.tp, pos.lots, p,
                     round(actual_risk_pct(balance,pos.lots,pos.sl_d,pos.sym),1),
                     pos.part, res, balance, phase]
                trades.append(row)
                with open(OUT_TRADES,"a",newline="",encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
                positions.remove(pos)

        # equity
        unr = sum(
            ((bc-p.entry) if p.act=="BUY" else (p.entry-bc))
            / mt5.symbol_info(p.sym).trade_tick_size
            * mt5.symbol_info(p.sym).trade_tick_value * p.lots
            for p in positions if mt5.symbol_info(p.sym)
        )
        eq = round(balance+unr, 4)
        peak = max(peak,eq); dd = (peak-eq)/peak*100 if peak>0 else 0
        max_dd = max(max_dd,dd)
        eq_curve.append({"time":ts,"balance":balance,"equity":eq,"dd":round(dd,2)})

        if len(positions)>0: continue   # max 1 signal at a time

        # generate signal
        ts_dt = ts.to_pydatetime()
        if not in_kz(ts_dt): continue

        phase = "FOREX" if balance < SWITCH_THRESHOLD else "GOLD"
        sig = None

        if phase=="FOREX":
            for sym in FOREX_PAIRS:
                d = all_data.get(sym)
                if d is None: continue
                s = signal_for(ts, sym, d)
                if s:
                    sig=s; break
        else:
            d = all_data.get(GOLD_SYMBOL)
            if d: sig = signal_for(ts, GOLD_SYMBOL, d)

        if sig:
            total = lot_size(balance, sig["sl_d"], sig["sym"])
            info  = mt5.symbol_info(sig["sym"])
            vmin  = info.volume_min if info else 0.01
            vstep = info.volume_step if info else 0.01
            half  = max(vmin, round(round(total/2/vstep)*vstep, 2))
            rest  = max(vmin, round(round((total-half)/vstep)*vstep, 2))

            for lots, part in [(half,"P1"),(rest,"P2")]:
                p = Pos(sig, lots, part, ts)
                positions.append(p)

        if i%2000==0:
            pct=i/len(m15_bt)*100
            print(f"  {pct:5.1f}%  Balance=${balance:.2f}  MaxDD={max_dd:.1f}%  Trades={trade_id}", end="\r")

    # close remaining
    for pos in positions:
        xp = float(m15_bt.iloc[-1]["close"])
        p = pos.pnl(xp); balance=round(balance+p,4)
        trade_id+=1
        with open(OUT_TRADES,"a",newline="",encoding="utf-8") as f:
            csv.writer(f).writerow([trade_id,pos.ts.isoformat(),m15_bt.index[-1].isoformat(),
                                    pos.sym,pos.sess,pos.act,pos.entry,xp,
                                    pos.sl,pos.tp,pos.lots,p,"-","OPEN@END","OPEN@END",balance,
                                    "FOREX" if balance<SWITCH_THRESHOLD else "GOLD"])

    print(f"\n  100.0%  Balance=${balance:.2f}  MaxDD={max_dd:.1f}%  Trades={trade_id}")
    eq_df = pd.DataFrame(eq_curve)
    eq_df.to_csv(OUT_EQUITY, index=False)
    return {"trades":trades,"eq":eq_df,"balance":balance,"max_dd":max_dd}

# ─── STATS ────────────────────────────────────────────────────────────────────
def stats(res):
    rows=res["trades"]
    if not rows: return {}
    df=pd.DataFrame(rows,columns=[
        "id","ts","exit_ts","sym","sess","act","entry","exit",
        "sl","tp","lots","pnl","real_risk_pct","part","result","balance","phase"
    ])
    real=df[~df["result"].isin(["OPEN@END"])].copy()
    wins=real[real["pnl"]>0]; loss=real[real["pnl"]<=0]
    wr   = len(wins)/max(len(real),1)*100
    pf   = abs(wins["pnl"].sum()/loss["pnl"].sum()) if loss["pnl"].sum()!=0 else float("inf")
    net  = res["balance"]-INITIAL_BALANCE
    netp = net/INITIAL_BALANCE*100
    # sharpe
    eq=res["eq"].copy()
    eq["time"]=pd.to_datetime(eq["time"],utc=True)
    db=eq.set_index("time")["balance"].resample("D").last().dropna()
    dr=db.pct_change().dropna()
    sharpe=(dr.mean()/dr.std()*math.sqrt(252)) if dr.std()>0 else 0
    # by sym
    by_sym=real.groupby("sym")["pnl"].agg(["sum","count","mean"])
    # by phase
    by_phase=real.groupby("phase")["pnl"].agg(["sum","count","mean"])
    # avg actual risk
    avg_risk = real["real_risk_pct"].apply(pd.to_numeric,errors="coerce").mean()
    return {"total":len(real),"wins":len(wins),"loss":len(loss),
            "wr":round(wr,1),"pf":round(pf,2),"net":round(net,4),
            "netp":round(netp,1),"avg_win":round(wins["pnl"].mean(),4),
            "avg_loss":round(loss["pnl"].mean(),4),
            "max_dd":round(res["max_dd"],2),"sharpe":round(sharpe,2),
            "final":round(res["balance"],4),"by_sym":by_sym,
            "by_phase":by_phase,"df":real,"avg_risk":round(avg_risk,1)}

def report(s):
    sep="="*62
    print(f"\n{sep}")
    print("  APEX  $20 ACCOUNT — BACKTEST REPORT (180 Days)")
    print(sep)
    print(f"  Start Balance     : ${INITIAL_BALANCE:.2f}")
    print(f"  Final Balance     : ${s['final']:.2f}")
    print(f"  Net P&L           : ${s['net']:.2f}  ({s['netp']:+.1f}%)")
    print(f"  Max Drawdown      : {s['max_dd']:.1f}%")
    print(f"  Sharpe Ratio      : {s['sharpe']:.2f}")
    print(f"  Avg Actual Risk/Trade: {s['avg_risk']:.1f}%  (target 1%, min-lot enforced)")
    print("-"*62)
    print(f"  Total Trades      : {s['total']}")
    print(f"  Win Rate          : {s['wr']:.1f}%  ({s['wins']}W / {s['loss']}L)")
    print(f"  Profit Factor     : {s['pf']:.2f}")
    print(f"  Avg Win           : ${s['avg_win']:.4f}")
    print(f"  Avg Loss          : ${s['avg_loss']:.4f}")
    print("-"*62)
    print("  BY SYMBOL:")
    print(f"  {'Symbol':<10} {'Trades':>6} {'Total PnL':>12} {'Avg':>10}")
    for sym,row in s["by_sym"].iterrows():
        print(f"  {sym:<10} {int(row['count']):>6} ${row['sum']:>11.4f} ${row['mean']:>9.4f}")
    print("-"*62)
    print("  BY PHASE:")
    for ph,row in s["by_phase"].iterrows():
        print(f"  {ph:<8} | Trades={int(row['count'])} | Total=${row['sum']:.4f} | Avg=${row['mean']:.4f}")
    print(sep)

# ─── CHART ────────────────────────────────────────────────────────────────────
def chart(s, res):
    eq=res["eq"].copy()
    eq["time"]=pd.to_datetime(eq["time"],utc=True)
    eq["balance"]=eq["balance"].astype(float)
    eq["dd"]=eq["dd"].astype(float)
    dbal=eq.set_index("time")["balance"].resample("D").last().dropna()
    ddd =eq.set_index("time")["dd"].resample("D").max().dropna()

    df=s["df"].copy()
    df["pnl"]=df["pnl"].astype(float)

    fig=plt.figure(figsize=(18,13),facecolor="#0d1117")
    fig.suptitle(
        f"APEX  $20 Account Backtest  |  180d  |  Start $20.00 -> End ${s['final']:.2f}  |  Win Rate {s['wr']:.0f}%",
        fontsize=13,color="white",fontweight="bold",y=0.98)
    gs=gridspec.GridSpec(3,3,figure=fig,hspace=0.45,wspace=0.35)

    def ax_style(ax,title):
        ax.set_facecolor("#161b22")
        ax.set_title(title,color="white",fontsize=10)
        ax.tick_params(colors="white",labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor("#30363d")

    # 1. Equity
    ax1=fig.add_subplot(gs[0,:])
    color="#3fb950" if s["net"]>=0 else "#f85149"
    ax1.fill_between(dbal.index,dbal.values,INITIAL_BALANCE,alpha=0.2,color=color)
    ax1.plot(dbal.index,dbal.values,color=color,lw=1.8,label="Balance")
    ax1.axhline(INITIAL_BALANCE,color="#6e7681",lw=0.8,ls="--",label=f"Start ${INITIAL_BALANCE:.0f}")
    ax1.axhline(SWITCH_THRESHOLD,color="#d29922",lw=0.8,ls=":",label=f"Switch to Gold ${SWITCH_THRESHOLD:.0f}")
    ax1.set_ylabel("Balance ($)",color="#8b949e",fontsize=9)
    ax1.legend(facecolor="#161b22",labelcolor="white",fontsize=8)
    ax_style(ax1,"Equity Curve — $20 Start (dashed line = Gold switch threshold)")

    # 2. Drawdown
    ax2=fig.add_subplot(gs[1,:2])
    ax2.fill_between(ddd.index,ddd.values,0,color="#f85149",alpha=0.5)
    ax2.plot(ddd.index,ddd.values,color="#f85149",lw=1.2)
    ax2.invert_yaxis(); ax2.set_ylabel("DD %",color="#8b949e",fontsize=9)
    ax_style(ax2,"Drawdown (%)")

    # 3. P&L Dist
    ax3=fig.add_subplot(gs[1,2])
    pnls=df["pnl"].values
    ax3.hist(pnls[pnls>0],bins=15,color="#3fb950",alpha=0.75,label="Wins")
    ax3.hist(pnls[pnls<=0],bins=15,color="#f85149",alpha=0.75,label="Losses")
    ax3.legend(facecolor="#161b22",labelcolor="white",fontsize=8)
    ax3.set_xlabel("P&L ($)",color="#8b949e",fontsize=8)
    ax_style(ax3,"P&L Distribution")

    # 4. Pie
    ax4=fig.add_subplot(gs[2,0])
    ax4.set_facecolor("#161b22")
    ax4.pie([s["wins"],s["loss"]],
            labels=[f"Win ({s['wr']}%)",f"Loss ({100-s['wr']:.0f}%)"],
            colors=["#3fb950","#f85149"],autopct="%1.0f%%",
            textprops={"color":"white","fontsize":9},
            wedgeprops={"edgecolor":"#0d1117","lw":1.5})
    ax4.set_title("Win/Loss",color="white",fontsize=10)

    # 5. By Symbol
    ax5=fig.add_subplot(gs[2,1])
    bs=s["by_sym"]
    cols=["#3fb950" if v>=0 else "#f85149" for v in bs["sum"]]
    ax5.bar(bs.index,bs["sum"],color=cols,edgecolor="#0d1117")
    ax5.set_ylabel("Total PnL ($)",color="#8b949e",fontsize=8)
    ax_style(ax5,"P&L by Symbol")
    ax5.tick_params(axis="x",labelsize=7)

    # 6. Metrics
    ax6=fig.add_subplot(gs[2,2])
    ax6.set_facecolor("#161b22"); ax6.axis("off")
    ax6.text(0.5,1.05,"Key Metrics",transform=ax6.transAxes,
             ha="center",color="white",fontsize=11,fontweight="bold")
    items=[("Net Return",f"{s['netp']:+.1f}%"),("Profit Factor",f"{s['pf']:.2f}"),
           ("Sharpe Ratio",f"{s['sharpe']:.2f}"),("Max Drawdown",f"{s['max_dd']:.1f}%"),
           ("Total Trades",f"{s['total']}"),("Avg Win",f"${s['avg_win']:.4f}"),
           ("Avg Loss",f"${s['avg_loss']:.4f}"),("Avg Risk/Trade",f"{s['avg_risk']:.1f}%")]
    y=0.92
    for lbl,val in items:
        c="#3fb950" if any(x in val for x in ["+","PF","Sh"]) and "-" not in val else "#58a6ff"
        if lbl in ("Max Drawdown","Avg Loss","Avg Risk/Trade"): c="#f85149"
        ax6.text(0.05,y,lbl+":",transform=ax6.transAxes,color="#8b949e",fontsize=9,va="top")
        ax6.text(0.95,y,val,transform=ax6.transAxes,color=c,fontsize=9,va="top",ha="right",fontweight="bold")
        y-=0.11

    plt.savefig(OUT_CHART,dpi=150,bbox_inches="tight",facecolor="#0d1117")
    print(f"Chart saved -> {OUT_CHART}")

# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    print("="*62)
    print("  APEX $20 Account Backtester")
    print(f"  Forex Phase: {FOREX_PAIRS}  |  Gold Phase: ${SWITCH_THRESHOLD:.0f}+")
    print(f"  Window: {BT_DAYS} days  |  Risk: {RISK_PCT*100:.1f}%  |  Start: ${INITIAL_BALANCE:.2f}")
    print("="*62)

    if not mt5.initialize():
        print(f"MT5 init failed: {mt5.last_error()}"); sys.exit(1)

    try:
        all_data = {}
        syms = FOREX_PAIRS + [GOLD_SYMBOL]
        for sym in syms:
            mt5.symbol_select(sym, True)
            print(f"Fetching {sym}...")
            d = prepare(sym, BT_DAYS)
            if d:
                all_data[sym] = d
                print(f"  {sym}: M15={len(d['M15']):,} bars  H1={len(d['H1']):,}")
            else:
                print(f"  {sym}: FAILED - skipping")

        res = run(all_data)
        s   = stats(res)
        if not s:
            print("No trades generated."); return
        report(s)
        chart(s, res)
        print(f"\nTrades -> {OUT_TRADES}")
        print(f"Equity -> {OUT_EQUITY}")
        print(f"Chart  -> {OUT_CHART}")
    finally:
        mt5.shutdown()

if __name__ == "__main__":
    main()
