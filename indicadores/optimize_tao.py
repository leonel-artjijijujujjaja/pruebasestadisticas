import pandas as pd
import numpy as np

CSV = r"C:\Users\asusr\Desktop\TAOUSDT_3m.csv"
print(f"Cargando {CSV}...")
df = pd.read_csv(CSV, parse_dates=["ts"])
print(f"Velas: {len(df)} | {df['ts'].min().date()} -> {df['ts'].max().date()}\n")

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def rma(s, n):
    return s.ewm(alpha=1/n, adjust=False).mean()

def compute_adx(df, n=14):
    hi, lo, cl = df["high"], df["low"], df["close"]
    up   = hi.diff()
    down = -lo.diff()
    pdm  = np.where((up > down) & (up > 0), up, 0.0)
    mdm  = np.where((down > up) & (down > 0), down, 0.0)
    tr   = pd.concat([hi-lo, (hi-cl.shift()).abs(), (lo-cl.shift()).abs()], axis=1).max(axis=1)
    atr  = rma(tr, n)
    pdi  = 100 * rma(pd.Series(pdm, index=df.index), n) / atr
    mdi  = 100 * rma(pd.Series(mdm, index=df.index), n) / atr
    dx   = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx.fillna(0), n), pdi, mdi

def compute_rsi(s, n=14):
    d = s.diff()
    g = rma(d.clip(lower=0), n)
    l = rma((-d).clip(lower=0), n)
    return 100 - 100/(1 + g/l.replace(0, np.nan))

def backtest(df, adx_min, vol_mult, tp_pct, sl_pct,
             score_min=8, use_kz=True,
             ef=9, em=21, es=55):
    cl = df["close"].values
    op = df["open"].values
    hi = df["high"].values
    lo = df["low"].values
    vol = df["volume"].values
    ts  = df["ts"]

    # Kill Zone (UTC hour)
    h_utc = ts.dt.hour.values  # naive = UTC from Bybit
    kz = (h_utc >= 7) & (h_utc < 10) | (h_utc >= 13) & (h_utc < 16)

    # EMAs
    cl_s = df["close"]
    e9  = ema(cl_s, ef).values
    e21 = ema(cl_s, em).values
    e55 = ema(cl_s, es).values

    # ADX
    adx, _, _ = compute_adx(df)
    adx = adx.values

    # ATR + volatility
    tr   = pd.concat([df["high"]-df["low"],
                       (df["high"]-df["close"].shift()).abs(),
                       (df["low"]-df["close"].shift()).abs()], axis=1).max(axis=1)
    atr  = rma(tr, 14).values
    atr_sma = pd.Series(atr).rolling(20).mean().values
    rng_sma = pd.Series(hi-lo).rolling(20).mean().values
    vol_score = ((atr > atr_sma*0.95).astype(int) +
                 ((hi-lo) > rng_sma*0.80).astype(int))

    # Volume Z-score
    vol_s   = pd.Series(vol)
    vol_mean = vol_s.rolling(20).mean().values
    vol_std  = vol_s.rolling(20).std().values
    z_vol    = np.where(vol_std > 0, (vol - vol_mean)/vol_std, 0.0)
    vol_pts  = np.where(z_vol > 1.8, 3, np.where(z_vol > vol_mult, 2,
                np.where(z_vol > vol_mult-0.4, 1, 0)))
    vol_pass = z_vol > vol_mult

    # Momentum
    body = np.abs(cl - op)
    bull0 = (cl > op) & (body > atr*0.20)
    bull1 = np.roll((cl > op) & (body > atr*0.20), 1)
    bull2 = np.roll((cl > op) & (body > atr*0.20), 2)
    body1 = np.roll(body, 1)
    accel = body >= body1*0.85
    mom_l = np.where(bull0 & bull1 & bull2 & accel, 3,
            np.where(bull0 & bull1 & accel, 2,
            np.where(bull0, 1, 0)))

    bear0 = (cl < op) & (body > atr*0.20)
    bear1 = np.roll((cl < op) & (body > atr*0.20), 1)
    bear2 = np.roll((cl < op) & (body > atr*0.20), 2)
    mom_s = np.where(bear0 & bear1 & bear2 & accel, 3,
            np.where(bear0 & bear1 & accel, 2,
            np.where(bear0, 1, 0)))

    # Trend score (3m + 15m proxy via EMA55 slope)
    e55_slope = np.sign(e55 - np.roll(e55, 5))
    trend_l = ((e9 > e21) & (e21 > e55) & (e9 > np.roll(e9,1))).astype(int)
    trend_s = ((e9 < e21) & (e21 < e55) & (e9 < np.roll(e9,1))).astype(int)
    slope_l = (e55_slope > 0).astype(int)
    slope_s = (e55_slope < 0).astype(int)
    trend_pts_l = trend_l + slope_l
    trend_pts_s = trend_s + slope_s

    # Breakout
    brk_l = np.where(cl > np.roll(hi,1), np.where((cl-np.roll(hi,1))/np.maximum(atr,1e-8) > 0.20, 2, 1), 0)
    brk_s = np.where(cl < np.roll(lo,1), np.where((np.roll(lo,1)-cl)/np.maximum(atr,1e-8) > 0.20, 2, 1), 0)

    # VWAP (simple daily rolling proxy)
    hlc3 = (hi + lo + cl) / 3
    vwap = pd.Series(hlc3*vol).rolling(480).sum().values / \
           pd.Series(vol).rolling(480).sum().replace(0, np.nan).values
    vwap_l = cl > vwap
    vwap_s = cl < vwap

    # Extension filter
    not_ext_l = np.abs(cl - e55) / np.maximum(atr, 1e-8) <= 3.8
    not_ext_s = np.abs(cl - e55) / np.maximum(atr, 1e-8) <= 3.8

    # Score
    score_l = mom_l + vol_pts + trend_pts_l + vol_score + brk_l
    score_s = mom_s + vol_pts + trend_pts_s + vol_score + brk_s

    # Conditions
    kz_ok  = kz if use_kz else np.ones(len(df), dtype=bool)
    long_c = (kz_ok & (adx > adx_min) & vwap_l & not_ext_l
              & vol_pass & trend_l.astype(bool) & (score_l >= score_min))
    short_c= (kz_ok & (adx > adx_min) & vwap_s & not_ext_s
              & vol_pass & trend_s.astype(bool) & (score_s >= score_min))

    # Simulation
    trades = []
    in_trade = False
    entry_p = 0.0
    direction = 0

    for i in range(200, len(df)):
        if not in_trade:
            if long_c[i]:
                entry_p = cl[i]; direction = 1; in_trade = True
            elif short_c[i]:
                entry_p = cl[i]; direction = -1; in_trade = True
        else:
            p = cl[i]
            pct = ((p - entry_p)/entry_p*100) if direction==1 else ((entry_p-p)/entry_p*100)
            if pct >= tp_pct or pct <= -sl_pct:
                trades.append(tp_pct if pct >= tp_pct else -sl_pct)
                in_trade = False

    if len(trades) < 30:
        return None

    wins   = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    wr     = len(wins)/len(trades)*100
    avg    = np.mean(trades)
    pf     = sum(wins)/abs(sum(losses)) if losses else 999.0
    return {"trades": len(trades), "wr": round(wr,2),
            "avg": round(avg,3), "pf": round(pf,3)}

# =====================
# GRID SEARCH
# =====================
print(f"{'ADX':>4} {'KZ':>3} {'ScMin':>5} {'Vol':>4} {'TP':>5} {'SL':>4} "
      f"{'Trades':>7} {'WR%':>6} {'Avg%':>6} {'PF':>6}")
print("-"*60)

results = []
for adx_min in [15, 20, 25]:
    for use_kz in [True, False]:
        for score_min in [6, 7, 8, 9]:
            for vol_mult in [0.5, 0.8, 1.0]:
                for tp_pct, sl_pct in [(3.5,0.8),(4.0,1.0),(4.5,1.0),(5.0,1.2)]:
                    r = backtest(df, adx_min, vol_mult, tp_pct, sl_pct,
                                 score_min=score_min, use_kz=use_kz)
                    if r and r["wr"] >= 55 and r["avg"] >= 1.5:
                        results.append({**r, "adx":adx_min, "kz":use_kz,
                                        "sc":score_min, "vol":vol_mult,
                                        "tp":tp_pct, "sl":sl_pct})

results.sort(key=lambda x: (-x["wr"], -x["avg"]))

if results:
    for r in results[:25]:
        print(f"{r['adx']:>4} {'Y' if r['kz'] else 'N':>3} {r['sc']:>5} "
              f"{r['vol']:>4} {r['tp']:>5} {r['sl']:>4} "
              f"{r['trades']:>7} {r['wr']:>6} {r['avg']:>6} {r['pf']:>6}")
    best = results[0]
    print(f"\n{'='*60}")
    print(f"MEJOR: ADX>{best['adx']} | KZ={'SI' if best['kz'] else 'NO'} | "
          f"Score>={best['sc']} | Vol>{best['vol']}")
    print(f"  TP={best['tp']}% | SL={best['sl']}%")
    print(f"  WR={best['wr']}% | Avg/trade={best['avg']}% | PF={best['pf']}")
    print(f"  Total trades: {best['trades']}")
else:
    print("Sin resultados WR>=55% y Avg>=1.5%. Top 15 por WR:")
    all_r = []
    for adx_min in [15, 20, 25]:
        for use_kz in [True, False]:
            for score_min in [5, 6, 7, 8]:
                for vol_mult in [0.3, 0.5, 0.8]:
                    for tp_pct, sl_pct in [(3.0,0.8),(4.0,1.0),(4.5,1.0)]:
                        r = backtest(df, adx_min, vol_mult, tp_pct, sl_pct,
                                     score_min=score_min, use_kz=use_kz)
                        if r and r["trades"] >= 30:
                            all_r.append({**r, "adx":adx_min, "kz":use_kz,
                                          "sc":score_min, "vol":vol_mult,
                                          "tp":tp_pct, "sl":sl_pct})
    all_r.sort(key=lambda x: -x["wr"])
    print(f"{'ADX':>4} {'KZ':>3} {'ScMin':>5} {'Vol':>4} {'TP':>5} {'SL':>4} "
          f"{'Trades':>7} {'WR%':>6} {'Avg%':>6} {'PF':>6}")
    for r in all_r[:15]:
        print(f"{r['adx']:>4} {'Y' if r['kz'] else 'N':>3} {r['sc']:>5} "
              f"{r['vol']:>4} {r['tp']:>5} {r['sl']:>4} "
              f"{r['trades']:>7} {r['wr']:>6} {r['avg']:>6} {r['pf']:>6}")
