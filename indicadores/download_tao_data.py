import requests
import pandas as pd
import numpy as np
import time
from datetime import datetime

SYMBOL = "TAOUSDT"
INTERVAL = "3"   # 3 minutos
LIMIT = 1000

def fetch_bybit_klines(symbol, interval, start_ms, end_ms):
    url = "https://api.bybit.com/v5/market/kline"
    params = {
        "category": "linear",
        "symbol": symbol,
        "interval": interval,
        "start": start_ms,
        "end": end_ms,
        "limit": LIMIT
    }
    r = requests.get(url, params=params, timeout=10)
    data = r.json()
    if data["retCode"] != 0:
        print(f"Error: {data['retMsg']}")
        return []
    return data["result"]["list"]

def download_all(symbol, interval, days=730):
    now_ms = int(time.time() * 1000)
    interval_ms = int(interval) * 60 * 1000
    chunk_ms = LIMIT * interval_ms
    start_ms = now_ms - days * 24 * 3600 * 1000

    all_rows = []
    cur_end = now_ms
    print(f"Descargando {symbol} {interval}m — {days} dias...")

    while cur_end > start_ms:
        cur_start = max(cur_end - chunk_ms, start_ms)
        rows = fetch_bybit_klines(symbol, interval, cur_start, cur_end)
        if not rows:
            break
        all_rows.extend(rows)
        cur_end = int(rows[-1][0]) - interval_ms
        print(f"  {len(all_rows)} velas | hasta {datetime.utcfromtimestamp(cur_end/1000).strftime('%Y-%m-%d')}")
        time.sleep(0.2)

    if not all_rows:
        print("Sin datos.")
        return None

    df = pd.DataFrame(all_rows, columns=["ts","open","high","low","close","volume","turnover"])
    df["ts"] = pd.to_datetime(df["ts"].astype(float), unit="ms")
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return df

def ema(series, n):
    return series.ewm(span=n, adjust=False).mean()

def rma(series, n):
    return series.ewm(alpha=1/n, adjust=False).mean()

def compute_adx(df, n=14):
    hi, lo, cl = df["high"], df["low"], df["close"]
    up   = hi - hi.shift(1)
    down = lo.shift(1) - lo
    pdm  = np.where((up > down) & (up > 0), up, 0.0)
    mdm  = np.where((down > up) & (down > 0), down, 0.0)
    tr   = pd.concat([hi - lo,
                      (hi - cl.shift(1)).abs(),
                      (lo - cl.shift(1)).abs()], axis=1).max(axis=1)
    atr  = pd.Series(rma(tr, n))
    pdi  = 100 * pd.Series(rma(pd.Series(pdm), n)) / atr
    mdi  = 100 * pd.Series(rma(pd.Series(mdm), n)) / atr
    dx   = 100 * (pdi - mdi).abs() / (pdi + mdi)
    adx  = pd.Series(rma(dx, n))
    return adx, pdi, mdi

def compute_rsi(series, n=14):
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = rma(gain, n)
    avg_l = rma(loss, n)
    rs    = avg_g / avg_l.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def compute_vwap(df):
    hlc3 = (df["high"] + df["low"] + df["close"]) / 3
    cum_vol   = df.groupby(df["ts"].dt.date)["volume"].cumsum()
    cum_tp_vol = df.groupby(df["ts"].dt.date).apply(
        lambda g: (((g["high"]+g["low"]+g["close"])/3) * g["volume"]).cumsum()
    ).reset_index(level=0, drop=True)
    return cum_tp_vol / cum_vol

def backtest(df, adx_min, rsi_min, rsi_max, vol_mult, tp_pct, sl_pct,
             ema_fast=9, ema_slow=21, ema_trend=55):

    cl = df["close"]
    op = df["open"]
    vol = df["volume"]

    e_fast  = ema(cl, ema_fast)
    e_slow  = ema(cl, ema_slow)
    e_trend = ema(cl, ema_trend)

    adx, pdi, mdi = compute_adx(df)
    rsi = compute_rsi(cl)
    vol_ma = vol.rolling(20).mean()

    delta_vol  = vol * np.where(cl >= op, 1.0, -1.0)
    cvd_smooth = delta_vol.rolling(10).mean()

    try:
        vwap = compute_vwap(df)
    except Exception:
        vwap = pd.Series(np.nan, index=df.index)

    trend_l = (e_fast > e_slow) & (e_slow > e_trend)
    trend_s = (e_fast < e_slow) & (e_slow < e_trend)
    adx_ok  = adx > adx_min
    rsi_pl  = (rsi >= rsi_min) & (rsi <= rsi_max) & (rsi > rsi.shift(1))
    rsi_ps  = (rsi >= rsi_min) & (rsi <= rsi_max) & (rsi < rsi.shift(1))
    vol_ok  = vol > vol_ma * vol_mult
    cvd_l   = cvd_smooth > 0
    cvd_s   = cvd_smooth < 0
    vwap_l  = cl > vwap
    vwap_s  = cl < vwap

    long_sig  = trend_l & adx_ok & rsi_pl & vol_ok & cvd_l & vwap_l
    short_sig = trend_s & adx_ok & rsi_ps & vol_ok & cvd_s & vwap_s

    trades = []
    in_trade = False
    entry_price = 0.0
    direction = 0

    for i in range(len(df)):
        if not in_trade:
            if long_sig.iloc[i]:
                entry_price = cl.iloc[i]
                direction = 1
                in_trade = True
            elif short_sig.iloc[i]:
                entry_price = cl.iloc[i]
                direction = -1
                in_trade = True
        else:
            price = cl.iloc[i]
            if direction == 1:
                pct = (price - entry_price) / entry_price * 100
            else:
                pct = (entry_price - price) / entry_price * 100

            if pct >= tp_pct or pct <= -sl_pct:
                trades.append(tp_pct if pct >= tp_pct else -sl_pct)
                in_trade = False

    if not trades:
        return {"trades": 0, "wr": 0, "avg": 0, "pf": 0}

    wins   = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    wr     = len(wins) / len(trades) * 100
    avg    = np.mean(trades)
    pf     = (sum(wins) / abs(sum(losses))) if losses else 999.0

    return {"trades": len(trades), "wr": round(wr,2), "avg": round(avg,3), "pf": round(pf,3)}

# =====================
# MAIN
# =====================
if __name__ == "__main__":
    df = download_all(SYMBOL, INTERVAL, days=730)
    if df is None:
        exit(1)

    out_path = r"C:\Users\asusr\Desktop\TAOUSDT_3m.csv"
    df.to_csv(out_path, index=False)
    print(f"\nDatos guardados: {out_path} ({len(df)} velas)\n")

    print("="*60)
    print("OPTIMIZACION DE PARAMETROS")
    print("="*60)

    best = None
    results = []

    for adx_min in [20, 25, 30]:
        for rsi_min, rsi_max in [(40,60), (42,58), (45,55)]:
            for vol_mult in [1.0, 1.2, 1.5]:
                for tp_pct, sl_pct in [(3.0,0.8), (4.0,1.0), (4.5,1.0), (5.0,1.2)]:
                    r = backtest(df, adx_min, rsi_min, rsi_max, vol_mult, tp_pct, sl_pct)
                    if r["trades"] >= 30 and r["wr"] >= 55 and r["avg"] >= 1.5:
                        results.append({**r, "adx":adx_min, "rsi":f"{rsi_min}-{rsi_max}",
                                        "vol":vol_mult, "tp":tp_pct, "sl":sl_pct})

    results.sort(key=lambda x: (x["wr"], x["avg"]), reverse=True)

    if results:
        print(f"{'ADX':>4} {'RSI':>8} {'Vol':>4} {'TP':>5} {'SL':>4} {'Trades':>7} {'WR%':>6} {'Avg%':>6} {'PF':>6}")
        print("-"*60)
        for r in results[:20]:
            print(f"{r['adx']:>4} {r['rsi']:>8} {r['vol']:>4} {r['tp']:>5} {r['sl']:>4} "
                  f"{r['trades']:>7} {r['wr']:>6} {r['avg']:>6} {r['pf']:>6}")
        best = results[0]
        print(f"\nMEJOR COMBINACION:")
        print(f"  ADX>{best['adx']} | RSI {best['rsi']} | Vol x{best['vol']}")
        print(f"  TP={best['tp']}% | SL={best['sl']}%")
        print(f"  WR={best['wr']}% | Avg/trade={best['avg']}% | PF={best['pf']}")
        print(f"  Total trades: {best['trades']}")
    else:
        print("Sin combinaciones que cumplan WR>55% y Avg>1.5%")
        print("Top 10 por WR:")
        all_r = []
        for adx_min in [20, 25, 30]:
            for rsi_min, rsi_max in [(40,60), (42,58), (45,55)]:
                for vol_mult in [1.0, 1.2, 1.5]:
                    for tp_pct, sl_pct in [(3.0,0.8), (4.0,1.0), (4.5,1.0), (5.0,1.2)]:
                        r = backtest(df, adx_min, rsi_min, rsi_max, vol_mult, tp_pct, sl_pct)
                        if r["trades"] >= 20:
                            all_r.append({**r, "adx":adx_min, "rsi":f"{rsi_min}-{rsi_max}",
                                          "vol":vol_mult, "tp":tp_pct, "sl":sl_pct})
        all_r.sort(key=lambda x: x["wr"], reverse=True)
        print(f"{'ADX':>4} {'RSI':>8} {'Vol':>4} {'TP':>5} {'SL':>4} {'Trades':>7} {'WR%':>6} {'Avg%':>6} {'PF':>6}")
        for r in all_r[:10]:
            print(f"{r['adx']:>4} {r['rsi']:>8} {r['vol']:>4} {r['tp']:>5} {r['sl']:>4} "
                  f"{r['trades']:>7} {r['wr']:>6} {r['avg']:>6} {r['pf']:>6}")
