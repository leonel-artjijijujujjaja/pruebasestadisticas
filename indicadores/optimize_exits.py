import pandas as pd
import numpy as np
from scipy.signal import argrelmax, argrelmin

CSV = r"C:\Users\asusr\Desktop\TAOUSDT_3m.csv"
print(f"Cargando {CSV}...")
df = pd.read_csv(CSV, parse_dates=["ts"])
df = df.reset_index(drop=True)
print(f"Velas: {len(df)} | {df['ts'].min().date()} -> {df['ts'].max().date()}\n")

def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rma(s, n): return s.ewm(alpha=1/n, adjust=False).mean()

# =====================
# INDICADORES
# =====================
cl = df["close"].values
op = df["open"].values
hi = df["high"].values
lo = df["low"].values
vol = df["volume"].values
ts  = df["ts"]

e9  = ema(pd.Series(cl), 9).values
e21 = ema(pd.Series(cl), 21).values
e50 = ema(pd.Series(cl), 50).values

tr  = pd.concat([df["high"]-df["low"],
                 (df["high"]-df["close"].shift()).abs(),
                 (df["low"] -df["close"].shift()).abs()], axis=1).max(axis=1)
atr = rma(tr, 14).values

hlc3 = (hi + lo + cl) / 3.0
vwap = (pd.Series(hlc3*vol).rolling(480).sum().values /
        np.maximum(pd.Series(vol).rolling(480).sum().values, 1e-8))

h_utc = ts.dt.hour.values
kz    = (((h_utc >= 7) & (h_utc < 10)) |
         ((h_utc >= 13) & (h_utc < 16)) |
         ((h_utc >= 0)  & (h_utc < 3)))

vol_mean = pd.Series(vol).rolling(20).mean().values
rvol     = vol / np.maximum(vol_mean, 1e-8)

# =====================
# SWING HIGHS / LOWS
# argrelmax con order=10 equivale a ta.pivothigh(10,10) en TV
# Se aplica delay de 10 barras (TV devuelve el pivot cuando ya pasaron 10 barras)
# =====================
SWING_N = 10
h_idx = argrelmax(hi, order=SWING_N)[0]
l_idx = argrelmin(lo, order=SWING_N)[0]

lastHi = np.full(len(df), np.nan)
lastLo = np.full(len(df), np.nan)

for idx in h_idx:
    d = idx + SWING_N
    if d < len(df):
        lastHi[d] = hi[idx]
for idx in l_idx:
    d = idx + SWING_N
    if d < len(df):
        lastLo[d] = lo[idx]

for i in range(1, len(df)):
    if np.isnan(lastHi[i]): lastHi[i] = lastHi[i-1]
    if np.isnan(lastLo[i]): lastLo[i] = lastLo[i-1]

# =====================
# CALIDAD DE VELA
# =====================
body      = np.abs(cl - op)
lwick     = np.minimum(cl, op) - lo
uwick     = hi - np.maximum(cl, op)
atr_safe  = np.maximum(atr, 1e-8)
candleOkL = (body >= 0.4 * atr_safe) & (lwick < 1.2 * atr_safe)
candleOkS = (body >= 0.4 * atr_safe) & (uwick < 1.2 * atr_safe)

emaBull = e9 > e50
emaBear = e9 < e50

# =====================
# TRIGGER 1: PULLBACK A EMA21
# =====================
lo1 = np.roll(lo, 1)
hi1 = np.roll(hi, 1)
e211 = np.roll(e21, 1)
pbL = (emaBull & (lo <= e21*1.004) & (lo >= e21*0.996) & (cl > op) & (cl > e9) & candleOkL) | (emaBull & (lo1 <= e211*1.004) & (cl > e9) & (cl > op) & candleOkL)
pbS = (emaBear & (hi >= e21*0.996) & (hi <= e21*1.004) & (cl < op) & (cl < e9) & candleOkS) | (emaBear & (hi1 >= e211*0.996) & (cl < e9) & (cl < op) & candleOkS)

# =====================
# TRIGGER 2: VWAP RECLAIM
# =====================
cl1   = np.roll(cl, 1)
vwap1 = np.roll(vwap, 1)
vwapRecL = (cl > vwap) & (cl1 <= vwap1) & (rvol >= 2.0) & (cl > op) & candleOkL
vwapRecS = (cl < vwap) & (cl1 >= vwap1) & (rvol >= 2.0) & (cl < op) & candleOkS

# =====================
# TRIGGER 3: LIQUIDITY SWEEP
# =====================
liqBull = (~np.isnan(lastLo)) & (lo < lastLo) & (cl > lastLo) & (cl > op) & (rvol >= 1.2) & candleOkL
liqBear = (~np.isnan(lastHi)) & (hi > lastHi) & (cl < lastHi) & (cl < op) & (rvol >= 1.2) & candleOkS

# =====================
# CONDICIONES FINALES
# (sin HTF 4H para evitar error de aproximacion; no breakout/retest)
# =====================
longC  = kz & (cl > vwap) & (pbL | vwapRecL | liqBull)
shortC = kz & (cl < vwap) & (pbS | vwapRecS | liqBear)

# =====================
# BACKTEST POR COMBINACION TP/SL
# =====================
print(f"{'TP%':>5} {'SL%':>5} {'Trades':>7} {'WR%':>6} {'Avg%':>7} {'PF':>6}  WR>=55&Avg>=2?")
print("-" * 70)

results = []
for tp in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0]:
    for sl in [0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5]:
        trades = []
        in_trade = False
        entry_p  = 0.0
        direction = 0

        for i in range(500, len(df)):
            if not in_trade:
                if longC[i]:
                    entry_p = cl[i]; direction = 1; in_trade = True
                elif shortC[i]:
                    entry_p = cl[i]; direction = -1; in_trade = True
            else:
                if direction == 1:
                    pct = (cl[i] - entry_p) / entry_p * 100
                else:
                    pct = (entry_p - cl[i]) / entry_p * 100
                if pct >= tp or pct <= -sl:
                    trades.append(tp if pct >= tp else -sl)
                    in_trade = False

        if len(trades) < 30:
            continue

        wins   = [t for t in trades if t > 0]
        losses = [t for t in trades if t <= 0]
        wr     = len(wins) / len(trades) * 100
        avg    = np.mean(trades)
        pf     = sum(wins) / abs(sum(losses)) if losses else 999.0
        flag   = " *** OBJETIVO" if wr >= 55 and avg >= 2.0 else ""

        results.append({"tp":tp,"sl":sl,"trades":len(trades),"wr":round(wr,2),"avg":round(avg,3),"pf":round(pf,3)})
        print(f"{tp:>5} {sl:>5} {len(trades):>7} {wr:>6.2f} {avg:>7.3f} {pf:>6.3f}{flag}")

# =====================
# RANKING FINAL
# =====================
print("\n=== TOP 10 POR AVG (min 50 trades) ===")
good = sorted([r for r in results if r["trades"] >= 50], key=lambda x: (-x["avg"], -x["wr"]))
print(f"{'TP%':>5} {'SL%':>5} {'Trades':>7} {'WR%':>6} {'Avg%':>7} {'PF':>6}")
for r in good[:10]:
    mark = " <-- OBJETIVO" if r["wr"] >= 55 and r["avg"] >= 2.0 else ""
    print(f"{r['tp']:>5} {r['sl']:>5} {r['trades']:>7} {r['wr']:>6.2f} {r['avg']:>7.3f} {r['pf']:>6.3f}{mark}")

print("\n=== TOP 10 POR WR (min 50 trades) ===")
bywr = sorted([r for r in results if r["trades"] >= 50], key=lambda x: (-x["wr"], -x["avg"]))
print(f"{'TP%':>5} {'SL%':>5} {'Trades':>7} {'WR%':>6} {'Avg%':>7} {'PF':>6}")
for r in bywr[:10]:
    mark = " <-- OBJETIVO" if r["wr"] >= 55 and r["avg"] >= 2.0 else ""
    print(f"{r['tp']:>5} {r['sl']:>5} {r['trades']:>7} {r['wr']:>6.2f} {r['avg']:>7.3f} {r['pf']:>6.3f}{mark}")
