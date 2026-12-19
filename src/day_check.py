import numpy as np
import pandas as pd
from trade_flow import day_stats, full_days, SYMBOLS

SLOTS_PER_HOUR = 36000

rows = []
for sym in SYMBOLS:
    for d in full_days(sym):
        prof, _ = day_stats(sym, d)
        for hr in prof.index:
            p = prof.loc[hr]
            spread = p["spread_sum"] / p["spread_n"] if p["spread_n"] > 0 else np.nan
            vol = np.sqrt(p["ret2_sum"] / p["ret2_n"]) if p["ret2_n"] > 0 else np.nan
            rows.append({"symbol": sym, "date": d, "hour": hr, "spread_bps": spread, "valid_pct": p["spread_n"] / SLOTS_PER_HOUR * 100, "vol_bps": vol, "usd": p["usd"]})
        print(sym, d, "done", flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/day_hour.csv", index=False)

print("\n=== CHECK A: BTC spread at 22 and 23 UTC, worst 5 days ===")
btc = df[df["symbol"] == "btcusdt"]
normal = btc[btc["hour"] < 21]["spread_bps"].median()
print("normal BTC spread (median, hours 0-20):", round(normal, 4), "bps")
for hr in (22, 23):
    h = btc[btc["hour"] == hr].sort_values("spread_bps", ascending=False)
    print(f"\nhour {hr}:")
    print(h[["date", "spread_bps", "valid_pct"]].head(5).to_string(index=False))
    print("median over all days:", round(h["spread_bps"].median(), 4))

print("\n=== CHECK B: hour 11 vs hours 10 and 12 ===")
for sym in SYMBOLS:
    s = df[df["symbol"] == sym].pivot(index="date", columns="hour", values=["vol_bps", "usd", "valid_pct"])
    vol_ratio = s["vol_bps"][11] / ((s["vol_bps"][10] + s["vol_bps"][12]) / 2)
    usd_ratio = s["usd"][11] / ((s["usd"][10] + s["usd"][12]) / 2)
    print(f"\n{sym}: median vol ratio {vol_ratio.median():.2f}, median volume ratio {usd_ratio.median():.2f}, days with volume ratio < 0.8: {(usd_ratio < 0.8).sum()} of {len(usd_ratio)}")
    print("  valid_pct at hour 11: min", round(s["valid_pct"][11].min(), 1), " median", round(s["valid_pct"][11].median(), 1))
    print("  weekday of the 5 lowest-volume days at hour 11:", [pd.Timestamp(x).day_name()[:3] for x in usd_ratio.sort_values().index[:5]])