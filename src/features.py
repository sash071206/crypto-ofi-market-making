import numpy as np
import pandas as pd
from load import load_day, day_bounds

TICK = {"btcusdt": 0.01, "solusdt": 0.01, "dogeusdt": 0.00001}
STEP_MS = 100        # grid spacing
MAX_AGE_MS = 5000    # older book than this = real gap -> invalid


def to_grid(d, date):
    """One row every 100 ms, holding the last snapshot received so far."""
    start, end = day_bounds(date)
    slot = (d["recv_ms"] // STEP_MS) * STEP_MS
    g = d.assign(slot=slot).groupby("slot").last()
    g = g.reindex(np.arange(start, end, STEP_MS)).ffill()
    g.index.name = "t"
    g["age_ms"] = g.index - g["recv_ms"]
    g["valid"] = g["age_ms"].le(MAX_AGE_MS)
    return g


def add_features(g, tick):
    bid, ask = g["bid_px_0"], g["ask_px_0"]
    qb, qa = g["bid_sz_0"], g["ask_sz_0"]
    g["mid"] = (bid + ask) / 2
    g["spread_ticks"] = ((ask - bid) / tick).round()
    g["spread_bps"] = (ask - bid) / g["mid"] * 1e4
    g["imb"] = qb / (qb + qa)
    g["wmid"] = g["imb"] * ask + (1 - g["imb"]) * bid
    for s in ("bid", "ask"):
        g[f"{s}_depth1"] = g[f"{s}_sz_0"]
        g[f"{s}_depth5"] = g[[f"{s}_sz_{i}" for i in range(5)]].sum(axis=1)
    return g


def day_features(sym, date):
    d = load_day(sym, date, "depth")
    return add_features(to_grid(d, date), TICK[sym])


if __name__ == "__main__":
    f = day_features("solusdt", "2026-11-25")
    print("rows:", len(f), " valid:", f"{f['valid'].mean():.2%}")
    print("\nspread in ticks (% of time):")
    print((f["spread_ticks"].value_counts(normalize=True).head(5) * 100).round(2))
    print("\naverage spread (bps):", round(f["spread_bps"].mean(), 2))
    print("average imbalance:", round(f["imb"].mean(), 3))
    print(f[["mid", "wmid", "spread_ticks", "imb", "bid_depth5", "ask_depth5"]].head())