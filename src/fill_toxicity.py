import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from features import day_features, TICK
from trade_flow import full_days, SYMBOLS
from backtest import backtest_day, join_best, SPLIT_DATE

BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
LABELS = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1"]

rows = []
for sym in SYMBOLS:
    for d in [x for x in full_days(sym) if x >= SPLIT_DATE]:
        out = backtest_day(sym, d, join_best, 1, keep_fills=True)
        fills = out.get("fills_list", [])
        if not fills:
            continue
        g = day_features(sym, d)
        imb = g["imb"].values
        midt = (g["mid"] / TICK[sym]).values
        n = len(g)
        fs = np.array(fills, dtype=float)
        si, side, px = fs[:, 0].astype(int), fs[:, 1], fs[:, 2]
        pre = np.maximum(si - 1, 0)
        own = np.where(side > 0, imb[pre], 1 - imb[pre])
        df = pd.DataFrame({"symbol": sym, "date": d, "own_imb": own})
        df["edge_bps"] = side * (midt[pre] - px) / px * 1e4
        df["mk1_bps"] = side * (midt[np.minimum(si + 10, n - 1)] - px) / px * 1e4
        df["mk5_bps"] = side * (midt[np.minimum(si + 50, n - 1)] - px) / px * 1e4
        rows.append(df)
        print(sym, d, "fills", len(df), flush=True)

f = pd.concat(rows, ignore_index=True)
f["bin"] = pd.cut(f["own_imb"], BINS, labels=LABELS, right=False)

tab = f.groupby(["symbol", "bin"], observed=True).agg(fills=("mk1_bps", "size"), edge_bps=("edge_bps", "mean"), mk1_bps=("mk1_bps", "mean"), mk5_bps=("mk5_bps", "mean")).reset_index()
tab["share_%"] = tab["fills"] / tab.groupby("symbol")["fills"].transform("sum") * 100
tab = tab.round(3)
tab.to_csv("results/fill_toxicity.csv", index=False)
print(tab.to_string(index=False))

print("\nIf we had skipped fills when our own queue share was below 0.2:")
for sym, d in f.groupby("symbol"):
    keep = d[d["own_imb"] >= 0.2]
    print(f"{sym}: all fills mk1 {d['mk1_bps'].mean():.3f} bps (edge {d['edge_bps'].mean():.3f}) | kept {len(keep) / len(d) * 100:.1f}% of fills, mk1 {keep['mk1_bps'].mean():.3f} bps (edge {keep['edge_bps'].mean():.3f})")

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, sym in zip(axes, SYMBOLS):
    t = tab[tab["symbol"] == sym]
    ax.bar(t["bin"].astype(str), t["mk1_bps"])
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(sym.upper())
    ax.set_xlabel("our side's queue share at fill")
axes[0].set_ylabel("1 s markout (bps)")
plt.tight_layout()
plt.savefig("paper/figures/fill_toxicity.png", dpi=150)