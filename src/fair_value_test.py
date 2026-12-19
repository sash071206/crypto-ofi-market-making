from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from features import day_features, TICK
from spread_hist import full_days, SYMBOLS

HORIZONS = {"1s": 10, "5s": 50, "30s": 300}   # in 100 ms steps
CURVE_H = 50                                   # 5 s, for the chart
BINS = np.linspace(0, 1, 11)                   # 10 imbalance buckets
FIG = Path("paper/figures")
RES = Path("results")


def day_stats(sym, date):
    f = day_features(sym, date)
    tick = TICK[sym]

    rows = []
    for name, h in HORIZONS.items():
        future = f["mid"].shift(-h)
        ok = f["valid"] & f["valid"].shift(-h, fill_value=False)
        err_mid = ((future - f["mid"]) / tick)[ok]
        err_wmid = ((future - f["wmid"]) / tick)[ok]
        rows.append({"horizon": name, "n": int(ok.sum()),
                     "sse_mid": (err_mid ** 2).sum(),
                     "sse_wmid": (err_wmid ** 2).sum()})

    ok = (f["valid"] & f["valid"].shift(-CURVE_H, fill_value=False)
          & (f["spread_ticks"] == 1))
    d = pd.DataFrame({
        "bucket": pd.cut(f["imb"], BINS, include_lowest=True),
        "dmid": (f["mid"].shift(-CURVE_H) - f["mid"]) / tick,
        "wadj": (f["wmid"] - f["mid"]) / tick,
    })[ok]
    curve = d.groupby("bucket", observed=False).agg(
        sum_d=("dmid", "sum"), sum_w=("wadj", "sum"), n=("dmid", "count"))
    return pd.DataFrame(rows), curve


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    results = []

    for ax, sym in zip(axes, SYMBOLS):
        totals, curve_total = None, None
        for date in full_days(sym):
            t, c = day_stats(sym, date)
            totals = t if totals is None else totals.assign(
                n=totals["n"] + t["n"],
                sse_mid=totals["sse_mid"] + t["sse_mid"],
                sse_wmid=totals["sse_wmid"] + t["sse_wmid"])
            curve_total = c if curve_total is None else curve_total + c
            print(sym, date, flush=True)

        totals["improvement_pct"] = (1 - totals["sse_wmid"] / totals["sse_mid"]) * 100
        totals["symbol"] = sym
        results.append(totals)

        x = (BINS[:-1] + BINS[1:]) / 2
        ax.plot(x, curve_total["sum_d"] / curve_total["n"], "o", label="actual 5 s mid move")
        ax.plot(x, curve_total["sum_w"] / curve_total["n"], "-", label="weighted mid predicts")
        ax.axhline(0, color="grey", lw=0.8, label="mid predicts (no move)")
        ax.set_title(sym.upper())
        ax.set_xlabel("imbalance  Qb / (Qb + Qa)")
    axes[0].set_ylabel("ticks")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "wmid_vs_mid.png", dpi=150)

    table = pd.concat(results)[["symbol", "horizon", "n", "improvement_pct"]]
    table.to_csv(RES / "fair_value_test.csv", index=False)
    print()
    print(table.round(2).to_string(index=False))