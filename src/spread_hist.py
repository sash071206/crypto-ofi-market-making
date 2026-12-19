from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from load import list_days
from features import day_features, TICK

SYMBOLS = ["btcusdt", "solusdt", "dogeusdt"]
FIG = Path("paper/figures")
RES = Path("results")


def full_days(sym):
    return [d for d in list_days(sym) if "2026-11-06" < d < "2026-12-09"]


def spread_stats(sym):
    counts = None
    spread_bps, tick_bps = [], []
    for date in full_days(sym):
        f = day_features(sym, date)
        f = f[f["valid"]]
        c = f["spread_ticks"].clip(upper=10).value_counts()
        counts = c if counts is None else counts.add(c, fill_value=0)
        spread_bps.append(f["spread_bps"].mean())
        tick_bps.append((TICK[sym] / f["mid"]).mean() * 1e4)
        print(sym, date, flush=True)
    share = (counts / counts.sum() * 100).sort_index()
    summary = {
        "symbol": sym,
        "pct_time_1_tick": round(share.get(1.0, 0), 2),
        "mean_spread_bps": round(sum(spread_bps) / len(spread_bps), 3),
        "tick_bps": round(sum(tick_bps) / len(tick_bps), 4),
    }
    return share, summary


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    summaries = []
    for ax, sym in zip(axes, SYMBOLS):
        share, summary = spread_stats(sym)
        summaries.append(summary)
        ax.bar(share.index.astype(int), share.values)
        ax.set_title(sym.upper())
        ax.set_xlabel("spread (ticks, 10 = 10+)")
        ax.set_yscale("log")
        ax.set_xticks(range(1, 11))
    axes[0].set_ylabel("% of time")
    fig.tight_layout()
    fig.savefig(FIG / "spread_histogram.png", dpi=150)

    table = pd.DataFrame(summaries)
    table.to_csv(RES / "spread_summary.csv", index=False)
    print()
    print(table.to_string(index=False))