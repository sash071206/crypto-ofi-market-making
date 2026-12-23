import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

STRATS = {"join": "Join best", "as": "Avellaneda-Stoikov", "imb": "Signal-skewed"}
SYMS = ["btcusdt", "solusdt", "dogeusdt"]
FEES = [0.0, 1.0, 2.0, 7.5]
STRESS_DAY = "2026-12-04"


def load(name, lat):
    paths = [f"results/backtest_days_{name}_lat{lat}.csv"]
    if name == "join":
        paths.append(f"results/backtest_days_lat{lat}.csv")
    for p in paths:
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["strategy"] = name
            d["lat"] = lat
            return d
    print("missing:", name, "lat", lat)
    return None


def max_drawdown(x):
    cum = np.concatenate([[0.0], np.cumsum(x)])
    return float((cum - np.maximum.accumulate(cum)).min())


frames = []
for name in STRATS:
    for lat in (1, 2):
        d = load(name, lat)
        if d is not None:
            frames.append(d)
allf = pd.concat(frames, ignore_index=True)

rows = []
base = allf[allf["lat"] == 1]
for (name, sym), d in base.groupby(["strategy", "symbol"]):
    d = d.sort_values("date")
    x = d["gross_pnl_usd"].values
    notional = d["notional_usd"].sum()
    row = {"strategy": STRATS[name], "symbol": sym, "days": len(d)}
    row["gross_usd"] = round(x.sum())
    row["pnl_bps"] = round(x.sum() / notional * 1e4, 3) if notional > 0 else np.nan
    row["mean_day_usd"] = round(x.mean())
    row["std_day_usd"] = round(x.std(ddof=1))
    row["worst_day_usd"] = round(x.min())
    row["worst_date"] = d["date"].values[x.argmin()]
    row["best_day_usd"] = round(x.max())
    row["losing_days"] = int((x < 0).sum())
    row["max_drawdown_usd"] = round(max_drawdown(x))
    row["daily_sharpe"] = round(x.mean() / x.std(ddof=1), 2) if x.std(ddof=1) > 0 else np.nan
    if "avg_abs_pos_usd" in d and d["avg_abs_pos_usd"].notna().any():
        row["avg_abs_pos_usd"] = round(d["avg_abs_pos_usd"].mean())
    row["max_pos_usd"] = round(d["max_pos_usd"].max())
    for fee in FEES:
        row[f"net_fee{fee}bps_usd"] = round(x.sum() - fee / 1e4 * notional)
    sd = d[d["date"] == STRESS_DAY]["gross_pnl_usd"]
    row["stress_day_usd"] = round(sd.iloc[0]) if len(sd) else np.nan
    row["stress_vs_median_day"] = round(sd.iloc[0] / np.median(x), 2) if len(sd) and np.median(x) != 0 else np.nan
    rows.append(row)

risk = pd.DataFrame(rows)
risk.to_csv("results/risk_report.csv", index=False)
show = ["strategy", "symbol", "gross_usd", "pnl_bps", "mean_day_usd", "std_day_usd", "worst_day_usd", "worst_date", "losing_days", "max_drawdown_usd", "daily_sharpe", "stress_day_usd", "stress_vs_median_day"]
print("=== RISK (100 ms delay, test days, before fees) ===")
print(risk[show].to_string(index=False))
print("\n=== NET P&L AFTER FEES (USD) ===")
print(risk[["strategy", "symbol"] + [f"net_fee{f}bps_usd" for f in FEES]].to_string(index=False))

lat_rows = []
for (name, sym), d in allf.groupby(["strategy", "symbol"]):
    r = {"strategy": STRATS[name], "symbol": sym}
    for lat in (1, 2):
        e = d[d["lat"] == lat]
        if len(e):
            r[f"pnl_bps_{lat}00ms"] = round(e["gross_pnl_usd"].sum() / e["notional_usd"].sum() * 1e4, 3)
            r[f"gross_usd_{lat}00ms"] = round(e["gross_pnl_usd"].sum())
    if "gross_usd_100ms" in r and "gross_usd_200ms" in r:
        r["change_%"] = round((r["gross_usd_200ms"] / r["gross_usd_100ms"] - 1) * 100, 1)
    lat_rows.append(r)
lat_df = pd.DataFrame(lat_rows)
lat_df.to_csv("results/latency_stress.csv", index=False)
print("\n=== LATENCY STRESS: 100 ms vs 200 ms ===")
print(lat_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, sym in zip(axes, SYMS):
    for name, label in STRATS.items():
        d = base[(base["strategy"] == name) & (base["symbol"] == sym)].sort_values("date")
        if len(d):
            ax.plot(pd.to_datetime(d["date"]), d["gross_pnl_usd"].cumsum() / 1000, marker="o", label=label)
    ax.axvline(pd.to_datetime(STRESS_DAY), color="grey", lw=0.8, ls="--")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(sym.upper())
    ax.set_ylabel("cumulative gross P&L ($k)")
    ax.tick_params(axis="x", rotation=45)
axes[0].legend()
plt.tight_layout()
plt.savefig("paper/figures/cum_pnl.png", dpi=150)