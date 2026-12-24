import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SYMS = ["btcusdt", "solusdt", "dogeusdt"]

# ---- Figure 3: typical hour using medians across days ----
dh = pd.read_csv("results/day_hour.csv")
fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
for sym in SYMS:
    d = dh[dh["symbol"] == sym]
    med = d.groupby("hour")[["spread_bps", "vol_bps", "usd"]].median()
    for ax, col in zip(axes, ["spread_bps", "vol_bps", "usd"]):
        ax.plot(med.index, med[col] / med[col].mean(), marker="o", label=sym.upper())
axes[0].set_ylabel("spread (/ daily avg)")
axes[1].set_ylabel("1 s volatility (/ daily avg)")
axes[2].set_ylabel("USD volume (/ daily avg)")
axes[2].set_xlabel("hour of day (UTC), median across 32 days")
axes[0].legend()
for ax in axes:
    ax.axhline(1, color="grey", lw=0.8)
plt.tight_layout()
plt.savefig("paper/figures/typical_hour.png", dpi=150)
plt.close()

# ---- SOL depth vs beta, coloured by date ----
ow = pd.read_csv("results/ofi_windows.csv")
s = ow[(ow["symbol"] == "solusdt") & (ow["scale"] == "10s") & (ow["beta"] > 0) & (ow["depth"] > 0)].copy()
s["day"] = (pd.to_datetime(s["date"]) - pd.to_datetime(s["date"]).min()).dt.days
fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(np.log(s["depth"]), np.log(s["beta"]), c=s["day"], cmap="viridis", s=6)
cb = plt.colorbar(sc, ax=ax)
cb.set_label("days since 7 Nov 2026")
ax.set_xlabel("log depth (avg best-level size)")
ax.set_ylabel("log beta")
ax.set_title("SOLUSDT, 10 s windows coloured by date")
plt.tight_layout()
plt.savefig("paper/figures/sol_depth_by_date.png", dpi=150)
plt.close()
mid_date = sorted(s["date"].unique())[len(s["date"].unique()) // 2]
for name, part in [("first half", s[s["date"] < mid_date]), ("second half", s[s["date"] >= mid_date])]:
    slope, icpt = np.polyfit(np.log(part["depth"]), np.log(part["beta"]), 1)
    r2 = np.corrcoef(np.log(part["depth"]), np.log(part["beta"]))[0, 1] ** 2
    print(f"SOL {name}: lambda {-slope:.2f}, R2 {r2 * 100:.1f}%, mean log depth {np.log(part['depth']).mean():.2f}")

# ---- Figure 5: predictability decay with imbalance-only AUC ----
pr = pd.read_csv("results/predict.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for sym in SYMS:
    r = pr[pr["symbol"] == sym]
    axes[0].plot(r["horizon_s"], r["R2_all_%"], marker="o", label=sym.upper())
    axes[1].plot(r["horizon_s"], r["AUC_imb"], marker="o", label=sym.upper())
for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("prediction horizon (s)")
    ax.legend()
axes[0].set_ylabel("out-of-sample R2, all signals (%)")
axes[1].set_ylabel("out-of-sample AUC, imbalance only")
axes[1].axhline(0.5, color="grey", lw=0.8)
plt.tight_layout()
plt.savefig("paper/figures/predict_decay.png", dpi=150)
plt.close()

# ---- Figure 6: fill toxicity with share of fills on each bar ----
ft = pd.read_csv("results/fill_toxicity.csv")
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, sym in zip(axes, SYMS):
    t = ft[ft["symbol"] == sym]
    bars = ax.bar(t["bin"].astype(str), t["mk1_bps"])
    for b, share in zip(bars, t["share_%"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() - 0.08, f"{share:.0f}%", ha="center", va="top", fontsize=9)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(sym.upper())
    ax.set_ylim(-2.3, 0.05)
    ax.set_xlabel("our side's queue share at fill")
axes[0].set_ylabel("1 s markout (bps); label = share of fills")
plt.tight_layout()
plt.savefig("paper/figures/fill_toxicity.png", dpi=150)
plt.close()
print("figures saved")