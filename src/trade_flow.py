import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from load import load_day, day_bounds, list_days
from features import day_features, TICK

STEP_MS = 100
SEC_MS = 1000
HOUR_MS = 3_600_000
SYMBOLS = ["btcusdt", "solusdt", "dogeusdt"]


def full_days(sym):
    return [d for d in list_days(sym) if "2026-11-06" < d < "2026-12-09"]


def signed_volume(sym, date):
    tr = load_day(sym, date, "trades")
    start, end = day_bounds(date)
    tr["slot"] = (tr["recv_ms"] // STEP_MS) * STEP_MS
    tr["sv"] = tr["side"] * tr["qty"]
    tr["usd"] = tr["price"] * tr["qty"]
    g = tr.groupby("slot")[["sv", "usd"]].sum()
    return g.reindex(np.arange(start, end, STEP_MS), fill_value=0)


def day_stats(sym, date):
    g = day_features(sym, date).join(signed_volume(sym, date))
    start, _ = day_bounds(date)
    t = g.index.values

    # ---- typical hour ----
    ok = g["valid"]
    ret = g["mid"].diff(10) / g["mid"] * 1e4
    ok_ret = ok & ok.shift(10, fill_value=False)
    h = pd.DataFrame(index=g.index)
    h["hour"] = (t - start) // HOUR_MS
    h["spread"] = g["spread_bps"].where(ok)
    h["ret2"] = (ret ** 2).where(ok_ret)
    h["usd"] = g["usd"]
    grp = h.groupby("hour")
    prof = pd.DataFrame()
    prof["spread_sum"] = grp["spread"].sum()
    prof["spread_n"] = grp["spread"].count()
    prof["ret2_sum"] = grp["ret2"].sum()
    prof["ret2_n"] = grp["ret2"].count()
    prof["usd"] = grp["usd"].sum()

    # ---- 1-second flow vs price move ----
    sec = (t - start) // SEC_MS
    sv1 = g["sv"].groupby(sec).sum()
    mid1 = g["mid"].groupby(sec).last()
    ok1 = g["valid"].groupby(sec).all()
    dmid = mid1.diff() / TICK[sym]
    keep = ok1 & ok1.shift(1, fill_value=False)
    x = sv1[keep].values
    y = dmid[keep].values
    corr = np.array([len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()])
    return prof, corr


if __name__ == "__main__":
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    rows = []
    corr_rows = []
    for sym in SYMBOLS:
        days = full_days(sym)
        prof_total = None
        c_total = np.zeros(6)
        for d in days:
            prof, c = day_stats(sym, d)
            if prof_total is None:
                prof_total = prof
            else:
                prof_total = prof_total.add(prof, fill_value=0)
            c_total += c
            print(sym, d, "done", flush=True)

        spread = prof_total["spread_sum"] / prof_total["spread_n"]
        vol = np.sqrt(prof_total["ret2_sum"] / prof_total["ret2_n"])
        usd = prof_total["usd"] / len(days)

        axes[0].plot(spread.index, spread / spread.mean(), marker="o", label=sym.upper())
        axes[1].plot(vol.index, vol / vol.mean(), marker="o", label=sym.upper())
        axes[2].plot(usd.index, usd / usd.mean(), marker="o", label=sym.upper())

        for hr in spread.index:
            rows.append({"symbol": sym, "hour_utc": hr, "spread_bps": spread[hr], "vol_1s_bps": vol[hr], "usd_per_hour": usd[hr]})

        n, sx, sy, sxx, syy, sxy = c_total
        r = (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))
        corr_rows.append({"symbol": sym, "seconds": int(n), "corr_flow_vs_move": round(r, 3)})

    axes[0].set_ylabel("spread (/ daily avg)")
    axes[1].set_ylabel("1 s volatility (/ daily avg)")
    axes[2].set_ylabel("USD volume (/ daily avg)")
    axes[2].set_xlabel("hour of day (UTC)")
    axes[0].legend()
    for ax in axes:
        ax.axhline(1, color="grey", lw=0.8)
    plt.tight_layout()
    plt.savefig("paper/figures/typical_hour.png", dpi=150)

    pd.DataFrame(rows).to_csv("results/typical_hour.csv", index=False)
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv("results/flow_corr.csv", index=False)
    print(corr_df.to_string(index=False))