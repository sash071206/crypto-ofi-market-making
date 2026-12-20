import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from load import day_bounds
from features import day_features, TICK
from trade_flow import signed_volume, full_days, SYMBOLS

STEP_MS = 100
WINDOW_MS = 30 * 60 * 1000
SCALES = {"10s": 100, "1s": 10}
EXAMPLE_DAY = "2026-11-25"
EXAMPLE_WIN = 24


def order_flow(g):
    bp, bq, ap, aq = g["bid_px_0"], g["bid_sz_0"], g["ask_px_0"], g["ask_sz_0"]
    bp0, bq0, ap0, aq0 = bp.shift(1), bq.shift(1), ap.shift(1), aq.shift(1)
    e = bq * (bp >= bp0) - bq0 * (bp <= bp0) - aq * (ap <= ap0) + aq0 * (ap >= ap0)
    ok = g["valid"] & g["valid"].shift(1, fill_value=False)
    return e.where(ok, 0.0), ok


def intervals(g, e, ok, sv, start, slots, tick):
    k = (g.index.values - start) // (slots * STEP_MS)
    dep = ((g["bid_sz_0"] + g["ask_sz_0"]) / 2).where(g["valid"])
    d = pd.DataFrame({"k": k, "e": e.values, "ok": ok.values, "sv": sv.values, "mid": g["mid"].values, "dep": dep.values})
    grp = d.groupby("k")
    iv = pd.DataFrame({"ofi": grp["e"].sum(), "ti": grp["sv"].sum(), "mid": grp["mid"].last(), "ok": grp["ok"].all(), "dep": grp["dep"].mean()})
    iv["dp"] = iv["mid"].diff() / tick
    iv["win"] = (iv.index * slots * STEP_MS) // WINDOW_MS
    return iv[iv["ok"] & iv["dp"].notna()]


def window_fits(iv):
    rows = []
    for w, d in iv.groupby("win"):
        n = len(d)
        if n < 30:
            continue
        x = d["ofi"].values - d["ofi"].mean()
        z = d["ti"].values - d["ti"].mean()
        y = d["dp"].values - d["dp"].mean()
        sxx, szz, syy = x @ x, z @ z, y @ y
        sxy, szy, sxz = x @ y, z @ y, x @ z
        if sxx == 0 or syy == 0:
            continue
        beta = sxy / sxx
        s2 = (syy - beta * sxy) / (n - 2)
        t_beta = beta / np.sqrt(s2 / sxx) if s2 > 0 else np.nan
        r2_ofi = sxy ** 2 / (sxx * syy)
        r2_ti = szy ** 2 / (szz * syy) if szz > 0 else np.nan
        det = sxx * szz - sxz ** 2
        r2_both = np.nan
        if det > 0:
            b1 = (szz * sxy - sxz * szy) / det
            b2 = (sxx * szy - sxz * sxy) / det
            r2_both = (b1 * sxy + b2 * szy) / syy
        rows.append({"win": w, "n": n, "beta": beta, "t_beta": t_beta, "r2_ofi": r2_ofi, "r2_ti": r2_ti, "r2_both": r2_both, "depth": d["dep"].mean()})
    return rows


if __name__ == "__main__":
    all_rows = []
    examples = {}
    for sym in SYMBOLS:
        for date in full_days(sym):
            g = day_features(sym, date)
            sv = signed_volume(sym, date)["sv"]
            start, _ = day_bounds(date)
            e, ok = order_flow(g)
            for name, slots in SCALES.items():
                iv = intervals(g, e, ok, sv, start, slots, TICK[sym])
                for r in window_fits(iv):
                    r.update(symbol=sym, date=date, scale=name)
                    all_rows.append(r)
                if name == "10s" and date == EXAMPLE_DAY:
                    examples[sym] = iv[iv["win"] == EXAMPLE_WIN]
            print(sym, date, "done", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv("results/ofi_windows.csv", index=False)

    summ = []
    for (sym, scale), d in df.groupby(["symbol", "scale"]):
        pos = d[(d["beta"] > 0) & (d["depth"] > 0)]
        lx, ly = np.log(pos["depth"]), np.log(pos["beta"])
        slope, icpt = np.polyfit(lx, ly, 1)
        r2_dep = np.corrcoef(lx, ly)[0, 1] ** 2
        summ.append({"symbol": sym, "scale": scale, "windows": len(d), "R2_ofi_%": round(d["r2_ofi"].mean() * 100, 1), "R2_ti_%": round(d["r2_ti"].mean() * 100, 1), "R2_both_%": round(d["r2_both"].mean() * 100, 1), "beta_sig_%": round((d["t_beta"].abs() > 1.96).mean() * 100, 1), "lambda": round(-slope, 2), "c": round(np.exp(icpt), 3), "R2_depth_%": round(r2_dep * 100, 1)})
    summ = pd.DataFrame(summ)
    summ.to_csv("results/ofi_summary.csv", index=False)
    print(summ.to_string(index=False))

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, sym in enumerate(SYMBOLS):
        ex = examples.get(sym)
        ax = axes[0, i]
        if ex is not None and len(ex) > 2:
            ax.scatter(ex["ofi"], ex["dp"], s=8)
            b, a = np.polyfit(ex["ofi"], ex["dp"], 1)
            xs = np.linspace(ex["ofi"].min(), ex["ofi"].max(), 50)
            ax.plot(xs, a + b * xs, color="tab:orange")
        ax.set_title(f"{sym.upper()}  {EXAMPLE_DAY} 12:00-12:30 UTC, 10 s")
        ax.set_xlabel("OFI (coins)")
        ax.set_ylabel("mid change (ticks)")
        d = df[(df["symbol"] == sym) & (df["scale"] == "10s") & (df["beta"] > 0)]
        ax = axes[1, i]
        ax.scatter(np.log(d["depth"]), np.log(d["beta"]), s=4)
        ax.set_xlabel("log depth (avg best-level size)")
        ax.set_ylabel("log beta")
    plt.tight_layout()
    plt.savefig("paper/figures/ofi_scatter_depth.png", dpi=150)