import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from features import day_features, TICK
from trade_flow import signed_volume, full_days, SYMBOLS
from ofi import order_flow

H_SLOTS = [5, 10, 20, 50, 100, 300, 600]
SAMPLE = 10
SPLIT_DATE = "2026-11-29"
FEATS = ["ofi1", "ofi10", "ti1", "imb"]


def day_samples(sym, date):
    g = day_features(sym, date)
    sv = pd.Series(signed_volume(sym, date)["sv"].values, index=g.index)
    e, ok = order_flow(g)
    dep = ((g["bid_sz_0"] + g["ask_sz_0"]) / 2).rolling(3000, min_periods=100).mean()
    d = pd.DataFrame(index=g.index)
    d["ofi1"] = e.rolling(10).sum() / dep
    d["ofi10"] = e.rolling(100).sum() / dep
    d["ti1"] = sv.rolling(10).sum() / dep
    d["imb"] = g["imb"] - 0.5
    d["mid"] = g["mid"]
    d["ok"] = ok.astype(float).rolling(100).min() == 1
    for h in H_SLOTS:
        fut_ok = g["valid"].shift(-h, fill_value=False)
        d[f"y{h}"] = ((g["mid"].shift(-h) - g["mid"]) / TICK[sym]).where(fut_ok)
    d = d.iloc[::SAMPLE]
    d = d[d["ok"]].dropna(subset=FEATS)
    d["date"] = date
    return d


def fit(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def predict(coef, X):
    return coef[0] + X @ coef[1:]


def auc(y, s):
    r = pd.Series(s).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


if __name__ == "__main__":
    rows = []
    for sym in SYMBOLS:
        parts = []
        for date in full_days(sym):
            parts.append(day_samples(sym, date))
            print(sym, date, "done", flush=True)
        d = pd.concat(parts, ignore_index=True)
        train = d[d["date"] < SPLIT_DATE]
        test = d[d["date"] >= SPLIT_DATE]
        for h in H_SLOTS:
            y = f"y{h}"
            tr = train.dropna(subset=[y])
            te = test.dropna(subset=[y])
            yt = te[y].values
            sst = ((yt - yt.mean()) ** 2).sum()
            c_imb = fit(tr[["imb"]].values, tr[y].values)
            c_ofi = fit(tr[["ofi1", "ofi10"]].values, tr[y].values)
            c_all = fit(tr[FEATS].values, tr[y].values)
            p_imb = predict(c_imb, te[["imb"]].values)
            p_ofi = predict(c_ofi, te[["ofi1", "ofi10"]].values)
            p_all = predict(c_all, te[FEATS].values)
            mv = yt != 0
            up = yt[mv] > 0
            top = np.abs(p_all) >= np.quantile(np.abs(p_all), 0.9)
            move_bps = yt * TICK[sym] / te["mid"].values * 1e4
            edge_bps = (np.sign(p_all[top]) * move_bps[top]).mean()
            hit = (np.sign(p_all[top & mv]) == np.sign(yt[top & mv])).mean() * 100
            row = {"symbol": sym, "horizon_s": h / 10, "n_test": len(te)}
            row["R2_imb_%"] = round((1 - ((yt - p_imb) ** 2).sum() / sst) * 100, 2)
            row["R2_ofi_%"] = round((1 - ((yt - p_ofi) ** 2).sum() / sst) * 100, 2)
            row["R2_all_%"] = round((1 - ((yt - p_all) ** 2).sum() / sst) * 100, 2)
            row["AUC_imb"] = round(auc(up, te["imb"].values[mv]), 3)
            row["AUC_all"] = round(auc(up, p_all[mv]), 3)
            row["top10_hit_%"] = round(hit, 1)
            row["top10_edge_bps"] = round(edge_bps, 3)
            for name, b in zip(["const"] + FEATS, c_all):
                row[f"b_{name}"] = b
            rows.append(row)

    res = pd.DataFrame(rows)
    res.to_csv("results/predict.csv", index=False)
    show = ["symbol", "horizon_s", "R2_imb_%", "R2_ofi_%", "R2_all_%", "AUC_imb", "AUC_all", "top10_hit_%", "top10_edge_bps"]
    print(res[show].to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for sym in SYMBOLS:
        r = res[res["symbol"] == sym]
        axes[0].plot(r["horizon_s"], r["R2_all_%"], marker="o", label=sym.upper())
        axes[1].plot(r["horizon_s"], r["AUC_all"], marker="o", label=sym.upper())
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("prediction horizon (s)")
        ax.legend()
    axes[0].set_ylabel("out-of-sample R2 (%)")
    axes[1].set_ylabel("out-of-sample AUC (direction)")
    axes[1].axhline(0.5, color="grey", lw=0.8)
    plt.tight_layout()
    plt.savefig("paper/figures/predict_decay.png", dpi=150)