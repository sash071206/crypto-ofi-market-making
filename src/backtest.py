import sys
import math
import numpy as np
import pandas as pd
from load import load_day, day_bounds
from features import day_features, TICK
from trade_flow import full_days, SYMBOLS, signed_volume
from ofi import order_flow

STEP_MS = 100
RQ = 10
NOTIONAL = 1000.0
MAX_UNITS = 5
SPLIT_DATE = "2026-11-29"
FEES_BPS = [0.0, 1.0, 7.5]
DEEP = 1e18
TAU_S = 10
TUNE_DAYS = ["2026-11-26", "2026-11-27"]
KAPPAS = [0.5, 1.0, 2.0, 4.0]
WIDTHS = [0.0, 0.5]
IMB_KAPPA = 0.5
THETAS = [0.25, 0.5, 1.0, 99.0]
PRED_H = 1.0


def join_best(b, a, pos, maxpos, s, ctx):
    want_b = b if pos < maxpos else None
    want_a = a if pos > -maxpos else None
    return want_b, want_a


def make_as(kappa, width):
    def strat(b, a, pos, maxpos, s, ctx):
        st = ctx["sig"][s]
        r = (a + b) / 2 - kappa * (pos / maxpos) * st
        half = (a - b) / 2 + width * st
        want_b = min(a - 1, math.floor(r - half)) if pos < maxpos else None
        want_a = max(b + 1, math.ceil(r + half)) if pos > -maxpos else None
        return want_b, want_a
    return strat


def make_imb(kappa, width, theta):
    def strat(b, a, pos, maxpos, s, ctx):
        st = ctx["sig"][s]
        p = ctx["pred"][s]
        pb = ctx["pred_bps"][s]
        r = (a + b) / 2 + p - kappa * (pos / maxpos) * st
        half = (a - b) / 2 + width * st
        want_b = min(a - 1, math.floor(r - half)) if (pos < maxpos and pb > -theta) else None
        want_a = max(b + 1, math.ceil(r + half)) if (pos > -maxpos and pb < theta) else None
        return want_b, want_a
    return strat


def load_coefs():
    p = pd.read_csv("results/predict.csv")
    p = p[p["horizon_s"] == PRED_H].set_index("symbol")
    return {sym: [p.loc[sym, c] for c in ["b_const", "b_ofi1", "b_ofi10", "b_ti1", "b_imb"]] for sym in p.index}


def trade_slots(sym, date, start, n):
    tr = load_day(sym, date, "trades")
    df = pd.DataFrame({"s": (tr["recv_ms"].values - start) // STEP_MS, "px": np.round(tr["price"].values / TICK[sym]).astype(np.int64), "q": tr["qty"].values, "side": tr["side"].values})
    df = df[(df["s"] >= 0) & (df["s"] < n)]
    sells = df[df["side"] < 0].copy()
    sells["mn"] = sells.groupby("s")["px"].transform("min")
    sells = sells[sells["px"] == sells["mn"]].groupby("s").agg(px=("px", "first"), v=("q", "sum"))
    buys = df[df["side"] > 0].copy()
    buys["mx"] = buys.groupby("s")["px"].transform("max")
    buys = buys[buys["px"] == buys["mx"]].groupby("s").agg(px=("px", "first"), v=("q", "sum"))
    return dict(zip(sells.index, sells["px"])), dict(zip(sells.index, sells["v"])), dict(zip(buys.index, buys["px"])), dict(zip(buys.index, buys["v"]))


def place(order, want, best, best_sz, s, lat, q, side):
    if want is None:
        return None
    if order is not None and order[0] == want:
        return order
    if want == best:
        ahead = best_sz
    elif (side > 0 and want > best) or (side < 0 and want < best):
        ahead = 0.0
    else:
        ahead = DEEP
    return [want, q, ahead, s + lat]


def signal(sym, date, g, coef):
    e, ok = order_flow(g)
    dep = ((g["bid_sz_0"] + g["ask_sz_0"]) / 2).rolling(3000, min_periods=100).mean()
    sv = pd.Series(signed_volume(sym, date)["sv"].values, index=g.index)
    ofi1 = e.rolling(10).sum() / dep
    ofi10 = e.rolling(100).sum() / dep
    ti1 = sv.rolling(10).sum() / dep
    imb = g["imb"] - 0.5
    pred = coef[0] + coef[1] * ofi1 + coef[2] * ofi10 + coef[3] * ti1 + coef[4] * imb
    pred = pred.fillna(0.0)
    pred_bps = (pred * TICK[sym] / g["mid"] * 1e4).fillna(0.0)
    return pred.values.tolist(), pred_bps.values.tolist()


def backtest_day(sym, date, strategy, lat, coef=None, keep_fills=False):
    g = day_features(sym, date)
    tick = TICK[sym]
    start, _ = day_bounds(date)
    n = len(g)
    bpx = np.round(g["bid_px_0"].fillna(0).values / tick).astype(np.int64).tolist()
    apx = np.round(g["ask_px_0"].fillna(0).values / tick).astype(np.int64).tolist()
    bsz = g["bid_sz_0"].fillna(0).values.tolist()
    asz = g["ask_sz_0"].fillna(0).values.tolist()
    valid = g["valid"].values.tolist()
    midt = [(b + a) / 2 for b, a in zip(bpx, apx)]
    m = g["mid"] / tick
    sig = m.diff(10).rolling(3000, min_periods=300).std() * math.sqrt(TAU_S)
    sig = sig.fillna(sig.median()).fillna(1.0).values.tolist()
    ctx = {"sig": sig}
    if coef is not None:
        ctx["pred"], ctx["pred_bps"] = signal(sym, date, g, coef)
    first = valid.index(True)
    q = NOTIONAL / g["mid"].values[first]
    maxpos = MAX_UNITS * q
    sell_px, sell_v, buy_px, buy_v = trade_slots(sym, date, start, n)
    events = sorted(set(sell_px) | set(buy_px) | set(range(0, n, RQ)))
    pos, cash, max_abs, inv_sum, inv_n = 0.0, 0.0, 0.0, 0.0, 0
    bid, ask = None, None
    fills = []
    for s in events:
        if bid is not None and bid[3] <= s:
            f = 0.0
            mn = sell_px.get(s)
            if mn is not None:
                if mn < bid[0]:
                    f = bid[1]
                elif mn == bid[0]:
                    avail = sell_v[s] - bid[2]
                    if avail > 0:
                        f = min(bid[1], avail)
                        bid[2] = 0.0
                    else:
                        bid[2] -= sell_v[s]
            if f > 0:
                pos += f
                cash -= f * bid[0]
                fills.append((s, 1, bid[0], f))
                bid[1] -= f
                if bid[1] <= 1e-12:
                    bid = None
            if bid is not None and bpx[s] == bid[0]:
                bid[2] = min(bid[2], bsz[s])
        if ask is not None and ask[3] <= s:
            f = 0.0
            mx = buy_px.get(s)
            if mx is not None:
                if mx > ask[0]:
                    f = ask[1]
                elif mx == ask[0]:
                    avail = buy_v[s] - ask[2]
                    if avail > 0:
                        f = min(ask[1], avail)
                        ask[2] = 0.0
                    else:
                        ask[2] -= buy_v[s]
            if f > 0:
                pos -= f
                cash += f * ask[0]
                fills.append((s, -1, ask[0], f))
                ask[1] -= f
                if ask[1] <= 1e-12:
                    ask = None
            if ask is not None and apx[s] == ask[0]:
                ask[2] = min(ask[2], asz[s])
        max_abs = max(max_abs, abs(pos))
        if s % RQ == 0:
            if not valid[s]:
                bid, ask = None, None
                continue
            inv_sum += abs(pos)
            inv_n += 1
            want_b, want_a = strategy(bpx[s], apx[s], pos, maxpos, s, ctx)
            bid = place(bid, want_b, bpx[s], bsz[s], s, lat, q, 1)
            ask = place(ask, want_a, apx[s], asz[s], s, lat, q, -1)

    last = n - 1 - valid[::-1].index(True)
    usd = midt[last] * tick
    pnl = (cash + pos * midt[last]) * tick
    out = {"symbol": sym, "date": date, "fills": len(fills), "notional_usd": 0.0, "gross_pnl_usd": pnl, "end_pos_usd": pos * usd, "max_pos_usd": max_abs * usd, "avg_abs_pos_usd": inv_sum / max(inv_n, 1) * usd, "edge_bps": np.nan, "markout_1s_bps": np.nan, "markout_5s_bps": np.nan}
    if fills:
        fs = np.array(fills, dtype=float)
        si, side, px, sz = fs[:, 0].astype(int), fs[:, 1], fs[:, 2], fs[:, 3]
        mid_arr = np.array(midt)
        out["notional_usd"] = float((px * sz).sum() * tick)
        out["edge_bps"] = float((side * (mid_arr[np.maximum(si - 1, 0)] - px) / px * 1e4).mean())
        out["markout_1s_bps"] = float((side * (mid_arr[np.minimum(si + 10, n - 1)] - px) / px * 1e4).mean())
        out["markout_5s_bps"] = float((side * (mid_arr[np.minimum(si + 50, n - 1)] - px) / px * 1e4).mean())
    if keep_fills:
        out["fills_list"] = fills
    return out


def wavg(x, w):
    ok = (w > 0) & x.notna()
    return round(float(np.average(x[ok], weights=w[ok])), 3) if ok.any() else np.nan


def summarize(df, keys):
    rows = []
    for k, d in df.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        row = dict(zip(keys, k))
        gross, notional = d["gross_pnl_usd"].sum(), d["notional_usd"].sum()
        row["days"] = len(d)
        row["fills"] = int(d["fills"].sum())
        row["notional_usd"] = round(notional)
        row["gross_pnl_usd"] = round(gross, 2)
        row["pnl_bps"] = round(gross / notional * 1e4, 3) if notional > 0 else np.nan
        for fee in FEES_BPS:
            row[f"net_fee{fee}bps"] = round(gross - fee / 1e4 * notional, 2)
        row["edge_bps"] = wavg(d["edge_bps"], d["fills"])
        row["markout_1s_bps"] = wavg(d["markout_1s_bps"], d["fills"])
        row["markout_5s_bps"] = wavg(d["markout_5s_bps"], d["fills"])
        row["avg_abs_pos_usd"] = round(d["avg_abs_pos_usd"].mean())
        row["max_pos_usd"] = round(d["max_pos_usd"].max())
        sd = d["gross_pnl_usd"].std()
        row["daily_sharpe"] = round(d["gross_pnl_usd"].mean() / sd, 2) if len(d) > 1 and sd > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run(syms, days_of, strat_of, lat, extra=None, coef_of=None):
    rows = []
    for sym in syms:
        for d in days_of(sym):
            coef = coef_of(sym) if coef_of else None
            r = backtest_day(sym, d, strat_of(sym), lat, coef)
            if extra:
                r.update(extra)
            rows.append(r)
            print(sym, d, "fills", r["fills"], "gross", round(r["gross_pnl_usd"], 2), flush=True)
    return pd.DataFrame(rows)


def pick_best(path, keys):
    tune = pd.read_csv(path)
    best = tune.groupby(["symbol"] + keys)["gross_pnl_usd"].sum().reset_index()
    best = best.loc[best.groupby("symbol")["gross_pnl_usd"].idxmax()].set_index("symbol")
    print("chosen on training days:")
    print(best.to_string())
    return best


if __name__ == "__main__":
    args = sys.argv[1:]
    name = "imb" if "imb" in args else ("as" if "as" in args else "join")
    quick = "quick" in args
    lat = 2 if "stress" in args else 1
    syms = ["solusdt"] if quick else SYMBOLS
    test_days = lambda sym: [d for d in full_days(sym) if d >= SPLIT_DATE][: 1 if quick else None]
    tune_days = lambda sym: TUNE_DAYS[: 1 if quick else None]
    coefs = load_coefs() if name == "imb" else None
    coef_of = (lambda sym: coefs[sym]) if coefs else None

    if "tune" in args and name in ("as", "imb"):
        parts = []
        if name == "as":
            grid = [{"kappa": k, "width": w} for k in KAPPAS for w in WIDTHS]
        else:
            grid = [{"theta": t, "width": w} for t in THETAS for w in WIDTHS]
        for p in grid:
            print(p, flush=True)
            if name == "as":
                strat = make_as(p["kappa"], p["width"])
            else:
                strat = make_imb(IMB_KAPPA, p["width"], p["theta"])
            parts.append(run(syms, tune_days, lambda sym: strat, lat, p, coef_of))
        tune = pd.concat(parts, ignore_index=True)
        if not quick:
            tune.to_csv(f"results/{name}_tune.csv", index=False)
        keys = list(grid[0].keys())
        cols = ["symbol"] + keys + ["fills", "gross_pnl_usd", "pnl_bps", "markout_1s_bps", "avg_abs_pos_usd"]
        print(summarize(tune, ["symbol"] + keys)[cols].to_string(index=False))
        sys.exit()

    if name == "as":
        best = pick_best("results/as_tune.csv", ["kappa", "width"])
        strat_of = lambda sym: make_as(best.loc[sym, "kappa"], best.loc[sym, "width"])
    elif name == "imb":
        best = pick_best("results/imb_tune.csv", ["theta", "width"])
        strat_of = lambda sym: make_imb(IMB_KAPPA, best.loc[sym, "width"], best.loc[sym, "theta"])
    else:
        strat_of = lambda sym: join_best

    df = run(syms, test_days, strat_of, lat, None, coef_of)
    summ = summarize(df, ["symbol"])
    if not quick:
        df.to_csv(f"results/backtest_days_{name}_lat{lat}.csv", index=False)
        summ.to_csv(f"results/backtest_summary_{name}_lat{lat}.csv", index=False)
    print(summ.to_string(index=False))