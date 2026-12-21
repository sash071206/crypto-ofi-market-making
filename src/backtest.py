import sys
import numpy as np
import pandas as pd
from load import load_day, day_bounds
from features import day_features, TICK
from trade_flow import full_days, SYMBOLS

STEP_MS = 100
RQ = 10
NOTIONAL = 1000.0
MAX_UNITS = 5
SPLIT_DATE = "2026-11-29"
FEES_BPS = [0.0, 1.0, 7.5]
DEEP = 1e18


def join_best(bid_t, ask_t, pos, maxpos):
    want_b = bid_t if pos < maxpos else None
    want_a = ask_t if pos > -maxpos else None
    return want_b, want_a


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


def backtest_day(sym, date, strategy, lat):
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
    first = valid.index(True)
    q = NOTIONAL / g["mid"].values[first]
    maxpos = MAX_UNITS * q
    sell_px, sell_v, buy_px, buy_v = trade_slots(sym, date, start, n)
    events = sorted(set(sell_px) | set(buy_px) | set(range(0, n, RQ)))
    pos, cash, max_abs = 0.0, 0.0, 0.0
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
            want_b, want_a = strategy(bpx[s], apx[s], pos, maxpos)
            bid = place(bid, want_b, bpx[s], bsz[s], s, lat, q, 1)
            ask = place(ask, want_a, apx[s], asz[s], s, lat, q, -1)

    last = n - 1 - valid[::-1].index(True)
    pnl = (cash + pos * midt[last]) * tick
    out = {"symbol": sym, "date": date, "fills": len(fills), "notional_usd": 0.0, "gross_pnl_usd": pnl, "end_pos_usd": pos * midt[last] * tick, "max_pos_usd": max_abs * midt[last] * tick, "edge_bps": np.nan, "markout_1s_bps": np.nan, "markout_5s_bps": np.nan}
    if fills:
        fs = np.array(fills, dtype=float)
        si, side, px, sz = fs[:, 0].astype(int), fs[:, 1], fs[:, 2], fs[:, 3]
        mid_arr = np.array(midt)
        out["notional_usd"] = float((px * sz).sum() * tick)
        out["edge_bps"] = float((side * (mid_arr[np.maximum(si - 1, 0)] - px) / px * 1e4).mean())
        out["markout_1s_bps"] = float((side * (mid_arr[np.minimum(si + 10, n - 1)] - px) / px * 1e4).mean())
        out["markout_5s_bps"] = float((side * (mid_arr[np.minimum(si + 50, n - 1)] - px) / px * 1e4).mean())
    return out


if __name__ == "__main__":
    quick = "quick" in sys.argv
    lat = 2 if "stress" in sys.argv else 1
    syms = ["solusdt"] if quick else SYMBOLS
    rows = []
    for sym in syms:
        days = [d for d in full_days(sym) if d >= SPLIT_DATE]
        if quick:
            days = days[:1]
        for d in days:
            r = backtest_day(sym, d, join_best, lat)
            rows.append(r)
            print(sym, d, "fills", r["fills"], "gross", round(r["gross_pnl_usd"], 2), flush=True)

    df = pd.DataFrame(rows)
    if not quick:
        df.to_csv(f"results/backtest_days_lat{lat}.csv", index=False)
    summ = []
    for sym, d in df.groupby("symbol"):
        w = d["fills"]
        row = {"symbol": sym, "days": len(d), "fills": int(w.sum()), "notional_usd": round(d["notional_usd"].sum()), "gross_pnl_usd": round(d["gross_pnl_usd"].sum(), 2)}
        for fee in FEES_BPS:
            row[f"net_fee{fee}bps"] = round(d["gross_pnl_usd"].sum() - fee / 1e4 * d["notional_usd"].sum(), 2)
        row["edge_bps"] = round(np.average(d["edge_bps"], weights=w), 3)
        row["markout_1s_bps"] = round(np.average(d["markout_1s_bps"], weights=w), 3)
        row["markout_5s_bps"] = round(np.average(d["markout_5s_bps"], weights=w), 3)
        row["max_pos_usd"] = round(d["max_pos_usd"].max())
        summ.append(row)
    summ = pd.DataFrame(summ)
    if not quick:
        summ.to_csv(f"results/backtest_summary_lat{lat}.csv", index=False)
    print(summ.to_string(index=False))