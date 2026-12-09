import pandas as pd
from load import load_day

TICK = 0.01   # SOLUSDT tick size


def bad_rows(df, tick):
    bid = df["bid_px_0"]
    ask = df["ask_px_0"]
    result = {
        "rows": len(df),
        "empty_side": int((bid.isna() | ask.isna()).sum()),
        "crossed": int((bid > ask).sum()),
        "locked": int((bid == ask).sum()),
    }
    ticks = df[["bid_px_0", "ask_px_0"]] / tick
    off = (ticks - ticks.round()).abs() > 1e-6
    result["off_tick"] = int(off.any(axis=1).sum())
    step = df["last_update_id"].diff()
    result["repeated"] = int((step == 0).sum())
    result["backwards"] = int((step < 0).sum())
    return result


def gaps(df, min_gap_ms=1000):
    dt = df["recv_ms"].diff()

    print("time between snapshots (ms):")
    print(dt.describe(percentiles=[0.5, 0.9, 0.99, 0.999]).round(1))

    bins = [-1, 150, 250, 350, 1000, float("inf")]
    labels = ["0-150 ms", "150-250 ms", "250-350 ms", "0.35-1 s", "over 1 s"]
    share = pd.cut(dt, bins=bins, labels=labels).value_counts(normalize=True)
    print("\nshare of intervals (%):")
    print((share.sort_index() * 100).round(2))

    big = df.index[dt > min_gap_ms]
    print(f"\ngaps longer than {min_gap_ms / 1000:.0f} s: {len(big)}")
    for i in big[:20]:
        start = pd.to_datetime(df.loc[i - 1, "recv_ms"], unit="ms")
        print(f"  {start}   {dt[i] / 1000:.1f} s")


def latency(tr):
    net = tr["recv_ms"] - tr["event_ms"]      # Binance -> your server
    inside = tr["event_ms"] - tr["trade_ms"]  # trade happens -> Binance sends it

    print("network delay, recv - event (ms):")
    print(net.describe(percentiles=[0.5, 0.9, 0.99, 0.999]).round(1))
    print("negative values:", int((net < 0).sum()))

    print("\nBinance delay, event - trade (ms):")
    print(inside.describe(percentiles=[0.5, 0.9, 0.99, 0.999]).round(1))

    print("\n5 worst network delays:")
    worst = tr.loc[net.nlargest(5).index]
    for i, row in worst.iterrows():
        when = pd.to_datetime(row["recv_ms"], unit="ms")
        print(f"  {when}   {net[i]:.0f} ms")


if __name__ == "__main__":
    df = load_day("solusdt", "2026-11-25", "depth")
    for name, count in bad_rows(df, TICK).items():
        print(f"{name:12s} {count:>10,}")
    print()
    gaps(df)

    tr = load_day("solusdt", "2026-11-25", "trades")
    print()
    latency(tr)