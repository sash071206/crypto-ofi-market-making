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


if __name__ == "__main__":
    df = load_day("solusdt", "2026-11-25", "depth")
    for name, count in bad_rows(df, TICK).items():
        print(f"{name:12s} {count:>10,}")