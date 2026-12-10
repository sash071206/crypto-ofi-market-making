from pathlib import Path
import pandas as pd
from load import load_day, list_days

TICK = {"btcusdt": 0.01, "solusdt": 0.01, "dogeusdt": 0.00001}
MAX_PER_DAY = 864_000          # 10 snapshots a second x 86,400 seconds
OUT = Path("results")


def day_report(sym, date):
    d = load_day(sym, date, "depth")
    t = load_day(sym, date, "trades")
    bid, ask = d["bid_px_0"], d["ask_px_0"]
    ticks = d[["bid_px_0", "ask_px_0"]] / TICK[sym]
    off = ((ticks - ticks.round()).abs() > 1e-6).any(axis=1)
    dt = d["recv_ms"].diff() / 1000            # seconds between snapshots
    lat = t["recv_ms"] - t["event_ms"]         # network delay in ms
    return {
        "symbol": sym,
        "date": date,
        "snapshots": len(d),
        "coverage_pct": round(100 * len(d) / MAX_PER_DAY, 1),
        "trades": len(t),
        "empty": int((bid.isna() | ask.isna()).sum()),
        "crossed": int((bid > ask).sum()),
        "locked": int((bid == ask).sum()),
        "off_tick": int(off.sum()),
        "backwards": int((d["last_update_id"].diff() < 0).sum()),
        "gaps_over_1s": int((dt > 1).sum()),
        "max_gap_s": round(dt.max(), 1),
        "lat_median_ms": lat.median(),
        "lat_p99_ms": lat.quantile(0.99),
        "lat_max_ms": lat.max(),
    }


if __name__ == "__main__":
    rows = []
    for sym in TICK:
        for date in list_days(sym):
            rows.append(day_report(sym, date))
            print(sym, date, "done", flush=True)

    report = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    report.to_csv(OUT / "data_quality.csv", index=False)

    full = report[(report["date"] > "2026-11-06") & (report["date"] < "2026-12-09")]
    summary = full.groupby("symbol").agg(
        days=("date", "count"),
        snapshots=("snapshots", "sum"),
        coverage_pct=("coverage_pct", "mean"),
        trades=("trades", "sum"),
        bad_rows=("crossed", "sum"),
        gaps_over_1s=("gaps_over_1s", "sum"),
        max_gap_s=("max_gap_s", "max"),
        lat_median_ms=("lat_median_ms", "median"),
        lat_p99_ms=("lat_p99_ms", "median"),
    )
    pd.set_option("display.width", 200)
    print("\nSUMMARY (32 full days, 7 Nov - 8 Dec):")
    print(summary.round(1).to_string())
    print("\nDays with any problem:")
    problems = report[(report[["empty", "crossed", "locked", "off_tick", "backwards"]].sum(axis=1) > 0)
                      | (report["gaps_over_1s"] > 0)]
    print(problems[["symbol", "date", "empty", "crossed", "locked", "off_tick",
                    "backwards", "gaps_over_1s", "max_gap_s"]].to_string(index=False))