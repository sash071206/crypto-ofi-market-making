"""
Shrink the raw recording so it can be downloaded over a slow connection.

For every symbol and UTC day folder in data/raw, writes to data/compact/<symbol>/:
  <date>_depth.parquet   top 5 levels (prices + sizes) and total size over the top 10 levels
  <date>_trades.parquet  all trades of that day, unchanged
Run on the server:  python recorder/compact.py
"""
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/compact")
SYMBOLS = ["btcusdt", "solusdt", "dogeusdt"]

KEEP = 5      # levels kept in full
TOTAL = 10    # levels summed into one depth number

PX_COLS = [f"{s}_px_{i}" for s in ("bid", "ask") for i in range(KEEP)]
SZ_COLS = [f"{s}_sz_{i}" for s in ("bid", "ask") for i in range(TOTAL)]
COLS = ["recv_ms", "last_update_id"] + PX_COLS + SZ_COLS


def shrink_depth(path):
    d = pd.read_parquet(path, columns=COLS)
    out = d[["recv_ms", "last_update_id"] + PX_COLS].copy()
    for s in ("bid", "ask"):
        for i in range(KEEP):
            out[f"{s}_sz_{i}"] = d[f"{s}_sz_{i}"].astype("float32")
        out[f"{s}_depth{TOTAL}"] = d[[f"{s}_sz_{i}" for i in range(TOTAL)]].sum(axis=1).astype("float32")
    return out


def main():
    for sym in SYMBOLS:
        (OUT / sym).mkdir(parents=True, exist_ok=True)
        for day in sorted(p for p in (RAW / sym).iterdir() if p.is_dir()):
            depth_out = OUT / sym / f"{day.name}_depth.parquet"
            trades_out = OUT / sym / f"{day.name}_trades.parquet"
            if depth_out.exists() and trades_out.exists():
                continue
            depth = pd.concat([shrink_depth(f) for f in sorted(day.glob("depth_*.parquet"))],
                              ignore_index=True)
            trades = pd.concat([pd.read_parquet(f) for f in sorted(day.glob("trades_*.parquet"))],
                               ignore_index=True)
            depth.sort_values("recv_ms").to_parquet(depth_out, index=False, compression="zstd")
            trades.sort_values("recv_ms").to_parquet(trades_out, index=False, compression="zstd")
            print(f"{sym} {day.name}: {len(depth):,} snapshots, {len(trades):,} trades", flush=True)


if __name__ == "__main__":
    main()