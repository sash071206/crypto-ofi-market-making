"""
B1 - Record live Binance order books (top 20 levels, every 100 ms) and trades.

Usage:
    python recorder/record_binance.py --symbols btcusdt ethusdt
    python recorder/record_binance.py --symbols btcusdt --minutes 5      # short test run

What it saves (one folder per symbol per UTC day):
    data/raw/<symbol>/<YYYY-MM-DD>/depth_<HHMMSS>.parquet    order-book snapshots
    data/raw/<symbol>/<YYYY-MM-DD>/trades_<HHMMSS>.parquet   individual (aggregated) trades
    data/raw/gaps.csv                                         every disconnect and how long it lasted
    data/raw/recorder.log                                     status every minute

Notes:
  - Uses Binance's PUBLIC market-data stream: no account or API key.
  - Files are written every 60 s, so a crash loses at most one minute.
  - Binance closes every connection after ~24 h; the script reconnects by itself.
  - Order-book snapshots carry no exchange timestamp, so we store our own receive
    time (recv_ms). Trades carry the exchange's time too (event_ms, trade_ms),
    which lets B2 measure your network delay.

Needs:  pip install websockets pandas pyarrow
"""

import argparse
import asyncio
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import websockets

ENDPOINTS = {
    "main": "wss://stream.binance.com:9443/stream",
    "data": "wss://data-stream.binance.vision/stream",   # market-data-only mirror
}
LEVELS = 20
FLUSH_SECONDS = 60
OUT = Path("data/raw")

buffers: dict[str, dict[str, list]] = {}
counts = {"depth": 0, "trades": 0, "bad": 0}
log = logging.getLogger("recorder")


# ---------------------------------------------------------------- parsing
def parse_depth(data: dict, recv_ms: int) -> dict:
    """One snapshot -> one flat row: bid_px_0..19, bid_sz_0..19, ask_px_0..19, ask_sz_0..19."""
    row = {"recv_ms": recv_ms, "last_update_id": data["lastUpdateId"]}
    for side, key in (("bid", "bids"), ("ask", "asks")):
        levels = data[key]
        for i in range(LEVELS):
            if i < len(levels):
                px, sz = levels[i]
                row[f"{side}_px_{i}"] = float(px)
                row[f"{side}_sz_{i}"] = float(sz)
            else:
                row[f"{side}_px_{i}"] = math.nan
                row[f"{side}_sz_{i}"] = math.nan
    return row


def parse_trade(data: dict, recv_ms: int) -> dict:
    """aggTrade -> row. side = +1 if the buyer was the aggressor, -1 if the seller was."""
    return {
        "recv_ms": recv_ms,
        "event_ms": data["E"],
        "trade_ms": data["T"],
        "agg_id": data["a"],
        "price": float(data["p"]),
        "qty": float(data["q"]),
        # m = "is the buyer the maker?"  True -> the seller hit the bid -> sell-initiated
        "side": -1 if data["m"] else 1,
    }


def handle_message(raw: str, recv_ms: int) -> None:
    msg = json.loads(raw)
    stream, data = msg["stream"], msg["data"]
    symbol = stream.split("@")[0]
    if "@depth" in stream:
        buffers[symbol]["depth"].append(parse_depth(data, recv_ms))
        counts["depth"] += 1
    elif "@aggTrade" in stream:
        buffers[symbol]["trades"].append(parse_trade(data, recv_ms))
        counts["trades"] += 1


# ---------------------------------------------------------------- saving
def flush_all() -> int:
    """Write every non-empty buffer to its own Parquet file, then clear it."""
    written = 0
    for symbol, kinds in buffers.items():
        for kind, rows in kinds.items():
            if not rows:
                continue
            first = datetime.fromtimestamp(rows[0]["recv_ms"] / 1000, tz=timezone.utc)
            folder = OUT / symbol / first.strftime("%Y-%m-%d")
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{kind}_{first.strftime('%H%M%S')}.parquet"
            pd.DataFrame(rows).to_parquet(path, index=False, compression="zstd")
            written += len(rows)
            kinds[kind] = []
    return written


def log_gap(start_ms: int, end_ms: int, reason: str) -> None:
    path = OUT / "gaps.csv"
    new = not path.exists()
    with path.open("a") as f:
        if new:
            f.write("gap_start_utc,gap_end_utc,seconds,reason\n")
        s = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).isoformat()
        e = datetime.fromtimestamp(end_ms / 1000, tz=timezone.utc).isoformat()
        f.write(f"{s},{e},{(end_ms - start_ms) / 1000:.1f},{reason}\n")


async def flusher() -> None:
    while True:
        await asyncio.sleep(FLUSH_SECONDS)
        n = flush_all()
        log.info(f"saved {n:,} rows | totals: {counts['depth']:,} snapshots, "
                 f"{counts['trades']:,} trades, {counts['bad']} bad")


# ---------------------------------------------------------------- main loop
async def record(symbols: list[str], endpoint: str, minutes: float | None) -> None:
    streams = "/".join(f"{s}@depth{LEVELS}@100ms/{s}@aggTrade" for s in symbols)
    url = f"{ENDPOINTS[endpoint]}?streams={streams}"
    deadline = time.time() + minutes * 60 if minutes else None
    flush_task = asyncio.create_task(flusher())

    last_msg_ms, last_error, backoff = None, "start", 1
    try:
        while deadline is None or time.time() < deadline:
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=60,
                                              max_size=2**22) as ws:
                    now = int(time.time() * 1000)
                    if last_msg_ms is not None:
                        log_gap(last_msg_ms, now, last_error)
                        log.warning(f"reconnected after {(now - last_msg_ms) / 1000:.1f}s gap")
                    else:
                        log.info(f"connected: {', '.join(symbols)}")
                    backoff = 1
                    while deadline is None or time.time() < deadline:
                        timeout = None if deadline is None else max(1, deadline - time.time())
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                        except asyncio.TimeoutError:
                            break
                        last_msg_ms = int(time.time() * 1000)
                        try:
                            handle_message(raw, last_msg_ms)
                        except Exception as e:
                            counts["bad"] += 1
                            log.error(f"bad message ({type(e).__name__}: {e}): {raw[:200]}")
            except (OSError, websockets.WebSocketException) as e:
                last_error = type(e).__name__
                log.warning(f"connection lost ({last_error}); retrying in {backoff}s")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
    finally:
        flush_task.cancel()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", required=True, help="e.g. btcusdt ethusdt")
    p.add_argument("--endpoint", choices=ENDPOINTS, default="main")
    p.add_argument("--minutes", type=float, default=None, help="stop after N minutes (testing)")
    args = p.parse_args()

    symbols = [s.lower() for s in args.symbols]
    for s in symbols:
        buffers[s] = {"depth": [], "trades": []}

    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(OUT / "recorder.log")])
    try:
        asyncio.run(record(symbols, args.endpoint, args.minutes))
    except KeyboardInterrupt:
        log.info("stopped by user (Ctrl+C)")
    finally:
        n = flush_all()
        log.info(f"final save: {n:,} rows. Done.")


if __name__ == "__main__":
    main()
