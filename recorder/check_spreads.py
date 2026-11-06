"""
Pick the second symbol for Project B: compare spreads (in ticks) and volume.

Usage:
    python recorder/check_spreads.py
    python recorder/check_spreads.py --symbols BTCUSDT SOLUSDT XRPUSDT --samples 60

It samples Binance's best bid/ask every 2 seconds and prints, per symbol:
  - average spread in ticks and in basis points
  - 24h traded value in USDT
You want: BTCUSDT (spread ~1 tick) + one pair whose spread is a few ticks wide
but which still trades a lot (say > 20 million USDT a day).

Needs:  pip install requests pandas
"""

import argparse
import json
import time

import pandas as pd
import requests

API = "https://api.binance.com/api/v3"
DEFAULT = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
           "ADAUSDT", "LINKUSDT", "AVAXUSDT", "LTCUSDT", "DOTUSDT"]


def get(endpoint: str, symbols: list[str]) -> list:
    r = requests.get(f"{API}/{endpoint}", params={"symbols": json.dumps(symbols, separators=(",", ":"))},
                     timeout=10)
    r.raise_for_status()
    return r.json()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=DEFAULT)
    p.add_argument("--samples", type=int, default=30)
    args = p.parse_args()
    symbols = [s.upper() for s in args.symbols]

    info = get("exchangeInfo", symbols)["symbols"]
    tick = {s["symbol"]: float(next(f["tickSize"] for f in s["filters"]
                                    if f["filterType"] == "PRICE_FILTER")) for s in info}
    vol = {t["symbol"]: float(t["quoteVolume"]) for t in get("ticker/24hr", symbols)}

    rows = []
    for i in range(args.samples):
        for b in get("ticker/bookTicker", symbols):
            bid, ask = float(b["bidPrice"]), float(b["askPrice"])
            rows.append({"symbol": b["symbol"], "ticks": (ask - bid) / tick[b["symbol"]],
                         "bps": (ask - bid) / ((ask + bid) / 2) * 1e4})
        print(f"\rsample {i + 1}/{args.samples}", end="")
        time.sleep(2)

    df = pd.DataFrame(rows).groupby("symbol").agg(
        avg_spread_ticks=("ticks", "mean"),
        pct_one_tick=("ticks", lambda x: (x.round() <= 1).mean() * 100),
        avg_spread_bps=("bps", "mean"))
    df["tick_size"] = pd.Series(tick)
    df["volume_24h_musdt"] = pd.Series(vol) / 1e6
    print("\n")
    print(df.sort_values("avg_spread_ticks").round(2).to_string())


if __name__ == "__main__":
    main()
