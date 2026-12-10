from pathlib import Path
import pandas as pd

DATA = Path("data/compact")
DAY_MS = 24 * 60 * 60 * 1000


def day_bounds(date):
    start = pd.Timestamp(date, tz="UTC").value // 10**6
    return start, start + DAY_MS


def load_day(symbol, date, kind):
    start, end = day_bounds(date)
    prev = (pd.Timestamp(date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    parts = []
    for d in (prev, date):
        path = DATA / symbol / f"{d}_{kind}.parquet"
        if path.exists():
            parts.append(pd.read_parquet(path))
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["recv_ms"] >= start) & (df["recv_ms"] < end)]
    return df.sort_values("recv_ms").reset_index(drop=True)


def list_days(symbol):
    return sorted(p.name[:10] for p in (DATA / symbol).glob("*_depth.parquet"))


if __name__ == "__main__":
    print("days:", list_days("solusdt"))
    for kind in ["depth", "trades"]:
        df = load_day("solusdt", "2026-11-25", kind)
        print(kind, "rows:", len(df))
        print("  first:", pd.to_datetime(df["recv_ms"].iloc[0], unit="ms"))
        print("  last: ", pd.to_datetime(df["recv_ms"].iloc[-1], unit="ms"))