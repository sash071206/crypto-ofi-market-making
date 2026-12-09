from pathlib import Path
import pandas as pd

DATA = Path("data/raw")


def load_day(symbol, date, kind):
    folder = DATA / symbol / date
    files = sorted(folder.glob(f"{kind}_*.parquet"))
    tables = [pd.read_parquet(f) for f in files]
    df = pd.concat(tables, ignore_index=True)
    df = df.sort_values("recv_ms").reset_index(drop=True)
    start = pd.Timestamp(date, tz="UTC").value // 10**6   # midnight at start of the day, in ms
    end = start + 24 * 60 * 60 * 1000                      # midnight at end of the day, in ms
    df = df[(df["recv_ms"] >= start) & (df["recv_ms"] < end)].reset_index(drop=True)
    return df


if __name__ == "__main__":
    for kind in ["depth", "trades"]:
        df = load_day("solusdt", "2026-11-25", kind)
        print(kind, "rows:", len(df))
        print("  first:", pd.to_datetime(df["recv_ms"].iloc[0], unit="ms"))
        print("  last: ", pd.to_datetime(df["recv_ms"].iloc[-1], unit="ms"))