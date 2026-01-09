# data_downlod.py
# pip install -U yfinance pandas

import time
import pandas as pd
import yfinance as yf

TICKER = "601398.SS"
START  = "2015-01-01"
END    = "2026-01-01"   # end 是不包含，所以用 2026-01-01 覆盖到 2025-12-31
OUT    = "601398_ss_2015_2025_daily.csv"


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    # yfinance 可能返回 MultiIndex/tuple 列名，需要拍平成字符串 :contentReference[oaicite:2]{index=2}
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join([str(x) for x in col if x is not None]) for col in df.columns.to_list()]
    else:
        df.columns = [str(c) for c in df.columns]

    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    return df


def download_once(ticker: str, start: str, end: str) -> pd.DataFrame:
    # 关键点：ticker 用字符串，不用 list，尽量避免 multiindex
    df = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=False,      # 少并发一点，更不容易触发限流
        group_by="column",
    )
    return df


def main():
    try:
        df = download_once(TICKER, START, END)
    except Exception as e:
        # 限流常见就是这个报错 :contentReference[oaicite:3]{index=3}
        print("download failed:", repr(e))
        print("tip: yahoo rate limit hit. please rerun later, and avoid repeated rapid calls.")
        return

    if df is None or df.empty:
        print("download returned empty dataframe (likely rate limited).")
        print("tip: please rerun later, and avoid repeated rapid calls.")
        return

    df = df.reset_index()
    df = flatten_columns(df)

    # 只保留常用字段
    keep = ["date", "open", "high", "low", "close", "volume"]
    df = df[keep].dropna().sort_values("date").drop_duplicates("date")

    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print("saved:", OUT, "rows:", len(df))
    print(df.head())


if __name__ == "__main__":
    main()
