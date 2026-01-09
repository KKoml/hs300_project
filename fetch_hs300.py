import akshare as ak
import pandas as pd

# 沪深300（东方财富指数日线）
df = ak.stock_zh_index_daily_em(symbol="sh000300")

# 兼容不同字段命名（中/英）
df = df.rename(columns={
    "日期": "date",
    "开盘": "open",
    "最高": "high",
    "最低": "low",
    "收盘": "close",
    "成交量": "volume",
    "成交额": "amount",
    "date": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "amount": "amount",
})

if "date" not in df.columns:
    raise RuntimeError(f"unexpected columns: {df.columns.tolist()}")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

out = "hs300_daily.csv"
df.to_csv(out, index=False, encoding="utf-8-sig")

print("saved:", out)
print("head:")
print(df.head())
print("\nrows:", len(df))
print("cols:", df.columns.tolist())
