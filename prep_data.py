import argparse, json, os
import numpy as np
import pandas as pd

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))

def macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def make_windows(feat: np.ndarray, target: np.ndarray, base_close: np.ndarray, dates: np.ndarray, lookback: int, horizon: int):
    # feat: [T, D], target: [T], base_close: [T]
    xs, ys, x_end_dates, y_dates, bases = [], [], [], [], []
    T = feat.shape[0]
    for i_end in range(lookback - 1, T - horizon):
        x = feat[i_end - lookback + 1 : i_end + 1]
        y = target[i_end + horizon]
        b = base_close[i_end]
        xs.append(x)
        ys.append(y)
        bases.append(b)
        x_end_dates.append(dates[i_end])
        y_dates.append(dates[i_end + horizon])
    X = np.stack(xs, axis=0)
    y = np.asarray(ys)
    base = np.asarray(bases)
    return X, y, base, np.asarray(x_end_dates), np.asarray(y_dates)

def _load_auxiliary_csv(path: str, date_col: str, columns, prefix: str, resample_rule: str):
    aux = pd.read_csv(path)
    if date_col not in aux.columns:
        raise ValueError(f"{path} missing date column '{date_col}'")
    aux[date_col] = pd.to_datetime(aux[date_col])
    aux = aux.sort_values(date_col).dropna(subset=[date_col])
    keep_cols = [c for c in columns if c in aux.columns] if columns else [c for c in aux.columns if c != date_col]
    if not keep_cols:
        raise ValueError(f"{path} has no usable numeric columns besides '{date_col}'")
    aux = aux[[date_col] + keep_cols]
    for col in keep_cols:
        aux[col] = pd.to_numeric(aux[col], errors="coerce")
    aux = aux.groupby(date_col).last()
    aux = aux.resample(resample_rule).last()
    aux = aux.interpolate(method="time").ffill().bfill()
    aux = aux.reset_index().rename(columns={date_col: "date"})
    data_cols = [c for c in aux.columns if c != "date"]
    rename_map = {c: f"{prefix}{c}" for c in data_cols}
    aux = aux.rename(columns=rename_map)
    return aux, list(rename_map.values())


def _fill_aux_columns(df: pd.DataFrame, cols, strategy: str):
    if not cols:
        return df
    if strategy == "ffill":
        df[cols] = df[cols].ffill()
    elif strategy == "bfill":
        df[cols] = df[cols].bfill()
    elif strategy == "interpolate":
        df[cols] = df[cols].interpolate(method="time").ffill().bfill()
    else:  # both / default
        df[cols] = df[cols].ffill().bfill()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="hs300_daily.csv")
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--train_ratio", type=float, default=0.70)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--out_dir", type=str, default="dataset_hs300")
    ap.add_argument("--macro_csv", type=str, default=None, help="optional macro-economic csv to merge by date")
    ap.add_argument("--macro_date_col", type=str, default="date")
    ap.add_argument("--macro_cols", nargs="*", default=None, help="columns to keep from macro csv (default: all numeric)")
    ap.add_argument("--macro_prefix", type=str, default="macro_")
    ap.add_argument("--macro_resample", type=str, default="D")
    ap.add_argument("--sentiment_csv", type=str, default=None, help="optional sentiment/news csv to merge by date")
    ap.add_argument("--sentiment_date_col", type=str, default="date")
    ap.add_argument("--sentiment_cols", nargs="*", default=None)
    ap.add_argument("--sentiment_prefix", type=str, default="sent_")
    ap.add_argument("--sentiment_resample", type=str, default="D")
    ap.add_argument("--aux_fill_strategy", type=str, default="both", choices=["ffill","bfill","both","interpolate"],
                    help="missing-value handling for auxiliary features")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # basic cleaning
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["open","high","low","close","volume","amount"]).reset_index(drop=True)

    # feature engineering
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low  = df["low"].astype(float)
    volume = df["volume"].astype(float)
    amount = df["amount"].astype(float)

    df["log_return"] = np.log(close).diff()
    df["hl_pct"] = (high - low) / (close + 1e-12)
    df["oc_pct"] = (close - open_) / (open_ + 1e-12)
    df["ma5_rel"] = close.rolling(5).mean() / (close + 1e-12) - 1.0
    df["ma20_rel"] = close.rolling(20).mean() / (close + 1e-12) - 1.0
    df["rsi14"] = rsi(close, 14)

    macd_line, sig_line, hist = macd(close)
    df["macd"] = macd_line
    df["macd_signal"] = sig_line
    df["macd_hist"] = hist

    df["log_volume"] = np.log1p(volume)
    df["log_amount"] = np.log1p(amount)

    feature_cols = [
        "open","high","low","close",
        "log_return","hl_pct","oc_pct",
        "ma5_rel","ma20_rel","rsi14",
        "macd","macd_signal","macd_hist",
        "log_volume","log_amount",
    ]

    aux_info = []
    aux_cols = []
    if args.macro_csv:
        aux_df, cols_added = _load_auxiliary_csv(
            args.macro_csv, args.macro_date_col, args.macro_cols, args.macro_prefix, args.macro_resample
        )
        df = df.merge(aux_df, on="date", how="left")
        aux_cols.extend(cols_added)
        aux_info.append({
            "type": "macro",
            "path": os.path.abspath(args.macro_csv),
            "prefix": args.macro_prefix,
            "columns": cols_added,
            "rows": len(aux_df),
            "resample": args.macro_resample,
        })
    if args.sentiment_csv:
        aux_df, cols_added = _load_auxiliary_csv(
            args.sentiment_csv, args.sentiment_date_col, args.sentiment_cols, args.sentiment_prefix, args.sentiment_resample
        )
        df = df.merge(aux_df, on="date", how="left")
        aux_cols.extend(cols_added)
        aux_info.append({
            "type": "sentiment",
            "path": os.path.abspath(args.sentiment_csv),
            "prefix": args.sentiment_prefix,
            "columns": cols_added,
            "rows": len(aux_df),
            "resample": args.sentiment_resample,
        })

    if aux_cols:
        df = df.set_index("date")
        df = _fill_aux_columns(df, aux_cols, args.aux_fill_strategy)
        df = df.reset_index()
        feature_cols.extend(aux_cols)

    # drop rows with nan from rolling/indicators
    df = df.dropna(subset=feature_cols).reset_index(drop=True)

    dates = df["date"].dt.strftime("%Y-%m-%d").to_numpy()
    feat = df[feature_cols].to_numpy(dtype=np.float32)
    target = df["close"].to_numpy(dtype=np.float32)

    # build windows
    X, y, base, x_end_dates, y_dates = make_windows(feat, target, df["close"].to_numpy(dtype=np.float32), dates, args.lookback, args.horizon)

    # chronological split
    N = X.shape[0]
    n_train = int(N * args.train_ratio)
    n_val = int(N * args.val_ratio)
    n_test = N - n_train - n_val

    X_train, y_train = X[:n_train], y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:], y[n_train+n_val:]

    # standardize by train stats (per feature)
    x_mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    x_std  = X_train.reshape(-1, X_train.shape[-1]).std(axis=0) + 1e-8

    def norm_x(a): return (a - x_mean[None,None,:]) / x_std[None,None,:]
    X_train_n = norm_x(X_train).astype(np.float32)
    X_val_n   = norm_x(X_val).astype(np.float32)
    X_test_n  = norm_x(X_test).astype(np.float32)

    # scale y for training stability
    y_mean = float(y_train.mean())
    y_std  = float(y_train.std() + 1e-8)

    def norm_y(a): return ((a - y_mean) / y_std).astype(np.float32)
    y_train_n = norm_y(y_train)
    y_val_n   = norm_y(y_val)
    y_test_n  = norm_y(y_test)

    os.makedirs(args.out_dir, exist_ok=True)

    np.savez_compressed(
        f"{args.out_dir}/train.npz",
        x=X_train_n, y=y_train_n, y_unscaled=y_train,
        x_end_date=x_end_dates[:n_train], y_date=y_dates[:n_train], base_close=base[:n_train],
    )
    np.savez_compressed(
        f"{args.out_dir}/val.npz",
        x=X_val_n, y=y_val_n, y_unscaled=y_val,
        x_end_date=x_end_dates[n_train:n_train+n_val], y_date=y_dates[n_train:n_train+n_val], base_close=base[n_train:n_train+n_val],
    )
    np.savez_compressed(
        f"{args.out_dir}/test.npz",
        x=X_test_n, y=y_test_n, y_unscaled=y_test,
        x_end_date=x_end_dates[n_train+n_val:], y_date=y_dates[n_train+n_val:], base_close=base[n_train+n_val:],
    )

    meta = {
        "csv": args.csv,
        "lookback": args.lookback,
        "horizon": args.horizon,
        "feature_cols": feature_cols,
        "splits": {"N": N, "n_train": n_train, "n_val": n_val, "n_test": n_test},
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "y_mean": y_mean,
        "y_std": y_std,
        "date_range_after_features": [str(df["date"].iloc[0].date()), str(df["date"].iloc[-1].date())],
        "aux_sources": aux_info,
    }
    with open(f"{args.out_dir}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("done.")
    print("date range (after features):", meta["date_range_after_features"])
    print("X shape:", X.shape, "y shape:", y.shape)
    print("splits:", meta["splits"])
    print("saved to:", args.out_dir)

if __name__ == "__main__":
    main()
