# run_hs300_full.py
# pip install pandas numpy scikit-learn torch scipy

import math
import random
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from scipy import stats


# -----------------------------
# 0) reproducibility
# -----------------------------
def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# 1) load local csv + features
# -----------------------------
def load_local_hs300(csv_path: str) -> pd.DataFrame:
    """
    expected columns:
    date,open,close,high,low,volume,amount
    example:
    2005-01-04,994.77,982.79,994.77,980.66,7412868,4431977400.0
    """
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    if "date" not in df.columns:
        raise ValueError("missing column: date")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    need = ["date", "open", "high", "low", "close", "volume", "amount"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    # ensure numeric
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[need].dropna().reset_index(drop=True)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    # log return
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))

    # moving averages
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma20"] = df["close"].rolling(20).mean()

    # 20d volatility (std of log_return)
    df["vol20"] = df["log_return"].rolling(20).std()

    df = df.dropna().reset_index(drop=True)
    return df


def split_2005_2025(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    train: 2005-01-01 ~ 2022-12-31
    val  : 2023-01-01 ~ 2023-12-31
    test : 2024-01-01 ~ 2025-12-31
    """
    train = df[(df["date"] >= "2005-01-01") & (df["date"] <= "2022-12-31")].copy()
    val   = df[(df["date"] >= "2023-01-01") & (df["date"] <= "2023-12-31")].copy()
    test  = df[(df["date"] >= "2024-01-01") & (df["date"] <= "2025-12-31")].copy()
    return train, val, test


# -----------------------------
# 2) window dataset (X scaled, Y scaled)
# -----------------------------
class WindowDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        window: int = 60,
        horizon: int = 1,
        x_scaler: StandardScaler = None,
        y_scaler: StandardScaler = None,
    ):
        """
        predict y[t+horizon] using X[t-window+1 : t]
        X: (window, d)
        Y: (1,)
        """
        self.window = window
        self.horizon = horizon

        x = df[feature_cols].values.astype(np.float32)
        y = df[[target_col]].values.astype(np.float32)  # (n,1)

        if x_scaler is not None:
            x = x_scaler.transform(x).astype(np.float32)
        if y_scaler is not None:
            y = y_scaler.transform(y).astype(np.float32)

        X_list, Y_list = [], []
        last_t = len(df) - 1 - horizon
        for t in range(window - 1, last_t + 1):
            X_list.append(x[t - window + 1: t + 1])  # (window,d)
            Y_list.append(y[t + horizon])            # (1,)

        if len(X_list) == 0:
            raise ValueError(
                "not enough rows after rolling features/window. "
                "try smaller window or check date split."
            )

        self.X = torch.tensor(np.stack(X_list), dtype=torch.float32)  # (m,window,d)
        self.Y = torch.tensor(np.stack(Y_list), dtype=torch.float32)  # (m,1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.Y[idx]


# -----------------------------
# 3) models
# -----------------------------
class LSTMRegressor(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_in,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        t = x.size(1)
        return x + self.pe[:, :t, :]


class TransformerLSTMRegressor(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_model: int = 64,
        nhead: int = 4,
        tf_layers: int = 2,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        dropout: float = 0.1
    ):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.pos = PositionalEncoding(d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True,
            dim_feedforward=4 * d_model
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=tf_layers)

        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0
        )
        self.head = nn.Linear(lstm_hidden, 1)

    def forward(self, x):
        x = self.proj(x)
        x = self.pos(x)
        x = self.encoder(x)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


# -----------------------------
# 4) train / eval
# -----------------------------
@dataclass
class TrainCfg:
    epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 8
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> Dict[str, float]:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100.0
    return {"mae": float(mae), "rmse": float(rmse), "mape": float(mape)}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        p = model(x)
        ys.append(y.cpu().numpy())
        ps.append(p.cpu().numpy())
    return np.concatenate(ys, 0), np.concatenate(ps, 0)


def train_one(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, cfg: TrainCfg) -> nn.Module:
    device = cfg.device
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    bad = 0

    for _ in range(cfg.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            p = model(x)
            loss = loss_fn(p, y)
            loss.backward()
            opt.step()

        yv, pv = predict(model, val_loader, device)
        val_mae = eval_metrics(yv, pv)["mae"]  # NOTE: this is in normalized space

        if val_mae < best_val:
            best_val = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# -----------------------------
# 5) significance tests
# -----------------------------
def paired_ttest(err_a: np.ndarray, err_b: np.ndarray) -> float:
    # paired t-test on same-day errors
    _, p = stats.ttest_rel(err_a, err_b)
    return float(p)

def block_bootstrap_ci(diff: np.ndarray, block: int = 5, n_boot: int = 2000, alpha: float = 0.05) -> Tuple[float, float]:
    """
    diff = err_baseline - err_model (positive => model better)
    """
    n = len(diff)
    starts = list(range(0, n, block))
    blocks = [diff[s:s + block] for s in starts]
    means = []
    for _ in range(n_boot):
        sample = np.concatenate(
            [blocks[np.random.randint(0, len(blocks))] for _ in range(len(blocks))],
            axis=0
        )[:n]
        means.append(np.mean(sample))
    lo = np.quantile(means, alpha / 2)
    hi = np.quantile(means, 1 - alpha / 2)
    return float(lo), float(hi)


# -----------------------------
# 6) main
# -----------------------------
def main():
    set_seed(0)

    # ====== change this to your real file path ======
    CSV_PATH = "./hs300_daily.csv"
    # ===============================================

    WINDOW, HORIZON = 60, 1

    df = load_local_hs300(CSV_PATH)
    df = df[(df["date"] >= "2005-01-01") & (df["date"] <= "2025-12-31")].copy()
    df = add_features(df)

    train_df, val_df, test_df = split_2005_2025(df)

    feature_cols = [
        "open", "high", "low", "close", "volume", "amount",
        "log_return", "ma5", "ma20", "vol20"
    ]
    target_col = "close"

    # scaler fit only on train (no leakage)
    x_scaler = StandardScaler().fit(train_df[feature_cols].values)
    y_scaler = StandardScaler().fit(train_df[[target_col]].values)

    train_set = WindowDataset(train_df, feature_cols, target_col, WINDOW, HORIZON, x_scaler=x_scaler, y_scaler=y_scaler)
    val_set   = WindowDataset(val_df,   feature_cols, target_col, WINDOW, HORIZON, x_scaler=x_scaler, y_scaler=y_scaler)
    test_set  = WindowDataset(test_df,  feature_cols, target_col, WINDOW, HORIZON, x_scaler=x_scaler, y_scaler=y_scaler)

    cfg = TrainCfg()
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=cfg.batch_size, shuffle=False)
    test_loader  = DataLoader(test_set,  batch_size=cfg.batch_size, shuffle=False)

    d_in = len(feature_cols)

    # ----- lstm -----
    lstm = LSTMRegressor(d_in=d_in, hidden=64, layers=2, dropout=0.2)
    lstm = train_one(lstm, train_loader, val_loader, cfg)
    yt_norm, plstm_norm = predict(lstm, test_loader, cfg.device)

    # inverse to original scale for metrics
    yt = y_scaler.inverse_transform(yt_norm)
    plstm = y_scaler.inverse_transform(plstm_norm)
    met_lstm = eval_metrics(yt, plstm)

    # ----- transformer-lstm -----
    tl = TransformerLSTMRegressor(d_in=d_in, d_model=64, nhead=4, tf_layers=2,
                                  lstm_hidden=64, lstm_layers=1, dropout=0.1)
    tl = train_one(tl, train_loader, val_loader, cfg)
    yt2_norm, ptl_norm = predict(tl, test_loader, cfg.device)

    yt2 = y_scaler.inverse_transform(yt2_norm)
    ptl = y_scaler.inverse_transform(ptl_norm)
    met_tl = eval_metrics(yt2, ptl)

    # ----- naive baseline aligned to SAME y_true (yt) -----
    # naive predicts next = previous true close (in test targets order)
    y_true = yt.astype(np.float32).reshape(-1, 1)
    y_naive = np.roll(y_true, shift=1)
    y_naive[0] = y_true[0]  # first sample fallback
    met_naive = eval_metrics(y_true, y_naive)

    # ----- significance tests (abs error sequences) -----
    err_naive = np.abs(y_true - y_naive).reshape(-1)
    err_lstm  = np.abs(y_true - plstm).reshape(-1)
    err_tl    = np.abs(y_true - ptl).reshape(-1)

    p_lstm_vs_naive = paired_ttest(err_naive, err_lstm)
    p_tl_vs_naive   = paired_ttest(err_naive, err_tl)
    p_tl_vs_lstm    = paired_ttest(err_lstm, err_tl)

    ci_lstm = block_bootstrap_ci(err_naive - err_lstm, block=5)
    ci_tl   = block_bootstrap_ci(err_naive - err_tl, block=5)
    ci_tl2  = block_bootstrap_ci(err_lstm - err_tl,  block=5)

    print("rows after features (2005-2025):", len(df))
    print("train/val/test rows:", len(train_df), len(val_df), len(test_df))
    print("test samples (after window):", len(y_true))

    print("\nnaive:", met_naive)
    print("lstm:", met_lstm)
    print("transformer-lstm:", met_tl)

    print("\npaired t-test p-values:")
    print("lstm vs naive:", p_lstm_vs_naive)
    print("transformer-lstm vs naive:", p_tl_vs_naive)
    print("transformer-lstm vs lstm:", p_tl_vs_lstm)

    print("\nblock bootstrap 95% CI of mean error improvement:")
    print("naive - lstm:", ci_lstm)
    print("naive - transformer-lstm:", ci_tl)
    print("lstm - transformer-lstm:", ci_tl2)


if __name__ == "__main__":
    main()
