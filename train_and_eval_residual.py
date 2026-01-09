import os, json, argparse, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.stats import wilcoxon, t

class NpzSeqDataset(Dataset):
    def __init__(self, npz_path):
        d = np.load(npz_path, allow_pickle=True)
        self.x = d["x"].astype(np.float32)          # [N,L,D] normalized
        self.y = d["y"].astype(np.float32)          # scaled close (by y_mean/y_std)
        self.y_unscaled = d["y_unscaled"].astype(np.float32)
        self.base_close = d["base_close"].astype(np.float32)  # unscaled close at window end (naive)
        self.y_date = d["y_date"]
    def __len__(self): return len(self.x)
    def __getitem__(self, i):
        return self.x[i], self.y[i], self.y_unscaled[i], self.base_close[i], self.y_date[i]

class LSTMReg(nn.Module):
    def __init__(self, d_in, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.LSTM(d_in, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers>1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)  # predict residual (scaled space)

class GRUReg(nn.Module):
    def __init__(self, d_in, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.GRU(d_in, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers>1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)

class TransLSTMReg(nn.Module):
    def __init__(self, d_in, d_model=128, nhead=4, t_layers=2, lstm_hidden=128, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
                                         dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, num_layers=t_layers)
        self.lstm = nn.LSTM(d_model, lstm_hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(lstm_hidden), nn.Linear(lstm_hidden, 1))
    def forward(self, x):
        x = self.proj(x)
        x = self.encoder(x)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)

def mae(y, yhat): return float(np.mean(np.abs(yhat - y)))
def rmse(y, yhat): return float(np.sqrt(np.mean((yhat - y) ** 2)))
def mape(y, yhat):
    denom = np.maximum(np.abs(y), 1e-6)
    return float(np.mean(np.abs((yhat - y) / denom)) * 100.0)

def r2_score(y, yhat):
    ss_res = np.sum((yhat - y) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2) + 1e-12
    return float(1.0 - ss_res / ss_tot)

def directional_accuracy(y_true, y_pred, base):
    actual = y_true - base
    predicted = y_pred - base
    sign_actual = np.sign(actual)
    sign_pred = np.sign(predicted)
    mask = (np.abs(actual) > 1e-6) | (np.abs(predicted) > 1e-6)
    if not np.any(mask):
        return 0.0
    return float(np.mean(sign_actual[mask] == sign_pred[mask]) * 100.0)

def diebold_mariano(errors_a, errors_b, h=1, power=2):
    d = (np.abs(errors_a) ** power) - (np.abs(errors_b) ** power)
    T = len(d)
    mean_d = np.mean(d)
    if T <= 1:
        return float("nan"), float("nan")
    if h > 1:
        autocov = 0.0
        for lag in range(1, h):
            gamma = np.sum((d[lag:] - mean_d) * (d[:-lag] - mean_d)) / (T - lag)
            autocov += 2 * (1 - lag / h) * gamma
        var_d = (np.sum((d - mean_d) ** 2) / (T - 1) + autocov) / T
    else:
        var_d = np.sum((d - mean_d) ** 2) / ((T - 1) * T)
    var_d = max(var_d, 1e-12)
    dm_stat = mean_d / math.sqrt(var_d)
    p_value = 2 * (1 - t.cdf(abs(dm_stat), df=T - 1))
    return float(dm_stat), float(p_value)

def train_one(model, train_loader, val_loader, device, y_mean, y_std, lr=3e-4, epochs=60, patience=10):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val = 1e18
    best_state = None
    bad = 0

    for ep in range(1, epochs+1):
        model.train()
        tr_losses = []
        for x, y_scaled, _, base_close, _ in train_loader:
            x = x.to(device)
            y_scaled = y_scaled.to(device)
            base_close = base_close.to(device)

            base_scaled = (base_close - y_mean) / y_std
            target_res = y_scaled - base_scaled  # residual target in scaled space

            opt.zero_grad(set_to_none=True)
            pred_res = model(x)
            loss = loss_fn(pred_res, target_res)
            loss.backward()
            opt.step()
            tr_losses.append(loss.item())

        # val
        model.eval()
        va_losses = []
        with torch.no_grad():
            for x, y_scaled, _, base_close, _ in val_loader:
                x = x.to(device)
                y_scaled = y_scaled.to(device)
                base_close = base_close.to(device)
                base_scaled = (base_close - y_mean) / y_std
                target_res = y_scaled - base_scaled
                pred_res = model(x)
                va_losses.append(loss_fn(pred_res, target_res).item())

        tr = float(np.mean(tr_losses))
        va = float(np.mean(va_losses))
        print(f"epoch {ep:03d} | train {tr:.6f} | val {va:.6f}")

        if va < best_val - 1e-8:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print("early stop.")
                break

    model.load_state_dict(best_state)
    return model, best_val

@torch.no_grad()
def predict_close(model, loader, device, y_mean, y_std):
    model.eval()
    y_true = []
    y_pred = []
    for x, _, y_u, base_close, _ in loader:
        x = x.to(device)
        base_close = base_close.to(device)
        base_scaled = (base_close - y_mean) / y_std
        pred_res = model(x)
        pred_scaled = base_scaled + pred_res
        pred = pred_scaled.detach().cpu().numpy() * y_std + y_mean
        y_pred.append(pred)
        y_true.append(y_u.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta = json.load(open(os.path.join(args.data_dir, "meta.json"), "r", encoding="utf-8"))
    y_mean = float(meta["y_mean"])
    y_std  = float(meta["y_std"])

    tr = NpzSeqDataset(os.path.join(args.data_dir, "train.npz"))
    va = NpzSeqDataset(os.path.join(args.data_dir, "val.npz"))
    te = NpzSeqDataset(os.path.join(args.data_dir, "test.npz"))

    d_in = tr.x.shape[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "d_in:", d_in)

    tr_loader = DataLoader(tr, batch_size=args.batch, shuffle=True)
    va_loader = DataLoader(va, batch_size=args.batch, shuffle=False)
    te_loader = DataLoader(te, batch_size=args.batch, shuffle=False)

    models = {
        "lstm": LSTMReg(d_in),
        "gru": GRUReg(d_in),
        "trans_lstm": TransLSTMReg(d_in),
    }
    lr_grid = [3e-4, 1e-3]
    results = {}
    preds = {}

    for name, ctor in models.items():
        best_model = None
        best_val = 1e18
        best_lr = None
        for lr in lr_grid:
            print(f"\n== train {name} residual | lr={lr} ==")
            model = ctor.__class__(d_in) if name != "trans_lstm" else TransLSTMReg(d_in)
            model = model.to(device)
            model, vloss = train_one(model, tr_loader, va_loader, device, y_mean, y_std,
                                     lr=lr, epochs=args.epochs, patience=args.patience)
            if vloss < best_val:
                best_val = vloss
                best_model = model
                best_lr = lr

        y_true, y_hat = predict_close(best_model, te_loader, device, y_mean, y_std)
        results[name] = {
            "best_lr": best_lr,
            "best_val_mse_res_scaled": best_val,
            "mae": mae(y_true, y_hat),
            "rmse": rmse(y_true, y_hat),
            "mape_percent": mape(y_true, y_hat),
            "r2": r2_score(y_true, y_hat),
            "directional_accuracy_percent": directional_accuracy(y_true, y_hat, te.base_close),
        }
        preds[name] = (y_true, y_hat)

        torch.save({"state_dict": best_model.state_dict(), "best_lr": best_lr, "meta": meta},
                   os.path.join(args.out_dir, f"{name}.pt"))
        print("== test", name, "==")
        print(results[name])

    # naive
    y_true = te.y_unscaled
    y_naive = te.base_close
    results["naive"] = {
        "mae": mae(y_true, y_naive),
        "rmse": rmse(y_true, y_naive),
        "mape_percent": mape(y_true, y_naive),
        "r2": r2_score(y_true, y_naive),
        "directional_accuracy_percent": directional_accuracy(y_true, y_naive, te.base_close),
    }
    preds["naive"] = (y_true, y_naive)

    # wilcoxon: proposed trans_lstm vs others (abs error)
    y_truth = preds["trans_lstm"][0]
    e_pro = np.abs(preds["trans_lstm"][1] - y_truth)
    err_pro_signed = preds["trans_lstm"][1] - y_truth
    sig = {}
    for base in ["lstm", "gru", "naive"]:
        e_b = np.abs(preds[base][1] - y_truth)
        stat, p = wilcoxon(e_pro, e_b, alternative="less")
        err_base_signed = preds[base][1] - y_truth
        dm_stat, dm_p = diebold_mariano(err_pro_signed, err_base_signed)
        sig[f"trans_lstm_vs_{base}"] = {
            "wilcoxon_less": {"stat": float(stat), "p_value": float(p)},
            "diebold_mariano": {"stat": dm_stat, "p_value": dm_p},
        }

    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "wilcoxon": sig, "meta": meta}, f, ensure_ascii=False, indent=2)

    print("\nall done. results saved to:", args.out_dir)
    print("table:")
    for k,v in results.items():
        print(k, v)
    print("\nwilcoxon (alternative: proposed error < baseline error):")
    for k,v in sig.items():
        print(k, v)

if __name__ == "__main__":
    main()
