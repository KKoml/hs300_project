import os, json, math, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.stats import wilcoxon, t
import matplotlib.pyplot as plt

class NpzSeqDataset(Dataset):
    def __init__(self, npz_path):
        d = np.load(npz_path, allow_pickle=True)
        self.x = d["x"].astype(np.float32)        # [N,L,D]
        self.y = d["y"].astype(np.float32)        # [N]
        self.y_unscaled = d["y_unscaled"].astype(np.float32)
        self.base_close = d["base_close"].astype(np.float32)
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
        h_last = out[:, -1, :]
        return self.head(h_last).squeeze(-1)

class GRUReg(nn.Module):
    def __init__(self, d_in, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.GRU(d_in, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers>1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
    def forward(self, x):
        out, _ = self.rnn(x)
        h_last = out[:, -1, :]
        return self.head(h_last).squeeze(-1)

class TransLSTMReg(nn.Module):
    # transformer encoder -> lstm -> head (a simple hybrid)
    def __init__(self, d_in, d_model=128, nhead=4, t_layers=2, lstm_hidden=128, lstm_layers=1, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
                                               dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=t_layers)
        self.lstm = nn.LSTM(d_model, lstm_hidden, num_layers=lstm_layers, batch_first=True, dropout=0.0)
        self.head = nn.Sequential(nn.LayerNorm(lstm_hidden), nn.Linear(lstm_hidden, 1))
    def forward(self, x):
        x = self.proj(x)
        x = self.encoder(x)
        out, _ = self.lstm(x)
        h_last = out[:, -1, :]
        return self.head(h_last).squeeze(-1)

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
    hits = np.mean(sign_actual[mask] == sign_pred[mask])
    return float(hits * 100.0)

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

@torch.no_grad()
def predict(model, loader, device, y_mean, y_std):
    model.eval()
    preds_scaled = []
    ys_unscaled = []
    bases = []
    dates = []
    for x, _, y_u, base_close, y_date in loader:
        x = x.to(device)
        p = model(x).detach().cpu().numpy()
        preds_scaled.append(p)
        ys_unscaled.append(y_u.numpy())
        bases.append(base_close.numpy())
        dates.append(y_date)
    preds_scaled = np.concatenate(preds_scaled, axis=0)
    y_true = np.concatenate(ys_unscaled, axis=0)
    base = np.concatenate(bases, axis=0)
    dates = np.concatenate(dates, axis=0)
    # unscale
    y_pred = preds_scaled * y_std + y_mean
    return y_true, y_pred, base, dates

def train_one(model, train_loader, val_loader, device, lr=3e-4, max_epochs=50, patience=8):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val = float("inf")
    best_state = None
    bad = 0
    for ep in range(1, max_epochs+1):
        model.train()
        tr_losses = []
        for x, y, _, _, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            tr_losses.append(loss.item())
        # val
        model.eval()
        va_losses = []
        with torch.no_grad():
            for x, y, _, _, _ in val_loader:
                x = x.to(device)
                y = y.to(device)
                pred = model(x)
                va_losses.append(loss_fn(pred, y).item())
        tr = float(np.mean(tr_losses))
        va = float(np.mean(va_losses))
        print(f"epoch {ep:03d} | train {tr:.6f} | val {va:.6f}")
        if va < best_val - 1e-6:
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="dataset_hs300")
    ap.add_argument("--out_dir", type=str, default="runs_hs300")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    meta = json.load(open(os.path.join(args.data_dir, "meta.json"), "r", encoding="utf-8"))
    y_mean = float(meta["y_mean"])
    y_std = float(meta["y_std"])

    train_ds = NpzSeqDataset(os.path.join(args.data_dir, "train.npz"))
    val_ds   = NpzSeqDataset(os.path.join(args.data_dir, "val.npz"))
    test_ds  = NpzSeqDataset(os.path.join(args.data_dir, "test.npz"))

    d_in = train_ds.x.shape[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "d_in:", d_in)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_ds, batch_size=args.batch, shuffle=False, drop_last=False)
    test_loader  = DataLoader(test_ds, batch_size=args.batch, shuffle=False, drop_last=False)

    models = {
        "lstm": LSTMReg(d_in, hidden=128, layers=2, dropout=0.1),
        "gru": GRUReg(d_in, hidden=128, layers=2, dropout=0.1),
        "trans_lstm": TransLSTMReg(d_in, d_model=128, nhead=4, t_layers=2, lstm_hidden=128, lstm_layers=1, dropout=0.1),
    }

    # a tiny "hyperparam tuning": try 2 lrs, pick best by val loss
    lr_grid = [3e-4, 1e-3]

    results = {}
    preds_store = {}

    for name, base_model in models.items():
        best = None
        best_val = float("inf")
        best_lr = None
        for lr in lr_grid:
            print(f"\n== train {name} | lr={lr} ==")

            # rebuild fresh instance
            if name == "lstm":
                model = LSTMReg(d_in, hidden=128, layers=2, dropout=0.1)
            elif name == "gru":
                model = GRUReg(d_in, hidden=128, layers=2, dropout=0.1)
            else:
                model = TransLSTMReg(d_in, d_model=128, nhead=4, t_layers=2, lstm_hidden=128, lstm_layers=1, dropout=0.1)

            model = model.to(device)
            model, vloss = train_one(model, train_loader, val_loader, device, lr=lr, max_epochs=args.epochs, patience=args.patience)
            if vloss < best_val:
                best_val = vloss
                best = model
                best_lr = lr

        # save best
        ckpt = os.path.join(args.out_dir, f"{name}.pt")
        torch.save({"state_dict": best.state_dict(), "best_lr": best_lr, "best_val": best_val, "meta": meta}, ckpt)

        # test prediction
        y_true, y_pred, base_close, dates = predict(best, test_loader, device, y_mean, y_std)
        results[name] = {
            "best_lr": best_lr,
            "best_val_mse_scaled": best_val,
            "mae": mae(y_true, y_pred),
            "rmse": rmse(y_true, y_pred),
            "mape_percent": mape(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
            "directional_accuracy_percent": directional_accuracy(y_true, y_pred, base_close),
        }
        preds_store[name] = {"y_true": y_true, "y_pred": y_pred, "dates": dates, "base": base_close}

        print(f"== test {name} ==")
        print(results[name])

    # naive baseline: predict next close = today's close (use test_ds.x last step close feature)
    # close is feature_cols index 3 in prep_data.py
    y_true = test_ds.y_unscaled
    y_pred = test_ds.base_close
    results["naive"] = {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape_percent": mape(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "directional_accuracy_percent": directional_accuracy(y_true, y_pred, test_ds.base_close),
    }
    preds_store["naive"] = {"y_true": y_true, "y_pred": y_pred, "dates": test_ds.y_date, "base": test_ds.base_close}

    # significance: wilcoxon on abs errors (proposed trans_lstm vs lstm/gru/naive)
    def abs_err(a, b): return np.abs(a - b)
    sig = {}
    y_t = preds_store["trans_lstm"]["y_true"]
    e_pro = abs_err(y_t, preds_store["trans_lstm"]["y_pred"])
    err_pro_signed = preds_store["trans_lstm"]["y_pred"] - y_t
    for base in ["lstm", "gru", "naive"]:
        e_base = abs_err(y_t, preds_store[base]["y_pred"])
        # wilcoxon on paired differences
        stat, p = wilcoxon(e_pro, e_base, zero_method="wilcox", alternative="less")
        err_base_signed = preds_store[base]["y_pred"] - y_t
        dm_stat, dm_p = diebold_mariano(err_pro_signed, err_base_signed)
        sig[f"trans_lstm_vs_{base}"] = {
            "wilcoxon_less": {"stat": float(stat), "p_value": float(p)},
            "diebold_mariano": {"stat": dm_stat, "p_value": dm_p},
        }
    # save
    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "wilcoxon": sig, "meta": meta}, f, ensure_ascii=False, indent=2)

    # plot: true vs pred (last 250 points)
    os.makedirs(os.path.join(args.out_dir, "figs"), exist_ok=True)
    for name in ["naive","lstm","gru","trans_lstm"]:
        d = preds_store[name]
        y_true = d["y_true"]
        y_pred = d["y_pred"]
        n = len(y_true)
        s = max(0, n - 250)
        plt.figure()
        plt.plot(y_true[s:], label="true")
        plt.plot(y_pred[s:], label="pred")
        plt.title(f"hs300 test: {name} (last 250)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "figs", f"curve_{name}.png"), dpi=160)
        plt.close()

    print("\nall done. results saved to:", args.out_dir)
    print("table:")
    for k,v in results.items():
        print(k, v)
    print("\nwilcoxon (alternative: proposed error < baseline error):")
    for k,v in sig.items():
        print(k, v)

if __name__ == "__main__":
    main()
