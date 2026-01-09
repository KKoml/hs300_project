import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from scipy.stats import wilcoxon

def _torch_load_safe(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class NpzSeqDataset(Dataset):
    def __init__(self, npz_path):
        d = np.load(npz_path, allow_pickle=True)
        self.x = d["x"].astype(np.float32)
        self.y = d["y"].astype(np.float32)
        self.y_unscaled = d["y_unscaled"].astype(np.float32)
        self.y_date = d["y_date"]
    def __len__(self): return len(self.x)
    def __getitem__(self, i):
        return self.x[i], self.y[i], self.y_unscaled[i], self.y_date[i]

class LSTMReg(nn.Module):
    def __init__(self, d_in, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.LSTM(d_in, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers>1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)

class GRUReg(nn.Module):
    def __init__(self, d_in, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.GRU(d_in, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers>1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)

class TransLSTMReg(nn.Module):
    def __init__(self, d_in, d_model=128, nhead=4, t_layers=2, lstm_hidden=128, lstm_layers=1, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
                                         dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, num_layers=t_layers)
        self.lstm = nn.LSTM(d_model, lstm_hidden, num_layers=lstm_layers, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(lstm_hidden), nn.Linear(lstm_hidden, 1))
    def forward(self, x):
        x = self.proj(x)
        x = self.encoder(x)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)

@torch.no_grad()
def predict(model, loader, device, y_mean, y_std):
    model.eval()
    ps = []
    ys = []
    for x, _, y_u, _ in loader:
        x = x.to(device)
        p = model(x).detach().cpu().numpy()
        ps.append(p)
        ys.append(y_u.numpy())
    ps = np.concatenate(ps, axis=0)
    y_true = np.concatenate(ys, axis=0)
    y_pred = ps * y_std + y_mean
    return y_true, y_pred

def main():
    data_dir = "dataset_hs300"
    run_dir = "runs_hs300"

    meta = json.load(open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8"))
    y_mean = float(meta["y_mean"])
    y_std  = float(meta["y_std"])
    d_in = len(meta["feature_cols"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = NpzSeqDataset(os.path.join(data_dir, "test.npz"))
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    # load models
    lstm = LSTMReg(d_in).to(device)
    gru  = GRUReg(d_in).to(device)
    tl   = TransLSTMReg(d_in).to(device)

    lstm.load_state_dict(torch.load(os.path.join(run_dir, "lstm.pt"), map_location="cpu")["state_dict"])
    gru.load_state_dict(torch.load(os.path.join(run_dir, "gru.pt"), map_location="cpu")["state_dict"])
    tl.load_state_dict(torch.load(os.path.join(run_dir, "trans_lstm.pt"), map_location="cpu")["state_dict"])

    y_true, y_lstm = predict(lstm, test_loader, device, y_mean, y_std)
    _,      y_gru  = predict(gru,  test_loader, device, y_mean, y_std)
    _,      y_tl   = predict(tl,   test_loader, device, y_mean, y_std)

    # naive: yhat = last close (feature index 3, unnormalize with x stats)
    close_idx = 3
    x_mean = np.array(meta["x_mean"], dtype=np.float32)
    x_std  = np.array(meta["x_std"], dtype=np.float32)
    last_close_norm = test_ds.x[:, -1, close_idx]
    y_naive = last_close_norm * x_std[close_idx] + x_mean[close_idx]

    def abs_err(yhat): return np.abs(yhat - y_true)
    e_tl = abs_err(y_tl)

    bases = {"lstm": y_lstm, "gru": y_gru, "naive": y_naive}
    sig = {}
    for name, yb in bases.items():
        e_b = abs_err(yb)
        # three common variants
        stat_2, p_2 = wilcoxon(e_tl, e_b, alternative="two-sided")
        stat_l, p_l = wilcoxon(e_tl, e_b, alternative="less")     # tl better
        stat_g, p_g = wilcoxon(e_tl, e_b, alternative="greater")  # tl worse
        sig[f"trans_lstm_vs_{name}"] = {
            "two_sided": {"stat": float(stat_2), "p": float(p_2)},
            "less":      {"stat": float(stat_l), "p": float(p_l)},
            "greater":   {"stat": float(stat_g), "p": float(p_g)},
        }

    out = {"sig": sig}
    with open(os.path.join(run_dir, "significance_full.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
