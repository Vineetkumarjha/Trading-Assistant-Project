"""Train ONE LSTM for all NIFTY 50 companies (needs PyTorch).  Same model and loop as Stocks/deepLearningPart.ipynb.

    pip install torch
    python -m scripts.train_lstm                    # 25 epochs, batch 32, lr 1e-3 (your notebook's settings)
    python -m scripts.train_lstm --time-limit 270   # stop cleanly before 270 s ...
    python -m scripts.train_lstm --resume           # ... and continue later (for slow machines / time-limited shells)

What is YOUR notebook (unchanged): 30-day windows of open/high/low/close/volume, StandardScaler fitted on the training
part only, 2-layer LSTM (hidden 128, zero initial state), Adam 1e-3, MSE, batch 32, 25 epochs, best epoch kept.
What is NEW (needed so one model can serve every company):
  * every window is made scale-free first (app/lstm_features.py), because a Rs 300 stock and a Rs 4,000 stock cannot share raw prices;
  * the windows of all companies are pooled and split by calendar DATE (70% train / 10% validation / 20% test), so no
    company's future leaks into another's past; the best epoch is chosen on validation, the test part is only reported.
Output: models/lstm_global.pt (state_dict) + models/lstm_global.json (scaler, dates, metrics). The API loads them by itself.
"""
import argparse
import sys
import time
import numpy as np
from app import config, store, lstm_features as lf


def main(a):
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    t0 = time.time()
    torch.manual_seed(0); np.random.seed(0)

    # ---- data: all companies, scale-free windows, split by date ------------------------------------------------
    frames = {s: df for s in store.symbols() if (df := store.read_symbol(s)) is not None}
    X, Y, D, S = lf.build_dataset(frames)
    val_start, test_start = lf.split_dates(D)
    tr, va, te = D < val_start, (D >= val_start) & (D < test_start), D >= test_start
    print(f"{len(frames)} companies, {len(X):,} windows | train {tr.sum():,}  validation {va.sum():,}  test {te.sum():,}"
          f" | validation from {str(val_start)[:10]}, test from {str(test_start)[:10]}", flush=True)

    X_train, X_val, X_test, Y_train, Y_val, Y_test = X[tr], X[va], X[te], Y[tr], Y[va], Y[te]
    X_scaler, Y_scaler = StandardScaler(), StandardScaler()                      # fitted on training windows only
    X_train_scaled = X_scaler.fit_transform(X_train.reshape(-1, 5)).reshape(X_train.shape)
    Y_train_scaled = Y_scaler.fit_transform(Y_train)
    X_val_scaled = X_scaler.transform(X_val.reshape(-1, 5)).reshape(X_val.shape); Y_val_scaled = Y_scaler.transform(Y_val)
    X_test_scaled = X_scaler.transform(X_test.reshape(-1, 5)).reshape(X_test.shape); Y_test_scaled = Y_scaler.transform(Y_test)
    T = lambda arr: torch.tensor(arr, dtype=torch.float32)
    X_trainTensor, Y_trainTensor = T(X_train_scaled), T(Y_train_scaled)
    X_valTensor, Y_valTensor, X_testTensor, Y_testTensor = T(X_val_scaled), T(Y_val_scaled), T(X_test_scaled), T(Y_test_scaled)
    trainLoader = DataLoader(TensorDataset(X_trainTensor, Y_trainTensor), batch_size=a.batch, shuffle=True)
    valLoader = DataLoader(TensorDataset(X_valTensor, Y_valTensor), batch_size=2048, shuffle=False)

    # ---- model: your LSTM class, unchanged ----------------------------------------------------------------------
    class LSTM(nn.Module):
        def __init__(self, input_size, hidden_size=128, num_layers=2):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 5)

        def forward(self, x):
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
            out, (hn, cn) = self.lstm(x, (h0, c0))
            prediction = self.fc(out[:, -1, :])
            return prediction

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTM(input_size=5, hidden_size=a.hidden, num_layers=2).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=a.lr)
    config.MODELS.mkdir(exist_ok=True)
    CKPT = config.MODELS / ".lstm_global_resume.pt"
    best_path = config.MODELS / "lstm_global.pt"
    train_losses, val_losses, best_val, start = [], [], float("inf"), 0

    if a.resume and CKPT.exists():
        ck = torch.load(CKPT, map_location=device)
        if ck["n_windows"] != len(X):
            sys.exit("the data changed since the paused run; start again without --resume")
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["opt"])
        train_losses, val_losses, best_val, start = ck["train_losses"], ck["val_losses"], ck["best_val"], ck["epoch"]
        print(f"resuming after epoch {start}", flush=True)
    elif best_path.exists():
        best_path.unlink()          # a fresh run must not mix with an older model

    # ---- training loop: your loop, with validation (not test) deciding the best epoch ---------------------------
    last_epoch_secs = 0.0
    for epoch in range(start, a.epochs):
        if a.time_limit and epoch > start and (time.time() - t0) + last_epoch_secs * 1.1 > a.time_limit:
            torch.save({"model": model.state_dict(), "opt": optimizer.state_dict(), "epoch": epoch, "best_val": best_val,
                        "train_losses": train_losses, "val_losses": val_losses, "n_windows": len(X)}, CKPT)
            print(f"PAUSED after epoch {epoch}/{a.epochs}. Run the same command with --resume to continue.", flush=True)
            return
        e0 = time.time()
        model.train()
        train_running_loss = 0.0
        for xb, yb in trainLoader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad()
            output = model(xb)
            loss = criterion(output, yb)
            loss.backward()
            optimizer.step()
            train_running_loss += loss.item()
        epoch_train_loss = train_running_loss / len(trainLoader)
        train_losses.append(epoch_train_loss)

        model.eval()
        val_running_loss = 0.0
        with torch.no_grad():
            for xb, yb in valLoader:
                xb = xb.to(device); yb = yb.to(device)
                val_running_loss += criterion(model(xb), yb).item() * len(xb)
        epoch_val_loss = val_running_loss / len(X_valTensor)
        val_losses.append(epoch_val_loss)
        print(f"Epoch {epoch + 1}/{a.epochs} Training Loss = {epoch_train_loss:.5f} & Validation Loss = {epoch_val_loss:.5f}", flush=True)
        if epoch_val_loss < best_val:
            best_val = epoch_val_loss
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, best_path)
        last_epoch_secs = time.time() - e0

    # ---- final numbers from the best epoch ----------------------------------------------------------------------
    model.load_state_dict(torch.load(best_path, map_location=device)); model.eval()

    def predict(Xt):
        with torch.no_grad():
            return np.concatenate([model(Xt[i:i + 2048].to(device)).cpu().numpy() for i in range(0, len(Xt), 2048)])

    p_tr, p_va, p_te = predict(X_trainTensor), predict(X_valTensor), predict(X_testTensor)
    Zp_te = Y_scaler.inverse_transform(p_te)                                      # back to log ratios
    metrics = {"r2_train": float(r2_score(Y_train_scaled, p_tr)), "r2_val": float(r2_score(Y_val_scaled, p_va)),
               "r2_test": float(r2_score(Y_test_scaled, p_te)), **lf.diagnostics(Zp_te, Y_test)}
    print("R2 (scaled next-day log ratios)  train %.3f  validation %.3f  test %.3f" %
          (metrics["r2_train"], metrics["r2_val"], metrics["r2_test"]))
    print("test close error: model %.2f%%  vs 'same as yesterday' %.2f%%  | direction right %.1f%% of days" %
          (100 * metrics["close_mape"], 100 * metrics["naive_close_mape"], 100 * metrics["direction_acc"]))
    lf.write_meta(best_path.with_suffix(".json"), xm=X_scaler.mean_, xs=X_scaler.scale_, ym=Y_scaler.mean_, ys=Y_scaler.scale_,
                  symbols=list(frames), val_start=val_start, test_start=test_start, n_windows=len(X), hidden=a.hidden, layers=2,
                  hyper={"epochs": a.epochs, "batch": a.batch, "lr": a.lr, "window": lf.WINDOW},
                  metrics=metrics, history={"train_loss": train_losses, "val_loss": val_losses},
                  data_through=max(df["date"].max() for df in frames.values()))
    CKPT.unlink(missing_ok=True)
    print("saved", best_path, "and", best_path.with_suffix(".json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=25); p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--time-limit", type=float, default=0, help="pause (resumable) before this many seconds")
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
