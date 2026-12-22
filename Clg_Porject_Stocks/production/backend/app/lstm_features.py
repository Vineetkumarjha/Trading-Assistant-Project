"""Scale-free windows for ONE LSTM shared by all stocks (NumPy/pandas only, no PyTorch).

Used by BOTH scripts/train_lstm.py and app/forecast.py, so training and serving cannot drift apart.

Why: a price of 300 (JIOFIN) and a price of 40,000 (MRF-like stocks) cannot share one scaler. Every 30-day window is
therefore expressed relative to itself:
  open/high/low/close -> log(price / last close of the window)
  volume              -> log((volume + 1) / (mean volume of the window + 1)), clipped to +-3
The target (next day's open/high/low/close/volume) is encoded with the same two reference numbers
(last close, mean volume), and converted back to rupees / shares with `decode`.
"""
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOW = 30
VOL_CLIP = 3.0   # log volume ratio limited to +-3 (about 20x): zero-volume special sessions would otherwise give -15
COLS = ["open", "high", "low", "close", "volume"]


def raw_windows(df: pd.DataFrame, window: int = WINDOW):
    """df: one stock (date, open, high, low, close, volume), oldest first.
    Returns W (N, window, 5) raw inputs, Y (N, 5) raw next-day values, d (N,) date of each target day."""
    A = df[COLS].to_numpy(dtype=np.float64)
    if len(A) <= window:
        return (np.empty((0, window, 5)), np.empty((0, 5)), np.empty(0, dtype="datetime64[ns]"))
    W = sliding_window_view(A, (window, 5))[:, 0][:-1]          # windows ending one day before each target
    return W, A[window:], df["date"].to_numpy()[window:]


def refs(W: np.ndarray):
    """The two numbers a window is measured against: its last close and its mean volume."""
    return W[:, -1, 3], W[:, :, 4].mean(axis=1)


def encode_x(W: np.ndarray) -> np.ndarray:
    ref, vref = refs(W)
    X = np.empty(W.shape, dtype=np.float64)
    X[..., :4] = np.log(np.clip(W[..., :4], 1e-6, None) / ref[:, None, None])
    X[..., 4] = np.clip(np.log((W[..., 4] + 1) / (vref[:, None] + 1)), -VOL_CLIP, VOL_CLIP)
    return X.astype(np.float32)


def encode_y(Y: np.ndarray, W: np.ndarray) -> np.ndarray:
    ref, vref = refs(W)
    Z = np.empty(Y.shape, dtype=np.float64)
    Z[:, :4] = np.log(np.clip(Y[:, :4], 1e-6, None) / ref[:, None])
    Z[:, 4] = np.clip(np.log((Y[:, 4] + 1) / (vref + 1)), -VOL_CLIP, VOL_CLIP)
    return Z.astype(np.float32)


def decode(Z: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Model output (log ratios) -> open/high/low/close in rupees and volume in shares."""
    ref, vref = refs(W)
    Z = Z.astype(np.float64)
    out = np.empty_like(Z)
    out[:, :4] = ref[:, None] * np.exp(Z[:, :4])
    out[:, 4] = (vref + 1) * np.exp(Z[:, 4]) - 1
    return out


def build_dataset(frames: dict, window: int = WINDOW):
    """frames: {symbol: DataFrame}. Returns encoded X (N,window,5), Y (N,5), target dates (N,), symbol of each row (N,)."""
    xs, ys, ds, ss = [], [], [], []
    for sym, df in frames.items():
        W, Y, d = raw_windows(df, window)
        if len(W) == 0:
            continue
        xs.append(encode_x(W)); ys.append(encode_y(Y, W)); ds.append(d); ss.append(np.full(len(W), sym))
    if not xs:
        raise ValueError("no stock has enough history")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ds), np.concatenate(ss)


def split_dates(dates: np.ndarray, train=0.70, val=0.10):
    """Chronological split by CALENDAR DATE, shared by all stocks (so no stock's future leaks into another's past).
    Returns (val_start, test_start): train < val_start <= val < test_start <= test."""
    u = np.unique(dates)
    return u[int(len(u) * train)], u[int(len(u) * (train + val))]


def write_meta(path, *, xm, xs, ym, ys, symbols, val_start, test_start, n_windows, hidden, layers, hyper,
               metrics, history, data_through):
    """Write the .json that sits next to lstm_global.pt. Used by scripts/train_lstm.py AND the notebook, so both
    produce exactly the file app/forecast.py reads."""
    meta = {"model": "global", "window": WINDOW, "hidden": hidden, "layers": layers, "symbols": sorted(symbols),
            "val_start": str(val_start)[:10], "test_start": str(test_start)[:10], "n_windows": int(n_windows),
            "data_through": str(data_through)[:10], "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hyper": hyper, "r2_train": metrics.get("r2_train"), "metrics": metrics, "history": history,
            "scaler": {"xm": [float(v) for v in xm], "xs": [float(v) for v in xs],
                       "ym": [float(v) for v in ym], "ys": [float(v) for v in ys]}}
    with open(path, "w") as f:
        json.dump(meta, f)
    return meta


def diagnostics(Zp: np.ndarray, Za: np.ndarray) -> dict:
    """Honest next-day close metrics in plain terms. Zp / Za: predicted / actual log ratios (open, high, low, close, vol).
    Both are measured against the window's last close, so no prices are needed:
      model error = |exp(zp - za) - 1|;  'same as yesterday' error = |exp(-za) - 1|."""
    zp, za = Zp[:, 3].astype(np.float64), Za[:, 3].astype(np.float64)
    return {"close_mape": float(np.mean(np.abs(np.exp(zp - za) - 1))),
            "naive_close_mape": float(np.mean(np.abs(np.exp(-za) - 1))),
            "direction_acc": float(np.mean(np.sign(zp) == np.sign(za)))}
