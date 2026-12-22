"""LSTM price forecast. Inference runs in plain NumPy, so PyTorch is NOT needed to serve forecasts.

Preferred: ONE global model for all stocks (trained by scripts/train_lstm.py), two files in models/:
  lstm_global.pt    PyTorch state_dict (2-layer LSTM, 30-day window, scale-free inputs, see lstm_features.py)
  lstm_global.json  scaler values, test start date
Legacy: per-stock files lstm_XYZ.pt / lstm_XYZ.json (raw-price model). Used only while no global model exists.
"""
import collections
import json
import pickle
import zipfile
import numpy as np
import pandas as pd
from . import config, lstm_features as lf, store

WINDOW = 30
_cache = {}        # loaded weights
_memo = {}         # finished forecasts, valid until the stock gets a new day of data or the model file changes
_MEMO_MAX = 256

class _Storage:
    def __init__(self, key): self.key = key

def load_state_dict(path) -> dict:
    """Read a torch checkpoint (zip + pickle) without importing torch."""
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                def rebuild(st, off, size, stride, *a):
                    n = int(np.prod(size)) if len(size) else 1
                    raw = np.frombuffer(z.read(f"{root}/data/{st.key}"), dtype=np.float32)
                    return raw[off:off + n].reshape(size).copy()
                return rebuild
            if name == "OrderedDict":
                return collections.OrderedDict
            if name.endswith("Storage"):
                return np.float32
            return super().find_class(mod, name)
        def persistent_load(self, pid):
            return _Storage(pid[2])

    return U(z.open(f"{root}/data.pkl")).load()

def _sig(x): return 1 / (1 + np.exp(-x))

def lstm_forward(sd, X, hidden=128, layers=2):
    B, T, _ = X.shape
    h = [np.zeros((B, hidden)) for _ in range(layers)]
    c = [np.zeros((B, hidden)) for _ in range(layers)]
    for t in range(T):
        inp = X[:, t]
        for l in range(layers):
            g = (inp @ sd[f"lstm.weight_ih_l{l}"].T + sd[f"lstm.bias_ih_l{l}"]
                 + h[l] @ sd[f"lstm.weight_hh_l{l}"].T + sd[f"lstm.bias_hh_l{l}"])
            i, f, gg, o = np.split(g, 4, axis=1)
            c[l] = _sig(f) * c[l] + _sig(i) * np.tanh(gg)
            h[l] = _sig(o) * np.tanh(c[l])
            inp = h[l]
    return h[-1] @ sd["fc.weight"].T + sd["fc.bias"]

def has_global() -> bool:
    return (config.MODELS / "lstm_global.pt").exists() and (config.MODELS / "lstm_global.json").exists()

def trained_symbols() -> list[str]:
    """Symbols a forecast is available for: every stock if the global model exists, else the per-stock files."""
    if has_global():
        return sorted(store.symbols())
    return sorted(p.stem.replace("lstm_", "") for p in config.MODELS.glob("lstm_*.pt")
                  if p.with_suffix(".json").exists())

def model_info() -> dict:
    """What is deployed: used by /api/health and shown on the Forecast page."""
    if not has_global():
        return {"kind": "per-stock" if trained_symbols() else "none", "symbols": len(trained_symbols())}
    meta, path = json.loads((config.MODELS / "lstm_global.json").read_text()), config.MODELS / "lstm_global.pt"
    m = meta.get("metrics", {})
    return {"kind": "global", "symbols": len(meta.get("symbols", [])), "trained_at": meta.get("trained_at"),
            "data_through": meta.get("data_through"), "test_start": meta.get("test_start"), "weights_file": path.name,
            "test_close_mape": m.get("close_mape"), "test_naive_close_mape": m.get("naive_close_mape"),
            "test_direction_acc": m.get("direction_acc")}

def _load(name):
    path = config.MODELS / f"lstm_{name}.pt"
    key = (name, path.stat().st_mtime)                    # reload automatically after re-training
    if key not in _cache:
        meta = json.loads(path.with_suffix(".json").read_text())
        _cache[key] = (load_state_dict(path), meta)
    return _cache[key]

def _forward_global(sd, meta, W):
    """W: raw windows (N, 30, 5) -> predicted next-day open/high/low/close/volume (N, 5)."""
    sc = {k: np.array(v, dtype=np.float32) for k, v in meta["scaler"].items()}
    Z = lstm_forward(sd, (lf.encode_x(W) - sc["xm"]) / sc["xs"],
                     hidden=meta.get("hidden", 128), layers=meta.get("layers", 2)) * sc["ys"] + sc["ym"]
    return lf.decode(Z, W)

def predict(sym: str, df: pd.DataFrame) -> dict:
    """df: price history for sym (date, open, high, low, close, volume), oldest first. Cached per stock / data day / model file."""
    use_global = has_global()
    path = config.MODELS / ("lstm_global.pt" if use_global else f"lstm_{sym}.pt")
    key = (str(path), path.stat().st_mtime_ns, sym, str(df["date"].iloc[-1]), len(df))
    if key not in _memo:
        if len(_memo) >= _MEMO_MAX:
            _memo.clear()
        _memo[key] = _predict(sym, df, use_global)
    return _memo[key]

def _predict(sym: str, df: pd.DataFrame, use_global: bool) -> dict:
    sd, meta = _load("global" if use_global else sym)
    F = df[lf.COLS].values.astype(np.float64)
    def pick(tdates):                       # which days are shown: test days, or the latest 60 if the stock is too new
        m = (tdates >= pd.Timestamp(meta["test_start"])).values
        if m.sum() >= 20:
            return m, False
        m = np.zeros(len(tdates), bool); m[-60:] = True
        return m, True

    if use_global:                          # only the displayed days are scored: ~5x less work than the whole history
        W, Y, td = lf.raw_windows(df)
        tdates = pd.Series(td)
        mask, in_sample = pick(tdates)
        act, prd = Y[mask], _forward_global(sd, meta, W[mask])
        nxt = _forward_global(sd, meta, F[-WINDOW:][None])
    else:
        sc = {k: np.array(v, dtype=np.float32) for k, v in meta["scaler"].items()}
        F = F.astype(np.float32)
        X = np.stack([F[i:i + WINDOW] for i in range(len(F) - WINDOW)])
        Y = F[WINDOW:]
        tdates = df["date"].iloc[WINDOW:].reset_index(drop=True)
        mask, in_sample = pick(tdates)
        act = Y[mask]
        prd = (lstm_forward(sd, (X[mask] - sc["xm"]) / sc["xs"]) * sc["ys"] + sc["ym"])
        nxt = lstm_forward(sd, (F[-WINDOW:][None] - sc["xm"]) / sc["xs"]) * sc["ys"] + sc["ym"]
    r2_test = float(np.mean([1 - ((((act[:, j] - prd[:, j]) ** 2).sum()) / (((act[:, j] - act[:, j].mean()) ** 2).sum())) for j in range(5)]))
    a, p = act[:, 3], prd[:, 3]
    last = F[-1]
    return {"trained": True, "model": "global" if use_global else "per-stock", "asof": str(df.date.iloc[-1].date()),
            "hist": [round(float(v), 2) for v in F[-40:, 3]],
            "last": dict(zip(lf.COLS, [round(float(v), 2) for v in last])),
            "next": dict(zip(lf.COLS, [round(float(v), 2) for v in nxt[0]])),
            "metrics": {"r2_train": meta.get("r2_train"), "r2_test": r2_test, "in_sample": in_sample,
                        "mape": float(np.mean(np.abs(p - a) / a)),
                        "naive_mape": float(np.mean(np.abs(a[1:] - a[:-1]) / a[1:])), "n_test": int(mask.sum())},
            "test": {"dates": [str(pd.Timestamp(d).date()) for d in tdates[mask]], "actual": [round(float(v), 2) for v in a],
                     "pred": [round(float(v), 2) for v in p]}}
