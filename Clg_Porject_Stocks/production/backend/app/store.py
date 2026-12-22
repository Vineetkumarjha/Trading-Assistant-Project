"""Reading and writing the CSV files. Format matches the original dataset exactly."""
import os
import pandas as pd
from . import config

COLS = ["Date", "Close", "High", "Low", "Open", "Volume"]

def universe() -> pd.DataFrame:
    u = pd.read_csv(config.UNIVERSE)
    u.columns = [c.strip() for c in u.columns]
    return u.rename(columns={"Company Name": "name", "Industry": "sector", "Symbol": "symbol"})[["symbol", "name", "sector"]]

def symbols() -> list[str]:
    return universe()["symbol"].dropna().tolist()

def _read(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)

def read_symbol(sym: str):
    p = config.STOCK_DIR / f"{sym}.csv"
    return _read(p) if p.exists() else None

def read_index():
    return _read(config.INDEX_FILE) if config.INDEX_FILE.exists() else None

def _write(df: pd.DataFrame, path, symbol=None):
    out = df[["date", "close", "high", "low", "open", "volume"]].copy()
    out.columns = COLS
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    if symbol:
        out["symbol"] = symbol
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)          # atomic: readers never see a half-written file

def write_symbol(sym, df): _write(df, config.STOCK_DIR / f"{sym}.csv", sym)
def write_index(df): _write(df, config.INDEX_FILE)

def load_all() -> pd.DataFrame:
    frames = []
    for s in symbols():
        d = read_symbol(s)
        if d is not None and len(d):
            d["symbol"] = s
            frames.append(d)
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)

def rebuild_combined():
    """Keep Dataset/Combined.csv (used by the notebooks) in step with the per-stock files."""
    df = load_all()
    out = df[["date", "close", "high", "low", "open", "volume", "symbol"]].copy()
    out.columns = COLS + ["symbol"]
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    tmp = config.COMBINED.with_suffix(".tmp")
    out.to_csv(tmp, index=False)
    os.replace(tmp, config.COMBINED)
