"""Feature table from the notebook: 9 inputs and 4 targets per stock and day (all windows look backwards;
targets look forward and are never used as inputs)."""
import numpy as np
import pandas as pd

FEATURES = ["return_1D", "return_5D", "return_20D", "rsi_14", "close_SMA20_1", "close_SMA50_1",
            "day_return_volatility_20", "ART14_close", "volume_avgvol"]
TARGETS = ["Y_return5", "Y_return20D", "y_vol_5d", "y_vol_20d"]

def build(long_df: pd.DataFrame) -> pd.DataFrame:
    df = long_df.sort_values(["symbol", "date"]).reset_index(drop=True).copy()
    g = df.groupby("symbol", sort=False)
    c = g["close"]
    df["return_1D"] = c.pct_change()
    df["return_5D"] = c.pct_change(5)
    df["return_20D"] = c.pct_change(20)
    d = c.diff()
    gain, loss = d.clip(lower=0), (-d.clip(upper=0))
    ag = gain.groupby(df["symbol"]).transform(lambda s: s.rolling(14).mean())
    al = loss.groupby(df["symbol"]).transform(lambda s: s.rolling(14).mean())
    df["rsi_14"] = 100 - 100 / (1 + ag / al)
    df["close_SMA20_1"] = df["close"] / c.transform(lambda s: s.rolling(20).mean()) - 1
    df["close_SMA50_1"] = df["close"] / c.transform(lambda s: s.rolling(50).mean()) - 1
    df["day_return_volatility_20"] = g["return_1D"].transform(lambda s: s.rolling(20).std())
    pc = c.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    df["ART14_close"] = tr.groupby(df["symbol"]).transform(lambda s: s.rolling(14).mean()) / df["close"]
    df["volume_avgvol"] = df["volume"] / g["volume"].transform(lambda s: s.rolling(20).mean())
    df["Y_return5"] = c.shift(-5) / df["close"] - 1
    df["Y_return20D"] = c.shift(-20) / df["close"] - 1
    df["y_vol_5d"] = g["return_1D"].transform(lambda s: s.rolling(5).std().shift(-5))
    df["y_vol_20d"] = g["return_1D"].transform(lambda s: s.rolling(20).std().shift(-20))
    return df.replace([np.inf, -np.inf], np.nan)
