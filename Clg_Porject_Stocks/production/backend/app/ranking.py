"""Stock ranking. Uses the trained models in models/ranker.joblib when present, otherwise a transparent
factor score (clearly flagged as a placeholder in the API response)."""
import logging
import joblib
import numpy as np
import pandas as pd
from . import config
from .features import FEATURES

log = logging.getLogger("ranking")
RANKER_PATH = config.MODELS / "ranker.joblib"

def load_ranker():
    if RANKER_PATH.exists():
        try:
            return joblib.load(RANKER_PATH)
        except Exception as e:
            log.warning("could not load ranker: %s", e)
    return None

def _z(s):
    return (s - s.mean()) / (s.std(ddof=0) or 1)

def _factor_score(snap: pd.DataFrame, h: int) -> pd.Series:
    z = {k: _z(snap[k]) for k in FEATURES}
    if h == 5:
        return 0.4 * z["close_SMA50_1"] - 0.3 * z["return_5D"] - 0.2 * z["rsi_14"] - 0.3 * z["day_return_volatility_20"]
    return 0.4 * z["close_SMA50_1"] + 0.3 * z["return_20D"] - 0.2 * z["day_return_volatility_20"] - 0.1 * z["rsi_14"]

def snapshot(feat: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Latest complete feature row per stock with enough history, joined to name and sector."""
    counts = feat.groupby("symbol").size()
    ok = counts[counts >= config.MIN_ROWS_RANKING].index
    last = feat[feat.symbol.isin(ok)].dropna(subset=FEATURES).groupby("symbol").tail(1)
    spark = feat[feat.symbol.isin(ok)].groupby("symbol")["close"].apply(lambda s: [round(float(v), 2) for v in s.iloc[-60::2]])
    last = last.merge(meta, on="symbol", how="left")
    last["spark"] = last["symbol"].map(spark)
    return last.reset_index(drop=True)

def rank(snap: pd.DataFrame, horizon: int, ranker) -> tuple[list[dict], dict]:
    h = 5 if horizon == 5 else 20
    s = snap.copy()
    if ranker:
        X = s[ranker["features"]]
        pr = ranker["models"]["Y_return5" if h == 5 else "Y_return20D"].predict(X)
        pv = ranker["models"]["y_vol_5d" if h == 5 else "y_vol_20d"].predict(X)
        s["exp_return"], s["exp_vol"] = pr, np.clip(pv, 0, None)
        s["score"] = _z(pd.Series(pr, index=s.index))
        model = {"name": ranker.get("name", "ranker"), "placeholder": False, "trained_at": ranker.get("trained_at"),
                 "metrics": ranker.get("metrics")}
    else:
        s["score"] = _factor_score(s, h)
        s["exp_return"] = s["score"] * (0.0035 if h == 5 else 0.009)
        s["exp_vol"] = s["day_return_volatility_20"]
        model = {"name": "factor score", "placeholder": True, "trained_at": None, "metrics": None}
    s = s.sort_values("score", ascending=False).reset_index(drop=True)
    rows = []
    for i, r in s.iterrows():
        rows.append({"rank": i + 1, "symbol": r.symbol, "name": r["name"], "sector": r.sector,
                     "close": round(float(r.close), 2), "r1": float(r.return_1D), "r5": float(r.return_5D),
                     "r20": float(r.return_20D), "s20": float(r.close_SMA20_1), "s50": float(r.close_SMA50_1),
                     "v20": float(r.day_return_volatility_20), "atr": float(r.ART14_close), "rsi": float(r.rsi_14),
                     "vr": float(r.volume_avgvol), "score": float(r.score), "exp_return": float(r.exp_return),
                     "exp_vol": float(r.exp_vol), "spark": r.spark})
    return rows, model
