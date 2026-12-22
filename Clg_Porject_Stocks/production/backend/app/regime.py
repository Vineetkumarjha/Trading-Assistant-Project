"""Market regime detection (K-Means, 4 clusters) following Unsupervised_Model.ipynb.

Seven market-level features per day: NIFTY distance from its 200-day average, NIFTY 20-day return,
share of stocks above their 50-day average, 10-day advance/decline ratio, NIFTY Garman-Klass volatility,
5/20-day volatility ratio and cross-sectional return dispersion.
K-Means is fitted on days up to REGIME_TRAIN_END only, so labels do not change when new days arrive.
Also (new): the same notebook recipe is applied to EVERY stock (stock_regimes below) so each stock is labelled Bullish Trend,
Bearish Crash, Sideways Chop or Volatile Pullback, and the notebook's Gaussian Mixture gives the market regime a probability.
If data/Dataset/Index/NIFTY50.csv does not exist yet (it is created by the first sync) an equal-weight
index of the stocks stands in for the NIFTY index and the API reports source = "proxy".
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from . import config, store

NAMES = ["Bullish Trend", "Bearish Crash", "Sideways Chop", "Volatile Pullback"]   # codes 0..3
FEATS = ["nifty_dist_sma200", "nifty_ret_20d", "market_breadth_sma50", "advance_decline_ratio_10d",
         "nifty_vol_gk_20d", "nifty_vol_ratio_5_20", "return_dispersion_std"]

def _gk(o, h, l, c):
    return 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2

SFEATS = ["dist_sma200", "ret_20d", "dist_sma50", "up_ratio_10d", "vol_gk_20d", "vol_ratio_5_20", "rel_ret_20d"]
# stock-level twins of the 7 market features: distance from 200-day avg, 20-day return, distance from 50-day avg (in place of the
# market breadth), share of up days in 10 days (advance/decline), Garman-Klass volatility, 5/20-day volatility ratio, and the
# stock's 20-day return minus the average stock's (in place of the cross-sectional dispersion).

def _label(cs: pd.DataFrame) -> dict:
    """The notebook's naming rule. cs has the mean volatility ('vol') and 20-day return ('ret') of each K-Means cluster:
    highest volatility = Bearish Crash; of the rest highest return = Bullish Trend; of the rest lowest volatility = Sideways Chop;
    what is left = Volatile Pullback. Returns {cluster: code}."""
    crash = cs.vol.idxmax()
    rem = [k for k in cs.index if k != crash]
    bull = cs.loc[rem, "ret"].idxmax(); rem.remove(bull)
    side = cs.loc[rem, "vol"].idxmin(); rem.remove(side)
    return {bull: 0, crash: 1, side: 2, rem[0]: 3}

def _probabilities(sc, Xtr, Xlast, train_codes) -> list | None:
    """Notebook's Gaussian Mixture as a soft view of the same four regimes: each component is named after the K-Means regime
    most of its training days belong to; probabilities of components with the same name are added. None if it cannot be fitted."""
    try:
        gm = GaussianMixture(n_components=4, covariance_type="full", reg_covar=1e-3, random_state=42, n_init=5).fit(Xtr)
        comp = gm.predict(Xtr)
        name = {k: int(pd.Series(train_codes[comp == k]).mode().iloc[0]) for k in range(4) if (comp == k).any()}
        pr = gm.predict_proba(Xlast)[0]
        out = [0.0] * 4
        for k, v in name.items():
            out[v] += float(pr[k])
        return [round(v, 4) for v in out]
    except Exception:
        return None

def compute(long_df: pd.DataFrame, index_df) -> dict:
    px = {k: long_df.pivot(index="date", columns="symbol", values=k) for k in ["open", "high", "low", "close"]}
    c = px["close"]
    # keep real trading days only: weekdays where most stocks traded
    c = c[(c.index.dayofweek < 5) & (c.notna().sum(axis=1) >= 0.6 * c.shape[1])]
    ret = c.pct_change(fill_method=None)
    if index_df is not None and len(index_df) > 250:
        ix = index_df.set_index("date")
        common = c.index.intersection(ix.index)
        c, ret, ix = c.loc[common], ret.loc[common], ix.loc[common]
        idx_close, gk_var, source = ix["close"], _gk(ix["open"], ix["high"], ix["low"], ix["close"]), "nifty"
    else:
        idx_close = (1 + ret.mean(axis=1).fillna(0)).cumprod() * 10000
        gk_var = _gk(px["open"].loc[c.index], px["high"].loc[c.index], px["low"].loc[c.index], c).mean(axis=1)
        source = "proxy"
    sma50 = c.rolling(50).mean()
    valid = sma50.notna()
    breadth = ((c > sma50) & valid).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan)
    adv, dec, tot = (ret > 0).sum(axis=1), (ret < 0).sum(axis=1), ret.notna().sum(axis=1)
    ir = idx_close.pct_change(fill_method=None)
    m = pd.DataFrame({
        "nifty_dist_sma200": idx_close / idx_close.rolling(200).mean() - 1,
        "nifty_ret_20d": idx_close.pct_change(20, fill_method=None),
        "market_breadth_sma50": breadth,
        "advance_decline_ratio_10d": ((adv - dec) / tot).rolling(10).mean(),
        "nifty_vol_gk_20d": np.sqrt(gk_var.rolling(20).mean() * 252),
        "nifty_vol_ratio_5_20": ir.rolling(5).std() / ir.rolling(20).std().replace(0, np.nan),
        "return_dispersion_std": ret.std(axis=1),
        "index": idx_close}).replace([np.inf, -np.inf], np.nan).dropna()
    train = m[m.index <= pd.Timestamp(config.REGIME_TRAIN_END)]
    sc = StandardScaler().fit(train[FEATS])
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(sc.transform(train[FEATS]))
    m["cluster"] = km.predict(sc.transform(m[FEATS]))
    cs = m.groupby("cluster").agg(vol=("nifty_vol_gk_20d", "mean"), ret=("nifty_ret_20d", "mean"))
    code = _label(cs)                                          # same rule as the notebook
    m["code"] = m["cluster"].map(code)
    probs = _probabilities(sc, sc.transform(train[FEATS]), sc.transform(m[FEATS].iloc[[-1]]),
                           m.loc[train.index, "code"].to_numpy())
    m["fwd20"] = m["index"].pct_change(20, fill_method=None).shift(-20)

    table = []
    for k in [0, 2, 3, 1]:
        s = m[m.code == k]
        table.append({"code": k, "regime": NAMES[k], "days": int(len(s)),
                      "ret20": float(s.nifty_ret_20d.mean()) if len(s) else None,
                      "dist200": float(s.nifty_dist_sma200.mean()) if len(s) else None,
                      "breadth": float(s.market_breadth_sma50.mean()) if len(s) else None,
                      "fwd20": float(s.fwd20.mean()) if s.fwd20.notna().any() else None})
    last = m.iloc[-1]
    run = m.code != last.code
    since = m.index[run][-1] + pd.Timedelta(days=1) if run.any() else m.index[0]
    since = m.index[m.index >= since][0]
    n_stocks = int(valid.iloc[-1].sum())
    w = m.iloc[::5]
    if w.index[-1] != m.index[-1]:
        w = pd.concat([w, m.iloc[[-1]]])
    return {"source": source, "asof": str(m.index[-1].date()), "names": NAMES,
            "current": {"code": int(last.code), "regime": NAMES[int(last.code)], "since": str(since.date()),
                        "breadth": float(last.market_breadth_sma50), "stocks_above": int(round(last.market_breadth_sma50 * n_stocks)),
                        "stocks_total": n_stocks, "ret20": float(last.nifty_ret_20d), "dist200": float(last.nifty_dist_sma200),
                        "probs": probs},
            "series": {"dates": [str(d.date()) for d in w.index], "regime": [int(x) for x in w.code],
                       "index": [round(float(x), 1) for x in w["index"]]},
            "table": table, "stocks": stock_regimes(long_df)}


def _confirm(codes: np.ndarray, n: int) -> np.ndarray:
    """Switch to a new regime only after it has appeared n days in a row (the switch is dated the day it is confirmed, never
    back-dated). Raw daily labels of a single stock flip a lot near cluster borders (median stretch 3 days, 45% last <= 2 days);
    with n = 3 the median stretch is about 2 weeks and nothing lasts <= 2 days."""
    out = np.empty_like(codes); cur, cand, cnt = codes[0], None, 0
    for i, v in enumerate(codes):
        if v == cur:
            cand, cnt = None, 0
        else:
            cnt = cnt + 1 if v == cand else 1
            cand = v
            if cnt >= n:
                cur, cand, cnt = v, None, 0
        out[i] = cur
    return out

def stock_regimes(long_df: pd.DataFrame) -> dict:
    """Label every stock with one of the four regimes, today and through history (notebook recipe at stock level).
    One K-Means is fitted on all stocks' days up to REGIME_TRAIN_END (scaler fitted there too), so a regime means the same
    thing for every stock and labels do not change when new days arrive."""
    px = {k: long_df.pivot(index="date", columns="symbol", values=k) for k in ["open", "high", "low", "close"]}
    c = px["close"]
    c = c[(c.index.dayofweek < 5) & (c.notna().sum(axis=1) >= 0.6 * c.shape[1])]
    o, h, l = (px[k].loc[c.index] for k in ("open", "high", "low"))
    ret = c.pct_change(fill_method=None)
    ret20 = c.pct_change(20, fill_method=None)
    gk = _gk(o, h, l, c).where((h > 0) & (l > 0) & (o > 0) & (c > 0))
    F = {"dist_sma200": c / c.rolling(200).mean() - 1, "ret_20d": ret20, "dist_sma50": c / c.rolling(50).mean() - 1,
         "up_ratio_10d": np.sign(ret).rolling(10).mean(), "vol_gk_20d": np.sqrt(gk.rolling(20).mean().clip(lower=0) * 252),
         "vol_ratio_5_20": ret.rolling(5).std() / ret.rolling(20).std().replace(0, np.nan),
         "rel_ret_20d": ret20.sub(ret20.mean(axis=1), axis=0)}
    S = pd.concat({k: v.stack() for k, v in F.items()}, axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    S.index.names = ["date", "symbol"]
    S = S.sort_index(level=["symbol", "date"])                         # per stock, oldest first
    dates = S.index.get_level_values("date")
    train = S[dates <= pd.Timestamp(config.REGIME_TRAIN_END)]
    sc = StandardScaler().fit(train[SFEATS])
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(sc.transform(train[SFEATS]))
    S["cluster"] = km.predict(sc.transform(S[SFEATS]))
    code = _label(S.groupby("cluster").agg(vol=("vol_gk_20d", "mean"), ret=("ret_20d", "mean")))
    S["raw"] = S["cluster"].map(code)                                   # the K-Means reading of each day
    S["code"] = np.concatenate([_confirm(g.to_numpy(), config.REGIME_CONFIRM_DAYS)       # the regime shown (confirmed)
                                for _, g in S.groupby(level="symbol", sort=False)["raw"]]) if len(S) else S["raw"]
    S["fwd20"] = ret20.shift(-20).stack().reindex(S.index)
    S["ret1d"] = ret.stack().reindex(S.index)
    S["close"] = c.stack().reindex(S.index)

    summary = []
    for k in [0, 2, 3, 1]:
        s = S[S.code == k]
        summary.append({"code": k, "regime": NAMES[k], "stock_days": int(len(s)), "ret20": float(s.ret_20d.mean()),
                        "dist200": float(s.dist_sma200.mean()), "vol": float(s.vol_gk_20d.mean()),
                        "fwd20": float(s.fwd20.mean()) if s.fwd20.notna().any() else None})
    uni = store.universe().set_index("symbol")
    last_day = dates.max()
    rows = []
    for sym, g in S.groupby(level="symbol"):
        g = g.droplevel("symbol")
        if (last_day - g.index[-1]).days > 7:                      # no recent data: not classified
            continue
        cur = int(g.code.iloc[-1])
        run = g.code.to_numpy() != cur
        n_run = len(g) - (int(np.flatnonzero(run)[-1]) + 1 if run.any() else 0)
        r = g.iloc[-1]
        prev = int(g.code.iloc[-21]) if len(g) > 20 else None
        rows.append({"symbol": sym, "name": str(uni.name.get(sym, sym)), "sector": str(uni.sector.get(sym, "")),
                     "code": cur, "regime": NAMES[cur], "since": str(g.index[len(g) - n_run].date()), "days": int(n_run),
                     "close": round(float(r.close), 2), "ret1d": float(r.ret1d), "ret20": float(r.ret_20d),
                     "dist200": float(r.dist_sma200), "vol": float(r.vol_gk_20d), "prev_code": prev, "raw_code": int(r.raw),
                     "pending": int(r.raw) != cur,
                     "changed": prev is not None and prev != cur})
    for t in summary:
        t["now"] = sum(1 for r in rows if r["code"] == t["code"])
    return {"asof": str(last_day.date()), "names": NAMES, "rows": rows, "summary": summary, "features": SFEATS,
            "train_end": config.REGIME_TRAIN_END, "confirm_days": config.REGIME_CONFIRM_DAYS}
