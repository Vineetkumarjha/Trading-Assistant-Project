"""Train the ranking and volatility models and save them to models/ranker.joblib.

    python -m scripts.train_ranker

Follows Regression_Model.ipynb: chronological 70/15/15 split with a 20-trading-day gap, four targets
(5-day return, 20-day return, 5-day volatility, 20-day volatility). Uses XGBoost if installed, otherwise
scikit-learn's HistGradientBoostingRegressor. Reports R2 and the mean daily rank correlation (rank IC) on
the untouched test period.
"""
import json
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from app import config, features, store
from app.ranking import RANKER_PATH

log = logging.getLogger("train_ranker")

def _model():
    try:
        from xgboost import XGBRegressor
        return "XGBoost", XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                       colsample_bytree=0.8, random_state=42, n_jobs=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        return "HistGradientBoosting", HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=42)

def main():
    feat = features.build(store.load_all())
    counts = feat.groupby("symbol").size()
    feat = feat[feat.symbol.isin(counts[counts >= config.MIN_ROWS_RANKING].index)]
    data = feat.dropna(subset=features.FEATURES + features.TARGETS)
    dates = np.sort(data["date"].unique()); n = len(dates); gap = 20
    train = data[data.date <= dates[int(n * .70)]]
    val = data[(data.date >= dates[int(n * .70) + gap]) & (data.date <= dates[int(n * .85)])]
    test = data[data.date >= dates[int(n * .85) + gap]]
    models, metrics = {}, {}
    for t in features.TARGETS:
        name, m = _model()
        m.fit(train[features.FEATURES], train[t])
        models[t] = m
        pv, pt = m.predict(val[features.FEATURES]), m.predict(test[features.FEATURES])
        ic = (test.assign(p=pt).groupby("date").apply(lambda d: d["p"].corr(d[t], method="spearman"), include_groups=False).mean())
        metrics[t] = {"r2_val": float(r2_score(val[t], pv)), "r2_test": float(r2_score(test[t], pt)), "rank_ic_test": float(ic)}
        log.info("%s: %s", t, metrics[t])
    joblib.dump({"models": models, "features": features.FEATURES, "name": name, "metrics": metrics,
                 "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "split": {"train_end": str(pd.Timestamp(dates[int(n * .70)]).date()),
                           "test_start": str(pd.Timestamp(dates[int(n * .85) + gap]).date())}}, RANKER_PATH)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
