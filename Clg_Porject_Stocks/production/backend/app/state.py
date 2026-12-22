"""In-memory cache of everything the API serves. Rebuilt at start-up and after each sync that adds data."""
import logging
import threading
import pandas as pd
from . import features, ranking, regime, store

log = logging.getLogger("state")
_lock = threading.RLock()
S = {"ready": False}

def refresh():
    with _lock:
        log.info("rebuilding cache ...")
        long_df = store.load_all()
        feat = features.build(long_df)
        meta = store.universe()
        S.update(long=long_df, feat=feat, meta=meta, snap=ranking.snapshot(feat, meta),
                 ranker=ranking.load_ranker(), regime=regime.compute(long_df, store.read_index()),
                 asof=str(long_df.date.max().date()), ready=True)
        log.info("cache ready (data through %s)", S["asof"])

def reload_ranker():
    with _lock:
        S["ranker"] = ranking.load_ranker()
