"""Daily data synchronisation: pull new prices from Yahoo Finance and merge them into the CSV store.

For every stock (and the NIFTY 50 index) the job
  1. finds the last stored date,
  2. downloads from a few days earlier (overlap) up to today,
  3. compares the overlap with what is stored. Yahoo prices are split/dividend adjusted, so when
     they differ the whole history of that stock is downloaded again to avoid a jump in the series,
  4. cleans the new rows (no NaN, close > 0, high >= low, no partial candle for today),
  5. merges, removes duplicate dates and writes the file atomically.
One failing stock never stops the others. Every run is logged in SQLite (see db.py).
"""
import logging
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from . import config, db, store

log = logging.getLogger("sync")
_lock = threading.Lock()

def ist_now() -> datetime:
    return datetime.now(ZoneInfo(config.TZ_NAME))

def yahoo_ticker(symbol: str) -> str:
    return symbol + ".NS"

def fetch_history(ticker: str, start: str, end: str, retries: int = 3) -> pd.DataFrame:
    """Download daily candles. Returns columns date, open, high, low, close, volume (may be empty)."""
    import yfinance as yf  # imported here so the rest of the app works without it
    last = None
    for attempt in range(retries):
        try:
            h = yf.Ticker(ticker).history(start=start, end=end, interval="1d", auto_adjust=True)
            if h is None or h.empty:
                return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
            h = h.reset_index()
            h.columns = [str(c).strip().lower() for c in h.columns]
            h["date"] = pd.to_datetime(h["date"]).dt.tz_localize(None).dt.normalize()
            return h[["date", "open", "high", "low", "close", "volume"]]
        except Exception as e:  # network error, rate limit ...
            last = e
            time.sleep(2 ** attempt * 2)   # back-off: 2s, 4s, 8s
    raise RuntimeError(f"download failed for {ticker}: {last}")

def clean(new: pd.DataFrame) -> pd.DataFrame:
    if new.empty:
        return new
    n = new.dropna(subset=["open", "high", "low", "close"]).copy()
    n = n[(n.close > 0) & (n.high >= n.low) & (n.volume >= 0)]
    n = n.drop_duplicates("date", keep="last")
    now = ist_now()
    if now.hour < config.MARKET_CLOSE_HOUR:          # today's candle is not final yet
        n = n[n.date < pd.Timestamp(now.date())]
    return n.sort_values("date").reset_index(drop=True)

def _drifted(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    m = old[["date", "close"]].merge(new[["date", "close"]], on="date", suffixes=("_o", "_n"))
    if len(m) < 3:
        return False
    return float(((m.close_n - m.close_o).abs() / m.close_o).median()) > config.DRIFT_TOL

def sync_one(name, ticker, reader, writer, fetch) -> dict:
    """Sync one series. Returns {'name','status','added','through','note'}."""
    end = (ist_now().date() + timedelta(days=1)).isoformat()
    old = reader()
    stored = 0 if old is None else len(old)
    note = ""
    if old is None or old.empty:
        start, old = config.HISTORY_START, None
    else:
        start = (old.date.max() - timedelta(days=config.OVERLAP_DAYS)).date().isoformat()
    new = fetch(ticker, start, end)
    if old is not None and not new.empty and _drifted(old, new):
        note = "prices re-adjusted: full history downloaded"
        new, old = fetch(ticker, config.HISTORY_START, end), None
    new = clean(new)
    if old is None:
        merged, added = new, len(new) - stored
    else:
        merged = pd.concat([old[["date", "open", "high", "low", "close", "volume"]], new], ignore_index=True)
        merged = merged.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        added = len(merged) - len(old)
    if merged.empty:
        return dict(name=name, status="failed", added=0, through=None, note="no data returned")
    if added > 0 or note:
        writer(merged)
    return dict(name=name, status="ok", added=max(added, 0), through=str(merged.date.max().date()), note=note)

def run_sync(trigger="schedule", fetch=fetch_history, after=None) -> dict:
    """Sync every stock + index. `after` is called with no arguments when new data was written."""
    if not _lock.acquire(blocking=False):
        return {"status": "skipped", "message": "a sync is already running"}
    run_id = db.start_run(trigger)
    results, rows = [], 0
    try:
        log.info("sync started (%s)", trigger)
        jobs = [(s, yahoo_ticker(s), (lambda s=s: store.read_symbol(s)), (lambda d, s=s: store.write_symbol(s, d)))
                for s in store.symbols()]
        jobs.append(("NIFTY50", config.INDEX_TICKER, store.read_index, store.write_index))
        for name, ticker, reader, writer in jobs:
            try:
                results.append(sync_one(name, ticker, reader, writer, fetch))
            except Exception as e:
                log.warning("%s failed: %s", name, e)
                results.append(dict(name=name, status="failed", added=0, through=None, note=str(e)[:200]))
            time.sleep(config.REQUEST_PAUSE if fetch is fetch_history else 0)
        ok = [r for r in results if r["status"] == "ok"]
        bad = [r for r in results if r["status"] != "ok"]
        rows = sum(r["added"] for r in ok)
        through = max((r["through"] for r in ok if r["through"]), default=None)
        status = "ok" if not bad else ("partial" if ok else "failed")
        msg = "; ".join(f"{r['name']}: {r['note']}" for r in bad[:8]) or "all symbols synced"
        if rows:
            store.rebuild_combined()
            if after:
                after()
        db.finish_run(run_id, status, len(ok), len(bad), rows, through, msg)
        log.info("sync finished: %s, %d new rows, %d failed", status, rows, len(bad))
        return dict(status=status, rows_added=rows, failed=[r["name"] for r in bad], data_through=through)
    except Exception as e:
        log.exception("sync crashed")
        db.finish_run(run_id, "failed", 0, 0, rows, None, str(e)[:300])
        return {"status": "failed", "message": str(e)}
    finally:
        _lock.release()
