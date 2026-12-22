"""Tiny SQLite log of synchronisation runs."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from . import config

@contextmanager
def conn():
    config.DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()

def init():
    with conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS sync_runs(
            id INTEGER PRIMARY KEY AUTOINCREMENT, trigger TEXT, started_at TEXT, finished_at TEXT,
            status TEXT, symbols_ok INTEGER, symbols_failed INTEGER, rows_added INTEGER,
            data_through TEXT, message TEXT)""")
        # a run left "running" by a crash can never finish
        c.execute("UPDATE sync_runs SET status='failed', message='interrupted' WHERE status='running'")

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def start_run(trigger):
    with conn() as c:
        return c.execute("INSERT INTO sync_runs(trigger,started_at,status) VALUES(?,?,?)",
                         (trigger, now(), "running")).lastrowid

def finish_run(run_id, status, ok, failed, rows, through, message):
    with conn() as c:
        c.execute("""UPDATE sync_runs SET finished_at=?,status=?,symbols_ok=?,symbols_failed=?,
                     rows_added=?,data_through=?,message=? WHERE id=?""",
                  (now(), status, ok, failed, rows, through, message, run_id))

def recent(n=10):
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM sync_runs ORDER BY id DESC LIMIT ?", (n,))]

def last_success():
    with conn() as c:
        r = c.execute("SELECT * FROM sync_runs WHERE status IN ('ok','partial') ORDER BY id DESC LIMIT 1").fetchone()
        return dict(r) if r else None
