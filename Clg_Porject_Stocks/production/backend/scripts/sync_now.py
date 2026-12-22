"""Run the data synchronisation once, from the command line.

    python -m scripts.sync_now            # incremental (same as the nightly job)
    python -m scripts.sync_now --full     # re-download all history for every stock
"""
import argparse
import logging
from app import config, db, sync

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="ignore stored data and download everything again")
    a = ap.parse_args()
    db.init()
    if a.full:
        for p in list(config.STOCK_DIR.glob("*.csv")) + [config.INDEX_FILE]:
            p.unlink(missing_ok=True)
    print(sync.run_sync("cli"))
