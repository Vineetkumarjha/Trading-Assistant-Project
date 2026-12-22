"""Central settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
# The data folder is YOUR project's Dataset/ (two levels above backend/), so the notebooks in Stocks/ and the app share
# one set of CSV files. Override with DATASET_DIR=...; falls back to backend/data/Dataset if there is no project folder.
_PROJECT_DATASET = BASE.parents[1] / "Dataset"
DATASET = Path(os.getenv("DATASET_DIR") or (_PROJECT_DATASET if (_PROJECT_DATASET / "Data").is_dir() else DATA / "Dataset"))
STOCK_DIR = DATASET / "Data"                  # one CSV per stock: Date,Close,High,Low,Open,Volume,symbol
COMBINED = DATASET / "Combined.csv"           # rebuilt after each sync (your notebooks read this)
UNIVERSE = DATASET / "ind_nifty50list.csv"
INDEX_FILE = DATASET / "Index" / "NIFTY50.csv"  # created by the first sync (Yahoo: ^NSEI)
INDEX_TICKER = "^NSEI"
MODELS = BASE / "models"
DB_PATH = DATA / "app.db"
FRONTEND = BASE.parent / "frontend"
PROJECT = BASE.parents[1]                     # Clg_Porject_Stocks/ (notebooks live in PROJECT / "Stocks")

# ---- daily synchronisation -------------------------------------------------
TZ_NAME = os.getenv("TZ_NAME", "Asia/Kolkata")
SYNC_ENABLED = os.getenv("SYNC_ENABLED", "1") == "1"
SYNC_HOUR = int(os.getenv("SYNC_HOUR", "0"))        # 00:00 ...
SYNC_MINUTE = int(os.getenv("SYNC_MINUTE", "0"))    # ... in TZ_NAME
SYNC_CATCH_UP = os.getenv("SYNC_CATCH_UP", "1") == "1"  # run at start-up if today's 00:00 run was missed
HISTORY_START = "2015-01-01"
OVERLAP_DAYS = 7          # re-download this many days to detect price re-adjustments
DRIFT_TOL = 0.002         # median relative close difference that triggers a full re-download
MARKET_CLOSE_HOUR = 16    # today's candle is dropped if the sync runs before this hour (partial candle)
REQUEST_PAUSE = 0.4       # seconds between Yahoo requests
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")  # if set, POST /api/sync/run needs header X-Admin-Token

# ---- modelling -------------------------------------------------------------
MIN_ROWS_RANKING = 1000   # stocks with shorter history (e.g. JIOFIN) are not ranked
REGIME_TRAIN_END = os.getenv("REGIME_TRAIN_END", "2023-06-30")  # K-Means is fitted on days up to here only
REGIME_CONFIRM_DAYS = int(os.getenv("REGIME_CONFIRM_DAYS", "3"))   # a stock changes regime only after the new regime holds this many days in a row
AUTO_TRAIN_RANKER = os.getenv("AUTO_TRAIN_RANKER", "1") == "1"  # train ranker in background if missing
