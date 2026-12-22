# NIFTY Research Desk

Dashboard for the AI-Powered Algorithmic Trading Assistant (NIFTY 50). Three pages: **Stock Ranking**, **Regime Detection**, **Price Forecast**.
For research and learning only. Not investment advice.

```
Clg_Porject_Stocks/
├── Dataset/                     your CSVs (Data/, ind_nifty50list.csv); Index/ and Combined.csv are created by the sync
└── production/
    ├── backend/                 FastAPI app (serves the API and the frontend)
    │   ├── app/
    │   │   ├── main.py          API routes + start-up
    │   │   ├── sync.py          daily data synchronisation (Yahoo Finance -> CSV)
    │   │   ├── scheduler.py     runs the sync every day at 00:00 (APScheduler)
    │   │   ├── features.py      9 features + 4 targets (from your notebook)
    │   │   ├── ranking.py regime.py   ranking / K-Means regimes
    │   │   ├── forecast.py      LSTM inference in NumPy (no PyTorch needed to serve), cached
    │   │   ├── lstm_features.py scale-free windows, shared by training and serving
    │   │   └── store.py db.py state.py config.py
    │   ├── scripts/             sync_now.py, train_ranker.py, train_lstm.py (ONE model for all companies)
    │   ├── models/              lstm_global.pt + .json (trained), lstm_JIOFIN.* (legacy fallback), ranker.joblib once trained
    │   ├── tests/               pytest (no internet needed)
    │   └── run.bat run.sh train.bat train.sh
    └── frontend/                index.html, css/styles.css, js/api.js, js/app.js
```

## Run it

Python 3.10 or newer. From `production/`:

```
cd backend
./run.sh          # Linux / macOS      (Windows: run.bat)
```
Then open http://localhost:8000. The first start takes a little longer: it catches up the data (see below) and trains the ranking model in the background.

Manual start: `pip install -r requirements.txt` then `uvicorn app.main:app --port 8000`. Docker: `docker compose up --build` from the project folder (not tested here).

## Daily synchronisation (00:00)

While the backend is running, APScheduler runs `sync.run_sync` **every day at 00:00 Asia/Kolkata**. For each of the 50 stocks and the NIFTY 50 index (`^NSEI`) it:

1. reads the last stored date and downloads from 7 days earlier up to today (`yfinance`, 3 retries with back-off),
2. compares the overlapping days with what is stored. Yahoo prices are split/dividend adjusted, so if they differ the stock's whole history is downloaded again (avoids a jump in the series),
3. cleans the new rows (no empty values, close > 0, high ≥ low, no unfinished candle for today),
4. merges, removes duplicate dates and writes the CSV atomically,
5. rebuilds `Dataset/Combined.csv` (for your notebooks) and refreshes the dashboard data.

One failing stock never stops the others; the run is then marked *partial*. Every run is logged in SQLite (`data/app.db`) and shown in the sidebar and top bar, with a **Sync now** button.

**If the computer is off at midnight**, the job runs at the next start-up (`SYNC_CATCH_UP=1`). At 00:00 the latest data is the previous trading day's close.

Run it without the web app (for a server cron job or Windows Task Scheduler):
```
python -m scripts.sync_now            # same as the nightly job
python -m scripts.sync_now --full     # download everything again
# crontab:  0 0 * * *  cd /path/to/backend && .venv/bin/python -m scripts.sync_now   (set SYNC_ENABLED=0 for the web app then)
```

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SYNC_ENABLED` | `1` | `0` turns the built-in scheduler off |
| `SYNC_HOUR`, `SYNC_MINUTE` | `0`, `0` | time of the daily run |
| `TZ_NAME` | `Asia/Kolkata` | time zone of that time |
| `SYNC_CATCH_UP` | `1` | run at start-up if today's run was missed |
| `ADMIN_TOKEN` | empty | if set, "Sync now" needs this token |
| `AUTO_TRAIN_RANKER` | `1` | train the ranking model in the background if it does not exist |
| `REGIME_TRAIN_END` | `2023-06-30` | K-Means is fitted on days up to this date only |

## API

`GET /api/ranking?horizon=5|20` · `GET /api/regime` · `GET /api/forecast` · `GET /api/forecast/{symbol}` · `GET /api/sync/status` · `POST /api/sync/run` · `GET /api/health` (also reports the deployed LSTM). Interactive docs: http://localhost:8000/docs

## What is real, and what to know

- **Data, features and regimes** use your files. Your saved `BestParam.pt` (JIOFIN-only model) is kept as `models/lstm_JIOFIN.pt`, a fallback used only if `lstm_global.pt` is missing; a test reproduces its R² of 0.66.
- **Ranking model:** `python -m scripts.train_ranker` (also started automatically) trains XGBoost, or scikit-learn if XGBoost is missing, with your chronological split and 20-day gap. Until it finishes the page shows a simple factor score and says so. On the test period the rank correlation for future *return* is about 0.01, which is essentially no skill. The volatility models do have skill (R² about 0.14 to 0.20). Say this plainly in your report.
- **Regimes:** before the first sync there is no NIFTY index file, so an equal-weight index of your stocks is used (the page says so). After the first sync the real `^NSEI` data is used.
- **LSTM forecasts (one model for all stocks):** `models/lstm_global.pt` is trained on all 50 companies together, so every stock has a forecast and new daily data needs no retraining. To make one set of weights work for companies with very different prices, each 30-day window is expressed relative to itself (log of price / last close; log of volume / mean volume, clipped) and the output is converted back to rupees (`app/lstm_features.py`, used by both training and serving). Model, scaler, optimiser and loop are those of your `deepLearningPart.ipynb` (30-day window, 2-layer LSTM hidden 128, Adam 1e-3, MSE, batch 32, 25 epochs). Split by calendar date for all stocks together: first 70% of days train, next 10% validation (picks the best epoch; the included weights are epoch 8), last 20% test (reported only). **Result on the test days (2024-07-02 onwards): next-day close error 1.19% vs 1.18% for “same as yesterday”, direction right 49.4% of days: no better than the naive guess.** Retrain with `train.bat` / `./train.sh` or the notebook `Stocks/deepLearningPart_AllCompanies.ipynb`; the API reloads the new files by itself. If `lstm_global.pt` is missing, the old per-stock `lstm_JIOFIN.pt` is served for JIOFIN only.
- The LSTM's next-day close error is larger than the naive "same as yesterday" guess; the page shows both numbers.

## Regime detection

- **Market regime** follows `Unsupervised_Model.ipynb`: 7 market features, `StandardScaler` and K-Means (k = 4) fitted on days up to `REGIME_TRAIN_END`, your cluster-naming rule. New: your Gaussian Mixture gives the confidence of today's regime (shown as a bar).
- **Stocks by regime (new table on the Regime page):** the same recipe applied to every stock, so each stock is Bullish Trend, Bearish Crash, Sideways Chop or Volatile Pullback. The 7 market features are replaced by single-stock twins (see `SFEATS` in `app/regime.py`); one pooled model, so a regime means the same for every stock. The table shows the regime, how long the stock has been in it, close, 1-day and 20-day change, distance from the 200-day average, volatility, and its regime 20 days ago. Click the four count boxes to filter, click headings to sort.
- **Confirmation rule:** a stock switches regime only after the new regime holds `REGIME_CONFIRM_DAYS` (default 3) days in a row. Without it 14% of stock-days changed label from one day to the next and 45% of stretches lasted 2 days or less; with it 5% change and none last 2 days or less. A stock whose raw reading differs from its confirmed regime shows "today's reading: ..." under the label.
- The regime is context, not a forecast: stocks labelled Bearish Crash have on average bounced afterwards (mostly the March 2020 fall, a small sample); "Sideways Chop" is the calmest group and can still be mildly rising.
- Companion notebook: `Stocks/Unsupervised_Model_Stocks.ipynb` (ends by checking its table equals the app's).
- The real NIFTY index file is created by the first sync; until then an equal-weight index of the stocks stands in for it (the page says so).

## Production notes

- **Run ONE worker** (`uvicorn ... --port 8000`, no `--workers N`): the 00:00 sync and the in-memory cache live inside the process.
- Set `ADMIN_TOKEN` so only you can press "Sync now". `run.bat` binds `0.0.0.0` (reachable from your network); use `--host 127.0.0.1` for this PC only.
- Keep `Dataset/` and `backend/data/app.db` on persistent storage (the compose file uses volumes) and back them up.
- The sync keeps prices fresh and the forecast always uses the latest 30 days; the **weights** stay as trained. Retrain now and then (for example monthly) with `train.bat`.
- `/api/health` returns the data date and the deployed model (kind, trained_at, test error); point an uptime check at it.
- A forecast is computed once per stock and data day, then served from cache (about 250 ms first, about 10 ms after).

## Not verified here

- The live `yfinance` download (the build environment could not reach Yahoo Finance; tests use a fake downloader) and the real `^NSEI` regime dates still need a first real run on your machine.
- `run.bat`, `train.bat` and the Docker files were not run on Windows / Docker here. The Python they call was: the app was started with uvicorn on your real data and queried over HTTP, and training was run for the full 25 epochs.

Tests: `cd backend && python -m pytest -q` (16 tests; the two that need PyTorch are skipped if it is not installed).
