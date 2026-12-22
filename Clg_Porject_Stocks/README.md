# Clg_Porject_Stocks

Your project, unchanged, with the production app and one LSTM for all companies added.

```
Clg_Porject_Stocks/
├── Dataset/                     YOUR data (the app reads and updates these same CSV files)
├── Stocks/
│   ├── deepLearningPart.ipynb               YOUR notebook, untouched (one model per company)
│   ├── deepLearningPart_AllCompanies.ipynb  NEW: your notebook extended to ONE model for all companies
│   ├── Unsupervised_Model_Stocks.ipynb      NEW: your regime recipe applied to every stock (table: who is bullish / bearish / sideways / pullback)
│   ├── Regression_Model.ipynb, Unsupervised_Model.ipynb, BestParam.pt   untouched
└── production/                  NEW: the web app (FastAPI backend + dashboard) - see production/README.md
    └── backend/models/lstm_global.pt + .json     the trained all-company model, already included
```

## Run it (Windows)
1. Install Python 3.10+ (tick "Add Python to PATH").
2. Double-click `production\backend\run.bat`, then open http://localhost:8000
   (Linux/macOS: `production/backend/run.sh`; Docker: `docker compose up --build` in this folder.)

The Forecast page now works for **every** company with the one included model. No per-company training.

## Regime Detection page
The market regime (your notebook, plus the Gaussian-mixture confidence) and a table of all 50 stocks, each labelled Bullish Trend, Bearish Crash,
Sideways Chop or Volatile Pullback. Click the count boxes to filter, click column headings to sort. A stock changes regime only after the new one holds 3 days in a row.

## Retrain the one model
* Notebook: open `Stocks/deepLearningPart_AllCompanies.ipynb`, Run All. Its last cell copies the result into the app.
* Or double-click `production\backend\train.bat` (same model, same settings, installs PyTorch if missing).
Either way the running app picks up the new files by itself.

## What the included model actually achieves (test = 2024-07-02 onwards, all 50 companies pooled)
| | Model | "Tomorrow = today" |
|---|---|---|
| Next-day close error | 1.19 % | 1.18 % |
| Up/down direction right | 49.4 % | |

It matches the naive guess but does not beat it, and it does not predict direction. That is the normal outcome for next-day prices
from past prices alone; report it as such. Your old JIOFIN R² of 0.66 was measured on raw price levels, where almost any model scores high
because today's price is close to yesterday's.
