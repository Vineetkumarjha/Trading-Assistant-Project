#!/usr/bin/env bash
# Train the ONE LSTM for all companies (same model as Stocks/deepLearningPart_AllCompanies.ipynb).
# Writes models/lstm_global.pt + lstm_global.json; the running app picks them up by itself.
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
python -c "import torch" 2>/dev/null || pip install torch
exec python -m scripts.train_lstm "$@"
