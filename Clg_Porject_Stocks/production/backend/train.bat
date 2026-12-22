@echo off
rem Train the ONE LSTM for all companies (same model as Stocks\deepLearningPart_AllCompanies.ipynb).
rem Writes models\lstm_global.pt + lstm_global.json; the running app picks them up by itself.
cd /d "%~dp0"
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
pip install -q -r requirements.txt
python -c "import torch" 2>nul || pip install torch
python -m scripts.train_lstm %*
pause
