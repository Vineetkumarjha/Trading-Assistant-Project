#!/usr/bin/env bash
# Start the app (API + frontend) on http://localhost:8000
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
