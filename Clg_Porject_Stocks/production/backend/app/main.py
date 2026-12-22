"""FastAPI application: JSON API under /api and the static frontend at /."""
import logging
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles

from . import config, db, forecast, ranking, scheduler, state, store, sync

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("app")

def _train_ranker_bg():
    try:
        from scripts import train_ranker
        train_ranker.main()
        state.reload_ranker()
    except Exception:
        log.exception("background ranker training failed")

@asynccontextmanager
async def lifespan(app):
    db.init()
    state.refresh()
    scheduler.start(after=state.refresh)
    if config.AUTO_TRAIN_RANKER and not ranking.RANKER_PATH.exists():
        threading.Thread(target=_train_ranker_bg, daemon=True).start()
    yield
    scheduler.stop()

app = FastAPI(title="NIFTY Research Desk", lifespan=lifespan)

def _need_ready():
    if not state.S.get("ready"):
        raise HTTPException(503, "data is still loading")

@app.get("/api/health")
def health():
    return {"ok": True, "ready": state.S.get("ready", False), "data_through": state.S.get("asof"),
            "lstm": forecast.model_info()}

@app.get("/api/ranking")
def get_ranking(horizon: int = 5):
    if horizon not in (5, 20):
        raise HTTPException(422, "horizon must be 5 or 20")
    _need_ready()
    rows, model = ranking.rank(state.S["snap"], horizon, state.S["ranker"])
    return {"asof": state.S["asof"], "horizon": horizon, "model": model, "rows": rows}

@app.get("/api/regime")
def get_regime():
    _need_ready()
    return state.S["regime"]

@app.get("/api/forecast")
def forecast_list():
    _need_ready()
    trained = set(forecast.trained_symbols())
    meta = state.S["meta"].set_index("symbol")
    out = []
    for s in sorted(set(store.symbols())):
        out.append({"symbol": s, "name": meta.loc[s, "name"], "trained": s in trained})
    out.sort(key=lambda x: (not x["trained"], x["symbol"]))
    return {"symbols": out, "model": forecast.model_info()}

@app.get("/api/forecast/{symbol}")
def get_forecast(symbol: str):
    _need_ready()
    symbol = symbol.upper()
    long_df = state.S["long"]
    df = long_df[long_df.symbol == symbol]
    if df.empty:
        raise HTTPException(404, f"unknown symbol {symbol}")
    name = state.S["meta"].set_index("symbol").loc[symbol, "name"]
    if symbol in forecast.trained_symbols():
        return {"symbol": symbol, "name": name, **forecast.predict(symbol, df), "model_info": forecast.model_info()}
    return {"symbol": symbol, "name": name, "trained": False, "asof": str(df.date.max().date()),
            "hist": [round(float(v), 2) for v in df.close.iloc[-60:]]}

@app.get("/api/sync/status")
def sync_status():
    runs = db.recent(10)
    last = db.last_success()
    return {"enabled": config.SYNC_ENABLED, "schedule": f"{config.SYNC_HOUR:02d}:{config.SYNC_MINUTE:02d} {config.TZ_NAME}",
            "next_run": scheduler.next_run(), "running": bool(runs and runs[0]["status"] == "running"),
            "last_success": last, "data_through": state.S.get("asof"), "recent": runs}

@app.post("/api/sync/run", status_code=202)
def sync_run(x_admin_token: str = Header(default="")):
    if config.ADMIN_TOKEN and x_admin_token != config.ADMIN_TOKEN:
        raise HTTPException(401, "admin token required")
    threading.Thread(target=lambda: sync.run_sync("manual", after=state.refresh), daemon=True).start()
    return {"started": True}

if config.FRONTEND.exists():
    app.mount("/", StaticFiles(directory=config.FRONTEND, html=True), name="frontend")
