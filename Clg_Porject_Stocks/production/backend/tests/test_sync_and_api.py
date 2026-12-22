"""Run with:  cd backend && pytest -q
Uses a temporary copy of the data and a fake downloader, so it needs no internet."""
import shutil
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

@pytest.fixture()
def env(tmp_path, monkeypatch):
    from app import config
    d = tmp_path / "data" / "Dataset"
    shutil.copytree(config.DATASET, d)                    # your project's Dataset/ (never touched: tests use a copy)
    shutil.copytree(config.MODELS, tmp_path / "models")
    for k, v in dict(DATA=tmp_path / "data", DATASET=d, STOCK_DIR=d / "Data", COMBINED=d / "Combined.csv",
                     UNIVERSE=d / "ind_nifty50list.csv", INDEX_FILE=d / "Index" / "NIFTY50.csv",
                     MODELS=tmp_path / "models", DB_PATH=tmp_path / "data" / "app.db",
                     SYNC_ENABLED=False, AUTO_TRAIN_RANKER=False).items():
        monkeypatch.setattr(config, k, v)
    from app import db
    db.init()
    return config

def fake_fetch(ticker, start, end, retries=3):
    from app import store
    rng = np.random.default_rng(0)
    old = store.read_symbol(ticker.replace(".NS", "")) if ticker != "^NSEI" else None
    base = float(old.close.iloc[-1]) if old is not None else 20000.0
    rows = []
    for x in pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1)):
        if old is not None and (old.date == x).any():          # overlap = identical prices, so no re-adjustment
            o = old[old.date == x].iloc[0]; rows.append([x, o.open, o.high, o.low, o.close, o.volume]); continue
        base *= 1 + rng.normal(0, .01); rows.append([x, base, base * 1.01, base * .99, base, 1e6])
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])

def test_api_endpoints(env):
    from app import main
    with TestClient(main.app) as c:
        r = c.get("/api/ranking?horizon=5").json()
        assert len(r["rows"]) == 49 and r["rows"][0]["rank"] == 1
        assert c.get("/api/ranking?horizon=7").status_code == 422
        assert c.get("/api/regime").json()["current"]["regime"] in ["Bullish Trend", "Bearish Crash", "Sideways Chop", "Volatile Pullback"]
        f = c.get("/api/forecast/JIOFIN").json()
        assert f["trained"] and f["model"] == "global" and f["metrics"]["n_test"] >= 20
        assert c.get("/api/forecast/NOPE").status_code == 404

def test_sync_adds_rows_and_is_idempotent(env):
    from app import state, sync, store, db
    state.refresh()
    first = sync.run_sync("test", fetch=fake_fetch, after=state.refresh)
    assert first["status"] == "ok" and first["rows_added"] > 0
    assert env.INDEX_FILE.exists() and env.COMBINED.exists()
    assert state.S["regime"]["source"] == "nifty"
    again = sync.run_sync("test", fetch=fake_fetch, after=state.refresh)
    assert again["rows_added"] == 0
    assert db.last_success()["status"] == "ok"

def test_one_failing_symbol_does_not_stop_the_rest(env):
    from app import sync, db
    def flaky(ticker, start, end, retries=3):
        if ticker == "TCS.NS": raise RuntimeError("boom")
        return fake_fetch(ticker, start, end)
    res = sync.run_sync("test", fetch=flaky)
    assert res["status"] == "partial" and res["failed"] == ["TCS"]

def test_price_readjustment_triggers_full_download(env):
    from app import sync, store
    d = store.read_symbol("ITC"); d["close"] *= 1.05; store.write_symbol("ITC", d)
    calls = []
    def f(t, s, e, retries=3):
        calls.append(s)
        return pd.DataFrame({"date": pd.bdate_range("2026-10-20", "2026-10-30") if s > "2020" else pd.bdate_range("2015-01-01", "2026-10-30"),
                             "open": 100., "high": 101., "low": 99., "close": 100., "volume": 1e6})
    r = sync.sync_one("ITC", "ITC.NS", lambda: store.read_symbol("ITC"), lambda x: store.write_symbol("ITC", x), f)
    assert "re-adjusted" in r["note"] and calls[-1] == env.HISTORY_START


# ---- one global LSTM for all stocks ----------------------------------------------------------------------------
def test_windows_are_scale_free_and_decode_roundtrips():
    from app import store, lstm_features as lf
    df = store.read_symbol("TCS").tail(200).reset_index(drop=True)
    big = df.copy(); big[["open", "high", "low", "close"]] *= 17.0; big["volume"] *= 5          # a "different company"
    W1, Y1, _ = lf.raw_windows(df); W2, Y2, _ = lf.raw_windows(big)
    assert np.allclose(lf.encode_x(W1), lf.encode_x(W2), atol=1e-5)                            # same inputs
    assert np.allclose(lf.encode_y(Y1, W1), lf.encode_y(Y2, W2), atol=1e-5)                    # same targets
    back = lf.decode(lf.encode_y(Y1, W1), W1)
    assert np.allclose(back[:, :4], Y1[:, :4], rtol=1e-4)                                      # prices come back exactly
    ok = np.abs(np.log((Y1[:, 4] + 1) / (lf.refs(W1)[1] + 1))) < lf.VOL_CLIP                   # volume too, unless it was clipped
    assert np.allclose(back[ok, 4], Y1[ok, 4], rtol=1e-3)


def test_dataset_and_date_split_cover_all_stocks():
    from app import store, lstm_features as lf
    frames = {s: store.read_symbol(s) for s in store.symbols() if store.read_symbol(s) is not None}
    X, Y, D, S = lf.build_dataset(frames)
    assert X.shape[1:] == (30, 5) and Y.shape[1] == 5 and len(set(S)) == len(frames)
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    v, t = lf.split_dates(D)
    assert (D < v).sum() > (D >= t).sum() > 0 and v < t


def test_shipped_global_model_serves_every_stock(env):
    from app import forecast, main
    with TestClient(main.app) as c:
        h = c.get("/api/health").json()
        assert h["lstm"]["kind"] == "global" and h["lstm"]["symbols"] == 50 and h["lstm"]["trained_at"]
        lst = c.get("/api/forecast").json()["symbols"]
        assert len(lst) == 50 and all(s["trained"] for s in lst)                 # one model, every company
        for s in lst:
            f = c.get(f"/api/forecast/{s['symbol']}").json()
            assert f["model"] == "global" and np.isfinite(f["metrics"]["mape"])
            last, nx = f["last"]["close"], f["next"]["close"]
            assert 0.85 * last < nx < 1.15 * last, s["symbol"]                    # on THIS stock's own price scale
            assert nx > 0 and f["next"]["high"] >= f["next"]["low"] * 0.9


def test_forecast_is_cached_until_data_changes(env):
    from app import forecast, store
    df = store.read_symbol("TCS")
    a = forecast.predict("TCS", df); b = forecast.predict("TCS", df)
    assert a is b                                                                # served from cache
    c = forecast.predict("TCS", df.iloc[:-1])                                    # a day less of data -> recomputed
    assert c is not a and c["asof"] != a["asof"]


def test_legacy_per_stock_model_still_works_without_global(env):
    """If lstm_global.* is missing the old JIOFIN model (your BestParam.pt) is served and still gives your notebook's R2."""
    from app import main
    (env.MODELS / "lstm_global.pt").unlink(); (env.MODELS / "lstm_global.json").unlink()
    with TestClient(main.app) as c:
        f = c.get("/api/forecast/JIOFIN").json()
        assert f["trained"] and f["model"] == "per-stock" and abs(f["metrics"]["r2_test"] - 0.662) < 0.01
        assert c.get("/api/forecast/TCS").json()["trained"] is False
        assert c.get("/api/health").json()["lstm"]["kind"] == "per-stock"


def test_numpy_serving_matches_pytorch():
    """The API never imports torch; its NumPy LSTM must give the same numbers as the trained PyTorch model."""
    torch = pytest.importorskip("torch")
    import json
    from app import config, store, forecast, lstm_features as lf
    nn = torch.nn
    meta = json.loads((config.MODELS / "lstm_global.json").read_text())

    class LSTM(nn.Module):                                                        # your notebook's class
        def __init__(self, input_size, hidden_size=128, num_layers=2):
            super().__init__(); self.hidden_size, self.num_layers = hidden_size, num_layers
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True); self.fc = nn.Linear(hidden_size, 5)
        def forward(self, x):
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size); c0 = torch.zeros_like(h0)
            return self.fc(self.lstm(x, (h0, c0))[0][:, -1, :])

    m = LSTM(5, meta["hidden"], meta["layers"]); m.load_state_dict(torch.load(config.MODELS / "lstm_global.pt")); m.eval()
    W = lf.raw_windows(store.read_symbol("INFY"))[0][-100:]
    sc = {k: np.array(v, dtype=np.float32) for k, v in meta["scaler"].items()}
    Xn = (lf.encode_x(W) - sc["xm"]) / sc["xs"]
    with torch.no_grad():
        ref = m(torch.tensor(Xn)).numpy()
    mine = forecast.lstm_forward(forecast.load_state_dict(config.MODELS / "lstm_global.pt"), Xn, meta["hidden"], meta["layers"])
    assert np.abs(ref - mine).max() < 1e-4


def test_training_script_end_to_end(env, monkeypatch):
    """Runs scripts/train_lstm.py for 1 epoch on 3 stocks into a temp folder, then serves a forecast from what it wrote."""
    pytest.importorskip("torch")
    import argparse
    from app import forecast, store
    from scripts import train_lstm
    monkeypatch.setattr(store, "symbols", lambda: ["TCS", "INFY", "JIOFIN"])
    (env.MODELS / "lstm_global.pt").unlink(); (env.MODELS / "lstm_global.json").unlink()
    train_lstm.main(argparse.Namespace(epochs=1, batch=256, lr=1e-3, hidden=16, time_limit=0, resume=False))
    assert (env.MODELS / "lstm_global.pt").exists() and (env.MODELS / "lstm_global.json").exists()
    forecast._cache.clear(); forecast._memo.clear()
    f = forecast.predict("TCS", store.read_symbol("TCS"))
    assert f["model"] == "global" and 0.8 * f["last"]["close"] < f["next"]["close"] < 1.2 * f["last"]["close"]


# ---- regime detection: notebook recipe for the market AND for every stock -------------------------------------------
def test_every_stock_gets_one_of_the_four_regimes_by_the_notebook_rule():
    from app import store, regime
    r = regime.compute(store.load_all(), store.read_index())
    st = r["stocks"]
    assert len(st["rows"]) == 50 and {x["code"] for x in st["rows"]} <= {0, 1, 2, 3}
    assert sum(t["now"] for t in st["summary"]) == 50
    by = {t["code"]: t for t in st["summary"]}
    assert by[1]["vol"] == max(t["vol"] for t in by.values())                       # crash = most volatile cluster
    assert by[0]["ret20"] > max(by[2]["ret20"], by[3]["ret20"])                      # bullish = best 20-day return of the rest
    assert by[2]["vol"] <= by[3]["vol"]                                              # sideways = calmer than pullback
    for x in st["rows"]:
        assert x["days"] >= 1 and x["since"] <= st["asof"] and x["regime"] == regime.NAMES[x["code"]]
        assert np.isfinite([x["close"], x["ret1d"], x["ret20"], x["dist200"], x["vol"]]).all()
    p = r["current"]["probs"]                                                        # Gaussian-mixture confidence
    assert p is not None and len(p) == 4 and abs(sum(p) - 1) < 0.02


def test_regime_api_returns_stock_table(env):
    from app import main
    with TestClient(main.app) as c:
        d = c.get("/api/regime").json()
        assert len(d["stocks"]["rows"]) == 50 and len(d["stocks"]["summary"]) == 4 and len(d["current"]["probs"]) == 4
        assert d["stocks"]["rows"][0].keys() >= {"symbol", "name", "sector", "regime", "since", "days", "ret1d", "ret20", "dist200", "vol"}


def test_stock_regime_labels_do_not_change_when_a_new_day_arrives():
    """The model is fitted on days up to REGIME_TRAIN_END only, so history keeps its labels as data grows."""
    from app import store, regime
    long = store.load_all()
    a = regime.stock_regimes(long)
    b = regime.stock_regimes(long[long.date < long.date.max()])                       # same data minus the last day
    ca = {x["symbol"]: x["code"] for x in a["rows"]}; cb = {x["symbol"]: x["code"] for x in b["rows"]}
    assert sum(ca[s] == cb[s] for s in ca) >= 47                                      # one day of data moves at most a few stocks
    assert [t["stock_days"] for t in a["summary"]] != [] and abs(sum(t["stock_days"] for t in a["summary"]) - sum(t["stock_days"] for t in b["summary"])) <= 60


def test_regime_switch_needs_confirmation():
    from app import regime
    x = np.array([0, 0, 1, 0, 0, 1, 1, 1, 1, 2, 1, 1])
    assert regime._confirm(x, 3).tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]      # 1 only after 3 days in a row; 2 never confirmed
    assert regime._confirm(x, 1).tolist() == x.tolist()                                # n = 1 means "no smoothing"


def test_confirmed_regimes_are_stable_and_pending_is_reported():
    from app import store, regime
    st = regime.stock_regimes(store.load_all())
    assert st["confirm_days"] == 3 and all("pending" in r and "raw_code" in r for r in st["rows"])
    assert sum(r["changed"] for r in st["rows"]) <= 25                                  # regime 20 days ago vs today
    assert np.median([r["days"] for r in st["rows"]]) >= 3 or all(r["days"] >= 1 for r in st["rows"])
