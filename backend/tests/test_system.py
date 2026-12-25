"""Agent complet : entraînement, porte de déploiement, décision, suivi et API, avec un Data Engine simulé conforme au contrat."""
from __future__ import annotations

import json
from datetime import timedelta

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from btc_ai import features as fx
from btc_ai.agent import NOTHING
from btc_ai.api.app import create_app
from btc_ai.config import Settings
from btc_ai.dataset import load_or_build
from btc_ai.engine_client import EngineClient, EngineError
from btc_ai.registry import Registry
from btc_ai.service import Service
from btc_ai.training import Trainer
from synthetic import market


class FakeEngine:
    """Répond comme API_CONTRACT.md v1, à une heure choisie."""

    def __init__(self, frames: dict[str, pd.DataFrame], now: pd.Timestamp) -> None:
        self.frames, self.now, self.state, self.down, self.stale, self.events = frames, now, "healthy", False, False, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("arrêt", request=request)
        q, name = request.url.params, request.url.path.split("/market/")[1]
        meta = {"generated_at": self.now.isoformat(), "count": 0, "next_cursor": None}
        if name == "status":
            return self.reply({"state": self.state, "problems": []})
        if name == "price":
            m = self.frames["1m"]
            last = m[m["available_at"] <= self.now]["close"].iloc[-1]
            return self.reply({"selected": {"source": "binance", "market": "spot", "price": last, "ts": self.now.isoformat(), "stale": self.stale, "age_seconds": 0.5}, "all": []})
        if name in ("features", "ohlcv"):
            f = self.frames[q["timeframe"]]
            return self.reply({"meta": meta, "data": self.rows(f[f["available_at"] <= self.now].tail(int(q["limit"])))})
        if name == "history":
            f = self.frames[q["timeframe"]]
            begin, end = pd.Timestamp(q.get("cursor") or q["start"]), pd.Timestamp(q["end"])
            f = f[(f["open_time"] >= begin) & (f["open_time"] < end) & (f["available_at"] <= self.now)]
            following = f["open_time"].iloc[500].isoformat() if len(f) > 500 else None
            return self.reply({"meta": meta | {"next_cursor": following}, "data": self.rows(f.head(500))})
        if name == "calendar":
            return self.reply({"meta": meta, "data": self.events})
        if name == "news":
            return self.reply({"meta": meta, "data": [{"id": 1, "title": "Bitcoin ETF inflows surge", "body": None, "url": "https://x.test/1", "source": "coindesk",
                                                       "published_at": None, "collected_at": self.now.isoformat()}]})
        if name == "fundamentals":
            return self.reply({"meta": meta, "data": [{"series": "CPI_YOY", "value": 3.7, "unit": "percent", "ts": self.now.isoformat(), "available_at": self.now.isoformat()}]})
        return httpx.Response(404, json={"detail": "inconnu"})

    @staticmethod
    def rows(f: pd.DataFrame) -> list[dict]:
        f = f.rename(columns={}).copy()
        f["close_time"] = f["available_at"]
        for column in ("open_time", "available_at", "close_time"):
            f[column] = f[column].dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        return json.loads(f.to_json(orient="records", double_precision=15))

    @staticmethod
    def reply(body: dict) -> httpx.Response:
        return httpx.Response(200, json=body)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Un marché avec un vrai signal et un marché aléatoire, chacun avec son entraînement complet."""
    out = {}
    for name, edge in (("signal", 0.12), ("random", 0.0)):
        folder = tmp_path_factory.mktemp(name)
        frames = market(1060, seed=11, edge=edge)
        for tf, f in frames.items():
            (folder / "engine" / tf).mkdir(parents=True)
            columns = [c for c in fx.COLUMNS[tf] if c in f]
            f[columns].to_parquet(folder / "engine" / tf / "2026.parquet")
        settings = Settings(_env_file=None, data_dir=folder, holdout_months=3, first_test="2025-01-01", deep_epochs=3)
        bundle, report, oos = Trainer(settings, lambda *_: None, ("lightgbm", "random_forest")).run(*load_or_build(settings), "20261223-000000")
        registry = Registry(folder)
        registry.save(bundle, report, oos)
        out[name] = (settings, frames, report, registry.consider(bundle.version))
    return out


def test_random_market_is_refused(trained):
    """Sur un marché sans signal, aucun modèle ne doit être déployé."""
    settings, _, report, (accepted, reason) = trained["random"]
    assert not accepted and reason.startswith("Refusée") and Registry(settings.data_dir).current() is None
    assert not next(c for c in report["checks"] if c["name"].startswith("Espérance"))["passed"]


def test_real_signal_is_found_out_of_sample(trained):
    _, _, report, _ = trained["signal"]
    checks = {c["name"]: c["passed"] for c in report["checks"]}
    assert all(v for k, v in checks.items() if not k.startswith("Calibration")), report["checks"]
    final = report["backtest"]["holdout"]
    assert final["trades"] > 50 and final["average_r_low"] > 0
    assert final["average_r"] > report["backtest"]["setups_only"]["holdout"]["average_r"]
    assert report["holdout_start"] > max(f["fold"] for f in report["fold_scores"] if not f["holdout"])


def test_worse_version_never_replaces_the_active_one(trained, tmp_path):
    import shutil
    settings, *_ = trained["signal"]
    registry = Registry(tmp_path)
    source = settings.data_dir / "models" / "20261223-000000"
    for version in ("20261223-000000", "20270101-000000"):
        shutil.copytree(source, tmp_path / "models" / version)
        report = json.loads((source / "report.json").read_text()) | {"version": version, "deployable": True}
        (tmp_path / "models" / version / "report.json").write_text(json.dumps(report))
    assert registry.consider("20261223-000000")[0]
    oos = pd.read_parquet(source / "oos.parquet")
    oos["p_tp"], oos["p_sl"] = oos["p_sl"], oos["p_tp"]  # version dégradée
    oos.to_parquet(tmp_path / "models" / "20270101-000000" / "oos.parquet")
    accepted, reason = registry.consider("20270101-000000")
    assert not accepted and "perte logarithmique" in reason and registry.current() == "20261223-000000"


@pytest.fixture
def live(trained, tmp_path):
    """Agent en direct sur le marché avec signal, version mise en service, à partir d'une heure donnée."""
    import shutil
    settings, frames, *_ = trained["signal"]
    shutil.copytree(settings.data_dir / "models", tmp_path / "models")
    (tmp_path / "models" / "current.json").write_text('{"version": "20261223-000000"}')
    engine = FakeEngine(frames, pd.Timestamp("2026-12-10 00:00:20", tz="UTC"))
    own = Settings(_env_file=None, data_dir=tmp_path, auto_retrain=False)
    service = Service(own, EngineClient(own, httpx.MockTransport(engine), retries=0))
    return service, engine


def advance(service: Service, engine: FakeEngine, steps: int, until: str | None = None) -> list[dict]:
    out = []
    for _ in range(steps):
        engine.now += pd.Timedelta(minutes=15)
        out.append(service.cycle(engine.now.to_pydatetime()))
        if until and out[-1]["action"] in until:
            break
    return out


def test_live_signals_follow_the_rules(live):
    service, engine = live
    decisions = advance(service, engine, 100)
    assert all(decisions) and len(service.store.rows("SELECT * FROM decisions")) == 100
    published = service.store.rows("SELECT * FROM predictions WHERE published=1")
    assert published and len(published) < 60  # sélectif
    for s in published:
        assert s["sl_distance"] <= 400 and s["rr"] >= 2 - 1e-9 and s["ev"] > 0 and s["setups"]
        assert s["p_tp"] + s["p_sl"] + s["p_timeout"] == pytest.approx(1)
    closed = [s for s in published if s["status"] == "closed"]
    assert closed
    for a, b in zip(published, published[1:], strict=False):  # une seule position à la fois
        assert a["closed_at"] <= b["opened_at"]
    # Le suivi en direct donne le même résultat que l'étiquetage de l'entraînement.
    oos = service.registry.oos("20261223-000000")
    oos["key"] = [f"{t.isoformat()}{s}" for t, s in zip(oos["available_at"], oos["side"], strict=True)]
    truth = oos.set_index("key")
    same = 0
    for s in service.store.rows("SELECT * FROM predictions WHERE status='closed'"):
        key = f"{pd.Timestamp(s['opened_at']).isoformat()}{s['side']}"
        if key in truth.index:
            assert s["outcome"] == ("sl", "timeout", "tp")[int(truth.loc[key, "outcome"])]
            assert s["entry"] == pytest.approx(truth.loc[key, "entry"]) and s["sl"] == pytest.approx(truth.loc[key, "sl"])
            same += 1
    assert same >= 5
    first = next(d for d in decisions if d["action"] != "NO TRADE")
    stored = service.store.rows("SELECT * FROM decisions WHERE id=?", (first["id"],))[0]["detail"]
    assert stored["inputs"]["m15_rsi"] is not None and len(stored["inputs"]) > 200
    assert service.live_performance()["count"] >= len(closed)


def test_no_signal_when_the_engine_is_unavailable(live):
    service, engine = live
    engine.down = True
    assert advance(service, engine, 1) == [None] and "injoignable" in service.error
    assert not service.store.rows("SELECT * FROM decisions")


@pytest.mark.parametrize(("change", "blocked"), [
    ({"state": "degraded"}, "Data Engine opérationnel"), ({"stale": True}, "Prix en direct"), ({"event": True}, "Pas d'annonce économique majeure proche"),
    ({"undeployed": True}, "Modèle validé hors échantillon")])
def test_each_safety_gate_blocks(live, change, blocked):
    service, engine = live
    signal = advance(service, engine, 200, until=("LONG", "SHORT"))[-1]
    assert signal["action"] in ("LONG", "SHORT")
    # On rejoue exactement la même bougie, avec un seul élément défavorable.
    for table in ("predictions", "decisions"):
        service.store.db.execute(f"DELETE FROM {table}")
    service.snapshot = {}
    engine.state, engine.stale = change.get("state", "healthy"), change.get("stale", False)
    if "event" in change:
        engine.events = [{"category": "fomc", "title": "FOMC", "scheduled_at": (engine.now + timedelta(minutes=30)).isoformat()}]
    if "undeployed" in change:
        service.registry.suspend()
    again = service.cycle(engine.now.to_pydatetime())
    assert again["action"] == "NO TRADE" and again["message"] == NOTHING
    assert [g["name"] for g in again["gates"] if not g["passed"]] == [blocked]
    assert service.store.rows("SELECT * FROM predictions WHERE published=0")  # la prédiction reste suivie


def test_live_degradation_suspends_signals(live):
    service, engine = live
    advance(service, engine, 1)
    number = service.store.rows("SELECT id FROM decisions")[0]["id"]
    for i in range(120):
        service.store.db.execute(
            "INSERT INTO predictions (decision_id, created_at, opened_at, side, published, model_version, entry, sl, tp, sl_distance, tp_distance, rr, p_tp, base_tp, "
            "setups, timeframes, explanation, status, outcome) VALUES (?,?,?,1,0,'20261223-000000',1,1,1,1,1,2,0.8,0.3,'[]','[]','','closed',?)",
            (number, "x", f"2026-12-01T{i:03d}", "tp" if i % 4 == 0 else "sl"))
    decision = advance(service, engine, 1)[0]
    failed = [g["name"] for g in decision["gates"] if not g["passed"]]
    assert "Pas de dérive de performance" in failed and decision["action"] == "NO TRADE"


def test_api(live, trained):
    service, engine = live
    with TestClient(create_app(service.s, service, background=False)) as api:
        assert api.get("/api/decision").status_code == 503
        advance(service, engine, 8)
        for url in ("status", "decision", "decisions", "signals", "signals?published=false", "technical?timeframe=15m", "technical?timeframe=1d", "multi-timeframe",
                    "fundamentals", "models", "models/20261223-000000", "config", "decisions/1"):
            response = api.get(f"/api/{url}")
            assert response.status_code == 200, (url, response.text[:300])
        assert api.get("/api/status").json()["simulation"] is True
        assert api.get("/api/technical?timeframe=1m").status_code == 422
        assert api.get("/api/models/../../etc").status_code == 404
        body = api.post("/api/backtest", json={"start": "2026-10-01", "period": "holdout"}).json()
        assert body["metrics"]["trades"] == len(body["trades"]) and body["metrics"]["monthly"]
        free = api.post("/api/backtest", json={"fee_pct": 0, "slippage_pct": 0, "strategy": "setups"}).json()["metrics"]
        paid = api.post("/api/backtest", json={"fee_pct": 0.1, "slippage_pct": 0.1, "strategy": "setups"}).json()["metrics"]
        assert free["roi_pct"] > paid["roi_pct"]
        assert api.post("/api/backtest", json={"max_sl_distance": 500}).status_code == 422
        assert api.put("/api/config", json={"max_sl_distance": 500}).status_code == 422
        assert api.put("/api/config", json={"risk_per_trade_pct": 1}).status_code == 200 and service.config().risk_per_trade_pct == 1
        # SL et TP modifiés : rejoués sur les vraies bougies d'une minute.
        (service.s.data_dir / "engine").symlink_to(trained["signal"][0].data_dir / "engine", target_is_directory=True)
        base = api.post("/api/backtest", json={"strategy": "setups", "period": "holdout"}).json()["metrics"]
        near = api.post("/api/backtest", json={"strategy": "setups", "period": "holdout", "risk_reward": 1.0, "min_risk_reward": 1.0}).json()["metrics"]
        assert near["win_rate_pct"] > base["win_rate_pct"]


def test_client_rejects_bad_answers(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    for handler in (lambda r: httpx.Response(200, text="<html>"), lambda r: httpx.Response(500), lambda r: httpx.Response(401, json={"detail": "clé"})):
        with pytest.raises(EngineError):
            EngineClient(settings, httpx.MockTransport(handler), retries=0).status()
    empty = EngineClient(settings, httpx.MockTransport(lambda r: httpx.Response(200, json={"data": []})), retries=0)
    with pytest.raises(EngineError):
        empty.features("1h", 10)


def test_equity_curve_is_reproducible(trained):
    settings, *_ = trained["signal"]
    from btc_ai.backtest import BacktestParams, run
    oos = Registry(settings.data_dir).oos("20261223-000000")
    a, b = (run(oos, BacktestParams())["trades"] for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    assert (a["opened_at"].iloc[1:].to_numpy() >= a["closed_at"].iloc[:-1].to_numpy()).all()
    assert np.isfinite(a["equity"]).all()


def test_dataset_download(tmp_path):
    """Le lien fourni par le moteur porte déjà ses paramètres ; seuls les fichiers modifiés sont repris."""
    import io
    buffer, served = io.BytesIO(), []
    pd.DataFrame({"open_time": pd.date_range("2026-01-01", periods=3, freq="1h", tz="UTC")}).to_parquet(buffer)
    item = {"source": "binance", "market": "spot", "timeframe": "1h", "year": 2026, "updated_at": "2026-12-23T10:00:00.000Z",
            "url": "/api/v1/market/datasets/download?source=binance&market=spot&timeframe=1h&year=2026"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/download"):
            served.append(dict(request.url.params))
            return httpx.Response(200, content=buffer.getvalue())
        return httpx.Response(200, json={"data": [item]})
    client = EngineClient(Settings(_env_file=None, data_dir=tmp_path), httpx.MockTransport(handler), retries=0)
    assert client.sync_datasets(tmp_path, ("1h",)) == {"downloaded": 1, "unchanged": 0}
    assert served == [{"source": "binance", "market": "spot", "timeframe": "1h", "year": "2026"}]
    assert client.sync_datasets(tmp_path, ("1h",)) == {"downloaded": 0, "unchanged": 1}
    item["updated_at"] = "2026-12-23T11:00:00.000Z"
    assert client.sync_datasets(tmp_path, ("1h",))["downloaded"] == 1
    with pytest.raises(EngineError, match="4h"):
        client.sync_datasets(tmp_path, ("1h", "4h"))


def test_moments_are_followed_live(live):
    """Un moment surveillé est enregistré à chaque occurrence, sans être publié, puis dénoué avec sa propre durée."""
    from btc_ai.moments import Rule
    service, engine = live
    rule = Rule((("m15_rsi", ">", 0.0),), "arbres")
    report = {"run": 1, "moments": [{"id": "1-1", "status": "non confirmé", "criteria": rule.describe(), "periods": {"confirmation": {"p": 0.5}}}], "confirmed": 0}
    service.moments.save(report, [type("C", (), {"rule": rule, "combo": 0})()])
    advance(service, engine, 70)
    rows = service.store.rows("SELECT * FROM predictions WHERE model_version='moment:1-1' ORDER BY opened_at")
    assert rows and all(not r["published"] and r["horizon"] == 720 and r["opened_at"][14:16] == "00" for r in rows)
    closed = [r for r in rows if r["status"] == "closed"]
    assert closed and sum(r["status"] == "open" for r in rows) <= 1
    for a, b in zip(rows, rows[1:], strict=False):
        assert a["closed_at"] <= b["opened_at"]
    assert service.live_moments()["1-1"]["count"] == len(closed)
    assert all(v["version"] != "moment:1-1" for v in service.live_performance()["by_version"])
    with TestClient(create_app(service.s, service, background=False)) as api:
        body = api.get("/api/moments").json()
        assert body["watched"][0]["live"]["count"] == len(closed) and body["reports"][0]["run"] == 1
        assert api.post("/api/moments/search", json={"minutes": 1}).status_code == 422
        service.store.set("training", {"state": "running", "beat": __import__("time").time()})
        assert api.post("/api/moments/search", json={"minutes": 10}).status_code == 409


def test_database_from_first_version_is_upgraded(tmp_path):
    import sqlite3

    from btc_ai.store import SCHEMA, Store
    old = sqlite3.connect(tmp_path / "agent.db")
    old.executescript(SCHEMA)
    old.execute("INSERT INTO kv VALUES ('config', '{\"capital\": 5000}')")
    old.commit()
    old.close()
    for _ in range(2):
        store = Store(tmp_path / "agent.db")
        assert store.get("config") == {"capital": 5000} and "horizon" in {r["name"] for r in store.rows("PRAGMA table_info(predictions)")}
