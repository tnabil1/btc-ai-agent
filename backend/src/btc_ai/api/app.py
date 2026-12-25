"""API de l'agent, utilisée par l'interface web. Aucune route n'exécute d'ordre réel."""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from btc_ai import __version__
from btc_ai import technical as ta
from btc_ai.backtest import BacktestParams, metrics, run
from btc_ai.config import TIMEFRAMES, Settings, TradingConfig, get_settings
from btc_ai.engine_client import EngineError, load_dataset, step
from btc_ai.models import TITLES
from btc_ai.moments import SEARCHERS
from btc_ai.plans import MinutePath
from btc_ai.registry import clean
from btc_ai.service import Service

FUNDAMENTALS = {
    "CPI_YOY": "Inflation (CPI) sur un an", "PPI_YOY": "PPI sur un an", "DFEDTARU": "Taux de la Fed, borne haute", "NFP_CHANGE": "Créations d'emplois (NFP)",
    "UNRATE": "Chômage", "GDPC1": "PIB réel", "DXY_SYNTHETIC": "Dollar (DXY recalculé)", "DGS2": "Taux US à 2 ans", "DGS10": "Taux US à 10 ans",
    "FEAR_GREED": "Fear and Greed", "BTC_DOMINANCE": "Dominance BTC", "ONCHAIN_MVRV": "MVRV", "ONCHAIN_HASHRATE": "Hashrate", "ONCHAIN_ACTIVE_ADDRESSES": "Adresses actives"}


class BacktestRequest(BacktestParams):
    """Le SL et le TP ne sont modifiables qu'en stratégie « setups » : les probabilités de l'IA portent sur son propre plan."""
    version: str | None = None
    sl_multiplier: float = Field(1.0, ge=0.5, le=3)
    risk_reward: float | None = Field(None, ge=0.5, le=5)
    period: str = Field("all", pattern="^(all|test|holdout)$")


class SearchRequest(BaseModel):
    minutes: int = Field(30, ge=5, le=720)


def create_app(settings: Settings | None = None, service: Service | None = None, background: bool = True) -> FastAPI:
    settings = settings or get_settings()
    service = service or Service(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        worker = threading.Thread(target=service.run_forever, daemon=True, name="agent")
        if background:
            worker.start()
        yield
        service.stop.set()
        if background:
            worker.join(timeout=15)

    app = FastAPI(title="BTC AI Intelligence", version=__version__, lifespan=lifespan,
                  description="Analyse et prédiction BTC/USDT en simulation. Aucun ordre réel. Ce n'est pas un conseil financier.")
    app.state.service = service

    def snapshot() -> dict:
        if not service.snapshot:
            raise HTTPException(503, f"Analyse pas encore disponible : {service.error}")
        return service.snapshot

    @app.get("/api/status")
    def status() -> dict:
        current, latest = service.registry.current(), service.registry.latest()
        try:
            engine = service.client.status()
            price = service.client.price()
            link = {"reachable": True, "state": engine["state"], "problems": [p["message"] for p in engine["problems"]][:5]}
        except EngineError as exc:
            price, link = None, {"reachable": False, "state": "unreachable", "problems": [str(exc)]}
        config = service.config()
        rows = service.store.rows("SELECT count(*) AS n, coalesce(sum(status='open'),0) AS o FROM predictions WHERE published=1")[0]
        return clean({
            "engine": link, "engine_url": settings.data_engine_url, "price": price["selected"] if price else None, "error": service.error,
            "updated_at": service.snapshot.get("updated_at"), "active_version": current, "latest_version": latest, "training": service.training_state(),
            "drift": service.snapshot.get("drift"), "simulation": True, "signals": rows["n"], "open_signals": rows["o"],
            "paper_equity": service.store.paper_equity(config.capital), "capital": config.capital})

    @app.get("/api/decision")
    def decision() -> dict:
        found = snapshot()["decision"]
        return clean({k: v for k, v in found.items() if k != "inputs"} | {"stale": service.error is not None, "error": service.error})

    @app.get("/api/decisions")
    def decisions(limit: int = Query(50, ge=1, le=500), action: str | None = Query(None, pattern="^(LONG|SHORT|NO TRADE)$")) -> list[dict]:
        rows = service.store.rows("SELECT id, created_at, candle_close, action, message, model_version, detail FROM decisions "
                                  "WHERE (? IS NULL OR action=?) ORDER BY id DESC LIMIT ?", (action, action, limit))
        for r in rows:
            d = r.pop("detail")
            r["blocked_by"] = [g["name"] for g in d["gates"] if not g["passed"]]
            r["setups"] = {c["side"]: c["setups"] for c in d["candidates"] if c["setups"]}
        return rows

    @app.get("/api/decisions/{number}")
    def one_decision(number: int) -> dict:
        """Décision complète avec toutes les données d'entrée utilisées à cet instant."""
        rows = service.store.rows("SELECT * FROM decisions WHERE id=?", (number,))
        if not rows:
            raise HTTPException(404, "Décision inconnue")
        return rows[0]["detail"] | {"id": number, "predictions": service.store.rows("SELECT * FROM predictions WHERE decision_id=?", (number,))}

    @app.get("/api/signals")
    def signals(limit: int = Query(100, ge=1, le=1000), published: bool = True) -> dict:
        rows = service.store.rows("SELECT * FROM predictions WHERE published=? ORDER BY id DESC LIMIT ?", (int(published), limit))
        for r in rows:
            r["direction"], r["pair"] = "LONG" if r["side"] > 0 else "SHORT", "BTC/USDT"
        summary = None
        if published:
            closed = service.store.rows("SELECT * FROM predictions WHERE published=1 AND status='closed' ORDER BY closed_at")
            capital = service.config().capital
            if closed:
                t = pd.DataFrame(closed)
                t["opened_at"], t["closed_at"] = (pd.to_datetime(t[c], utc=True, format="ISO8601") for c in ("opened_at", "closed_at"))
                t["equity"], t["side"] = capital + t["pnl"].cumsum(), np.where(t["side"] > 0, "LONG", "SHORT")
                summary = metrics(t, capital) | {"equity": [{"time": a.isoformat(), "value": v} for a, v in zip(t["closed_at"], t["equity"], strict=True)]}
        return clean({"signals": rows, "summary": summary})

    @app.get("/api/technical")
    def technical(timeframe: str = Query("15m")) -> dict:
        if timeframe not in TIMEFRAMES or timeframe == "1m":
            raise HTTPException(422, "timeframe attendu : 5m, 15m, 1h, 4h, 12h ou 1d")
        f, t, _ = snapshot()["details"][timeframe]
        tail, last, now = f.tail(300), t.iloc[-1], f.iloc[-1]
        names = [*ta.LONG_PATTERNS, *ta.SHORT_PATTERNS, "doji"]
        found = []
        for name in names:
            for i in np.flatnonzero(t[name].to_numpy()[-60:]) + max(0, len(t) - 60):
                found.append({"time": f["open_time"].iloc[i].isoformat(), "name": ta.LABELS[name], "age": int(len(t) - 1 - i),
                              "direction": "LONG" if name in ta.LONG_PATTERNS else "SHORT" if name in ta.SHORT_PATTERNS else "NEUTRE",
                              "kind": "chandelier" if name in ta.CANDLES or name == "doji" else "figure", "price": f["close"].iloc[i]})
        columns = ["rsi_14", "macd_hist", "ema_20", "ema_50", "ema_200", "bb_upper", "bb_lower", "vwap_20", "vwap_session", "atr_14", "adx_14", "stochrsi_k", "stochrsi_d", "obv"]
        return clean({
            "timeframe": timeframe, "closed_at": (now["open_time"] + step(timeframe)).isoformat(), "close": now["close"], "indicators": {c: now[c] for c in columns},
            "candles": [{"time": int(r.open_time.timestamp()), "open": r.open, "high": r.high, "low": r.low, "close": r.close, "volume": r.volume,
                         "ema20": r.ema_20, "ema50": r.ema_50, "ema200": r.ema_200} for r in tail.itertuples()],
            "levels": {k: last[k] for k in ("support", "support_2", "resistance", "resistance_2", "up_line", "down_line")},
            "fibonacci": ta.fibonacci_levels(last), "structure": [ta.LABELS[k] for k in ta.STRUCTURE if last[k]],
            "patterns": sorted(found, key=lambda x: x["age"])[:30]})

    @app.get("/api/multi-timeframe")
    def multi() -> dict:
        s = snapshot()
        return clean(s["multi"] | {"regime": s["decision"]["regime"]})

    @app.get("/api/fundamentals")
    def fundamentals() -> dict:
        s = snapshot()
        try:
            values = {f["series"]: f for f in service.client.fundamentals()}
        except EngineError as exc:
            raise HTTPException(503, str(exc)) from exc
        return clean({"values": [{"title": title, **{k: values[name][k] for k in ("series", "value", "unit", "ts", "available_at")}}
                                 for name, title in FUNDAMENTALS.items() if name in values],
                      "events": [e for e in s["events"] if pd.Timestamp(e["scheduled_at"]) >= pd.Timestamp.now(tz="UTC")][:12], "news": service._news[1]})

    @app.get("/api/models")
    def models() -> dict:
        return clean({"active": service.registry.current(), "versions": service.registry.versions(), "titles": TITLES, "training": service.training_state(),
                      "live": service.live_performance(), "drift": service.snapshot.get("drift")})

    @app.get("/api/models/{version}")
    def model(version: str) -> dict:
        report = service.registry.report(version)
        if not report:
            raise HTTPException(404, "Version inconnue")
        return report

    @app.post("/api/train", status_code=202)
    def train() -> dict:
        if not service.start_training():
            raise HTTPException(409, "Un entraînement est déjà en cours")
        return {"started": True}

    @app.get("/api/moments")
    def moments() -> dict:
        live = service.live_moments()
        watched = (service.declics.live() or {"watched": []})["watched"]
        declics = {"report": next(iter(service.declics.reports()), None), "checked": service.declic_state["checked"], "present": [d["id"] for d in service.declic_state["present"]],
                   "watched": [{"id": w["id"], "status": w["status"], "side": w["side"], "live": live.get(w["id"])} for w in watched]}
        return clean({"declics": declics, "search": service.search_state(), "searchers": SEARCHERS, "reports": service.moments.reports()[:10], "present": service.snapshot.get("moments", []),
                      "watched": [{"id": w["id"], "status": w["status"], "criteria": w["criteria"], "live": live.get(w["id"])} for w in service.moments.watched()]})

    @app.post("/api/moments/search", status_code=202)
    def search(request: SearchRequest) -> dict:
        if not service.start_search(request.minutes):
            raise HTTPException(409, "Une recherche ou un entraînement est déjà en cours")
        return {"started": True}

    @app.post("/api/moments/stop", status_code=202)
    def stop_search() -> dict:
        """Termine la boucle après le tour en cours, puis passe à la vérification."""
        service.store.set("search_stop", True)
        return {"stopping": True}

    @app.get("/api/config")
    def read_config() -> dict:
        return {"values": service.config().model_dump(), "engine_url": settings.data_engine_url, "retrain_days": settings.retrain_days, "auto_retrain": settings.auto_retrain}

    @app.put("/api/config")
    def write_config(config: TradingConfig) -> dict:
        service.store.set("config", config.model_dump())
        return {"values": config.model_dump()}

    @app.get("/api/engine")
    def engine() -> dict:
        try:
            return service.client.probe()
        except EngineError as exc:
            raise HTTPException(503, str(exc)) from exc

    @lru_cache(maxsize=1)
    def minute_path(stamp: float) -> MinutePath:
        return MinutePath(load_dataset(Path(settings.data_dir) / "engine", "1m", ["open_time", "open", "high", "low", "close"]))

    def replan(signals: pd.DataFrame, request: BacktestRequest) -> pd.DataFrame:
        """Rejoue chaque occasion avec un autre SL ou un autre TP, sur les bougies d'une minute."""
        s = signals.copy()
        s["sl_distance"] *= request.sl_multiplier
        s["tp_distance"] = s["sl_distance"] * (request.risk_reward or s["rr"])
        s["sl"], s["tp"] = s["entry"] - s["side"] * s["sl_distance"], s["entry"] + s["side"] * s["tp_distance"]
        s["rr"] = s["tp_distance"] / s["sl_distance"]
        s = s[s["sl_distance"] <= request.max_sl_distance]
        newest = max(p.stat().st_mtime for p in (Path(settings.data_dir) / "engine" / "1m").glob("*.parquet"))
        path = minute_path(newest)
        starts = s["available_at"].to_numpy("datetime64[us]").astype("int64")
        results = [path.resolve(int(a), int(side), sl, tp) for a, side, sl, tp in zip(starts, s["side"], s["sl"], s["tp"], strict=True)]
        s["outcome"] = [np.nan if r is None else ("sl", "timeout", "tp").index(r["outcome"]) for r in results]
        s["gross_r"] = [np.nan if r is None else side * (r["price"] - entry) / d for r, side, entry, d in zip(results, s["side"], s["entry"], s["sl_distance"], strict=True)]
        s["minutes"] = [np.nan if r is None else r["minutes"] for r in results]
        return s

    @app.post("/api/backtest")
    def backtest(request: BacktestRequest) -> dict:
        version = request.version or service.registry.current() or service.registry.latest()
        signals = service.registry.oos(version) if version else None
        if signals is None:
            raise HTTPException(409, "Aucun modèle entraîné : lancer d'abord un entraînement")
        if request.period != "all":
            signals = signals[signals["holdout"] == (request.period == "holdout")]
        if request.strategy == "setups" and (request.sl_multiplier != 1 or request.risk_reward):
            signals = replan(signals, request)
        result = run(signals, request)
        trades = result["trades"]
        curve = [] if trades.empty else [{"time": a.isoformat(), "value": v} for a, v in zip(trades["closed_at"], trades["equity"], strict=True)]
        if len(curve) > 1500:
            curve = [curve[i] for i in np.linspace(0, len(curve) - 1, 1500).astype(int)]
        shown = trades.tail(200).iloc[::-1].copy()
        for column in ("opened_at", "closed_at"):
            if column in shown:
                shown[column] = [x.isoformat() for x in shown[column]]
        return clean({"version": version, "metrics": result["metrics"], "candidates": result["candidates"], "equity": curve, "trades": shown.to_dict("records"),
                      "note": "Toutes les prédictions utilisées sont hors échantillon. Les résultats passés ne préjugent pas des résultats futurs."})

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    return app
