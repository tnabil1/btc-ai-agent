"""Boucle de fonctionnement : observer, décider à chaque clôture de 15 min, suivre les résultats, réentraîner."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from btc_ai import features as fx
from btc_ai import nlp
from btc_ai.agent import decide, multi_timeframe
from btc_ai.config import TIMEFRAMES, Settings, TradingConfig
from btc_ai.declic import DeclicBook
from btc_ai.engine_client import EngineClient, EngineError, utcnow
from btc_ai.models import brier
from btc_ai.moments import MomentBook, measure
from btc_ai.plans import CLASSES, HORIZON_MINUTES, MinutePath
from btc_ai.registry import Registry
from btc_ai.store import Store
from btc_ai.training import Bundle

log = logging.getLogger(__name__)
MIN_LIVE = 100  # dénouements nécessaires avant de juger la performance en direct
SETTLE_SECONDS = 15  # le Data Engine recalcule ses indicateurs environ 10 s après la clôture


class Service:
    def __init__(self, settings: Settings, client: EngineClient | None = None) -> None:
        self.s = settings
        self.client = client or EngineClient(settings)
        self.store = Store(Path(settings.data_dir) / "agent.db")
        self.registry = Registry(settings.data_dir)
        self.moments = MomentBook(settings.data_dir)
        self.declics = DeclicBook(settings.data_dir)
        self.declic_state: dict = {"checked": None, "present": []}
        self.searcher: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.snapshot: dict = {}
        self.error: str | None = "démarrage"
        self.trainer: subprocess.Popen | None = None
        self._bundle: Bundle | None = None
        self._news: tuple[float, dict | None] = (0.0, None)
        self.stop = threading.Event()

    # --- réglages et modèles --------------------------------------------------------
    def config(self) -> TradingConfig:
        return TradingConfig(**self.store.get("config", {}))

    def bundle(self) -> tuple[Bundle | None, bool]:
        """Version en service, sinon la plus récente en simple observation (elle ne peut pas publier de signal)."""
        current = self.registry.current()
        version = current or self.registry.latest()
        if version and (self._bundle is None or self._bundle.version != version):
            self._bundle = self.registry.load(version)
        return (self._bundle if version else None), bool(current)

    # --- observation ----------------------------------------------------------------
    def observe(self) -> tuple[pd.DataFrame, dict]:
        frames = {}
        for tf in TIMEFRAMES:
            frame = self.client.candles(tf, fx.LIVE_BARS[tf]) if tf == "1m" else self.client.features(tf, fx.LIVE_BARS[tf])
            missing = set(fx.COLUMNS[tf]) - set(frame) - {"available_at"}
            if missing:
                raise EngineError(f"colonnes absentes en {tf} : {sorted(missing)}")
            frames[tf] = frame.astype({c: "float64" for c in fx.COLUMNS[tf] if c not in ("open_time", "available_at")})
        table, details = fx.build(frames, with_timeframes=True)
        return table, details

    def news(self, now: datetime) -> dict | None:
        """Les actualités n'ont pas de rôle bloquant : leur absence n'empêche pas de décider."""
        if time.monotonic() - self._news[0] > 300 or self._news[1] is None:
            try:
                self._news = (time.monotonic(), nlp.digest(self.client.news(now - timedelta(hours=48)), now))
            except EngineError as exc:
                log.warning("Actualités indisponibles : %s", exc)
        return self._news[1]

    def cycle(self, now: datetime | None = None) -> dict | None:
        """Une décision par bougie de 15 min. Toute erreur du Data Engine empêche la décision."""
        now = now or utcnow()
        expected = pd.Timestamp(now).floor("15min")
        if self.snapshot.get("closed_at") == expected:
            return None
        try:
            status, price = self.client.status(), self.client.price()
            table, details = self.observe()
            events = self.client.calendar(now - timedelta(hours=13), now + timedelta(days=30))
        except EngineError as exc:
            self.error = str(exc)
            log.warning("Aucune décision : %s", exc)
            return None
        latest = table["available_at"].iloc[-1]
        if latest < expected and (pd.Timestamp(now) - expected).total_seconds() < 120:
            return None  # la dernière bougie n'est pas encore traitée par le Data Engine
        self.error = None
        news = self.news(now)
        self.resolve(now)
        bundle, deployed = self.bundle()
        drift = self.drift(table, bundle)
        config = self.config()
        busy = bool(self.store.rows("SELECT 1 AS x FROM predictions WHERE published=1 AND status='open'"))
        decision = decide(table, bundle, config, status, price, events, news, now, deployed, drift["suspended"], busy, self.store.paper_equity(config.capital))
        known = self.store.rows("SELECT id, detail FROM decisions WHERE candle_close=?", (decision["candle_close"],))
        if known:  # redémarrage en cours de bougie : la décision déjà enregistrée fait foi
            decision = known[0]["detail"]
        decision["id"] = known[0]["id"] if known else self.store.record(decision)
        present = self.moments.detect(table)
        if not known:
            for moment in present:
                self.store.record_moment(decision["id"], decision["created_at"], decision["candle_close"], moment)
        self.snapshot = {"moments": present, "closed_at": expected, "table": table, "details": details, "decision": decision, "events": events, "drift": drift,
                         "multi": multi_timeframe(details), "updated_at": now.isoformat()}
        if not known:
            log.info("%s : %s", decision["action"], decision["message"][:120])
        return decision

    def watch_declics(self, now: datetime | None = None) -> list[dict] | None:
        """Toutes les 5 minutes, les modèles de déclic lisent la courbe. Ce qu'ils voient est noté et suivi, jamais publié."""
        now = pd.Timestamp(now or utcnow())
        at = now.floor("5min")
        # Au-delà de 2 minutes, l'instant est passé : l'enregistrer après coup fausserait le suivi.
        if self.declic_state["checked"] == at or now - at > pd.Timedelta("2min") or self.declics.live() is None:
            return None
        decision = self.store.rows("SELECT id FROM decisions ORDER BY id DESC LIMIT 1")
        if not decision:
            return None
        try:
            minutes = self.client.history("1m", (at - pd.Timedelta(days=5)).to_pydatetime(), at.to_pydatetime())
        except EngineError as exc:
            log.warning("Déclics non vérifiés : %s", exc)
            return None
        minutes = minutes[minutes["open_time"] < at] if not minutes.empty else minutes
        found = self.declics.detect(minutes.reset_index(drop=True), at) if len(minutes) else None
        if found is None:
            return None  # dernière minute pas encore reçue, ou trou dans les données : nouvel essai au prochain passage
        for declic in found:
            self.store.record_moment(decision[0]["id"], now.isoformat(), at.isoformat(), declic)
            log.info("Déclic %s (%s), suivi en simulation", declic["id"], declic["status"])
        self.declic_state = {"checked": at, "present": found}
        return found

    # --- suivi ----------------------------------------------------------------------
    def resolve(self, now: datetime | None = None) -> int:
        """Dénoue les prédictions ouvertes, publiées ou non, avec la même règle qu'à l'entraînement."""
        now, closed = now or utcnow(), 0
        rows = self.store.rows("SELECT * FROM predictions WHERE status='open' ORDER BY opened_at")
        if not rows:
            return 0
        first = datetime.fromisoformat(rows[0]["opened_at"])
        try:
            minutes = self.client.history("1m", first, now)
        except EngineError as exc:
            log.warning("Suivi reporté : %s", exc)
            return 0
        if minutes.empty:
            return 0
        path = MinutePath(minutes)
        for r in rows:
            opened = pd.Timestamp(r["opened_at"])
            result = path.resolve(opened.value // 1000, r["side"], r["sl"], r["tp"], int(r["horizon"] or HORIZON_MINUTES))
            if result is None:
                if pd.Timestamp(now) - opened > pd.Timedelta(minutes=(r["horizon"] or HORIZON_MINUTES) + 120):
                    self.store.close_prediction(r["id"], status="unknown", closed_at=now.isoformat())
                continue
            gross = r["side"] * (result["price"] - r["entry"]) / r["sl_distance"]
            net = gross - (r["cost_r"] or 0)
            self.store.close_prediction(r["id"], outcome=result["outcome"], exit_price=result["price"], minutes=result["minutes"], net_r=net,
                                        pnl=net * r["risk_cash"] if r["published"] else None, status="closed",
                                        closed_at=pd.Timestamp(result["exit_us"], unit="us", tz="UTC").isoformat())
            closed += 1
        return closed

    def live_performance(self) -> dict:
        """Qualité réelle des probabilités depuis la mise en route, y compris sur les occasions non publiées."""
        rows = self.store.rows("SELECT * FROM predictions WHERE status='closed' AND p_tp IS NOT NULL ORDER BY opened_at")
        out = {"count": len(rows), "minimum": MIN_LIVE, "by_version": []}
        for version in dict.fromkeys(r["model_version"] for r in rows):
            part = [r for r in rows if r["model_version"] == version][-500:]
            p, base = (np.array([r[k] for r in part]) for k in ("p_tp", "base_tp"))
            hit = np.array([r["outcome"] == CLASSES[2] for r in part], float)
            reference = brier(base, hit)
            out["by_version"].append({"version": version, "count": len(part), "tp_rate": float(hit.mean()), "predicted_tp": float(p.mean()), "brier": brier(p, hit),
                                      "base_brier": reference, "skill_pct": (1 - brier(p, hit) / reference) * 100 if reference > 0 else None})
        return out

    def drift(self, table: pd.DataFrame, bundle: Bundle | None) -> dict:
        """Dérive des variables (information) et de la performance (bloquante)."""
        if bundle is None:
            return {"suspended": None, "features": [], "shifted_pct": None}
        scores = []
        for name, ref in bundle.reference.items():
            if not name.startswith(("m15_", "m5_", "m1_", "d_")):
                continue  # douze jours ne suffisent pas à juger les variables lentes
            values = table[name].to_numpy(float)
            values = values[np.isfinite(values)]
            if len(values) < 300:
                continue
            share = np.bincount(np.searchsorted(ref["edges"], values), minlength=len(ref["share"])) / len(values)
            a, b = np.clip(share, 1e-3, None), np.clip(ref["share"], 1e-3, None)
            scores.append({"feature": name, "psi": float(np.sum((a - b) * np.log(a / b)))})
        scores.sort(key=lambda x: -x["psi"])
        live = next((v for v in self.live_performance()["by_version"] if v["version"] == bundle.version), None)
        suspended = None
        if live and live["count"] >= MIN_LIVE and live["skill_pct"] is not None and live["skill_pct"] < -2:
            suspended = f"probabilités moins bonnes que le taux de base sur {live['count']} cas en direct ({live['skill_pct']:+.1f} %)"
        return {"suspended": suspended, "features": scores[:12], "shifted_pct": float(np.mean([x["psi"] > 0.25 for x in scores]) * 100) if scores else None}

    def live_moments(self) -> dict[str, dict]:
        """Résultats obtenus en direct par chaque moment surveillé, seules données que personne n'a pu regarder avant."""
        out = {}
        for r in self.store.rows("SELECT model_version, status, net_r, opened_at FROM predictions WHERE model_version LIKE 'moment:%' ORDER BY opened_at"):
            out.setdefault(r["model_version"].removeprefix("moment:"), []).append(r)
        result = {}
        for number, rows in out.items():
            done = [r for r in rows if r["status"] == "closed"]
            weeks = np.array([pd.Timestamp(r["opened_at"]).value // (7 * 86_400 * 10**9) for r in done], dtype="int64")
            result[number] = {"open": sum(r["status"] == "open" for r in rows), **measure(np.array([r["net_r"] for r in done], float), weeks)}
        return result

    # --- recherche de moments ---------------------------------------------------------
    def search_state(self) -> dict:
        state = self.store.get("search", {"state": "never"})
        running = self.searcher is not None and self.searcher.poll() is None
        silent = time.time() - state.get("beat", 0) > 1800
        if state.get("state") == "running" and not running and (self.searcher is not None or silent):
            state = {**state, "state": "failed", "message": "recherche interrompue"}
        return state

    def start_search(self, minutes: int) -> bool:
        with self.lock:
            if "running" in (self.search_state().get("state"), self.training_state().get("state")):
                return False  # les deux ensemble dépasseraient la mémoire
            self.store.set("search_stop", False)
            self.store.set("search", {"state": "running", "progress": 0, "message": "Démarrage", "beat": time.time(), "started_at": utcnow().isoformat()})
            self.searcher = subprocess.Popen([sys.executable, "-m", "btc_ai.cli", "moments", "--minutes", str(minutes)], env={**os.environ, "AI_DATA_DIR": str(self.s.data_dir)})
            return True

    # --- entraînement ---------------------------------------------------------------
    def training_state(self) -> dict:
        state = self.store.get("training", {"state": "never"})
        running = self.trainer is not None and self.trainer.poll() is None
        silent = time.time() - state.get("beat", 0) > 1800
        if state.get("state") == "running" and not running and (self.trainer is not None or silent):
            state = {**state, "state": "failed", "message": "entraînement interrompu"}
        return state

    def start_training(self) -> bool:
        """Processus séparé : l'agent continue de répondre pendant l'entraînement."""
        with self.lock:
            if "running" in (self.search_state().get("state"), self.training_state().get("state")):
                return False
            self.store.set("training", {"state": "running", "progress": 0, "message": "Démarrage", "beat": time.time(), "started_at": utcnow().isoformat()})
            self.trainer = subprocess.Popen([sys.executable, "-m", "btc_ai.cli", "train"], env={**os.environ, "AI_DATA_DIR": str(self.s.data_dir)})
            return True

    def maybe_retrain(self) -> None:
        if not self.s.auto_retrain or "running" in (self.search_state().get("state"), self.training_state().get("state")):
            return
        latest = self.registry.latest()
        last_try = self.store.get("training", {}).get("started_at")
        reference = max(filter(None, [last_try, self.registry.report(latest)["created_at"] if latest else None]), default=None)
        if reference and utcnow() - datetime.fromisoformat(reference) > timedelta(days=self.s.retrain_days):
            log.info("Réentraînement périodique")
            self.start_training()

    def run_forever(self) -> None:
        while not self.stop.is_set():
            try:
                now = utcnow()
                if (now - pd.Timestamp(now).floor("15min")).total_seconds() >= SETTLE_SECONDS or not self.snapshot:
                    self.cycle(now)
                self.watch_declics()
                self.maybe_retrain()
                self.store.set("heartbeat", now.isoformat())
            except Exception as exc:  # la boucle doit survivre ; aucune décision n'est prise en cas d'erreur
                self.error = f"{type(exc).__name__}: {exc}"
                log.exception("Cycle en échec")
            self.stop.wait(10)
