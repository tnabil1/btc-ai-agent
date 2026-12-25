"""Adaptateur de BTC Data Engine : seule source de données de marché de ce projet.

Suit API_CONTRACT.md v1. Toute réponse inattendue lève EngineError : l'agent s'abstient alors de décider.
"""
from __future__ import annotations

import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd

from btc_ai.config import TIMEFRAMES, Settings

log = logging.getLogger(__name__)
STEP = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "12h": "12h", "1d": "1D"}


class EngineError(Exception):
    """Le moteur est injoignable, refuse la requête ou répond dans un format inattendu."""


def step(timeframe: str) -> pd.Timedelta:
    return pd.Timedelta(STEP[timeframe])


def as_utc(values: pd.Series | pd.Index) -> pd.Series:
    return pd.Series(pd.to_datetime(values, utc=True, format="ISO8601" if values.dtype.kind not in "M" else None)
                     ).dt.as_unit("us")


class EngineClient:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None, retries: int = 2) -> None:
        headers = {"X-API-Key": settings.data_engine_api_key} if settings.data_engine_api_key else {}
        self.retries = retries
        self.http = httpx.Client(base_url=settings.data_engine_url.rstrip("/"), headers=headers, transport=transport,
                                 timeout=httpx.Timeout(120, connect=5), trust_env=False)

    def close(self) -> None:
        self.http.close()

    def _get(self, path: str, params: dict | None = None) -> httpx.Response:
        # None et non {} : httpx efface les paramètres déjà présents dans l'URL quand le dictionnaire est vide.
        params = {k: v for k, v in (params or {}).items() if v is not None} or None
        url = path if path.startswith("/") else f"/api/v1/market/{path}"
        error = ""
        for attempt in range(self.retries + 1):
            try:
                response = self.http.get(url, params=params)
            except httpx.HTTPError as exc:
                error = f"Data Engine injoignable ({type(exc).__name__})"
            else:
                if response.status_code == 200:
                    return response
                error = f"Data Engine HTTP {response.status_code} sur {path} : {response.text[:200]}"
                if response.status_code < 500:
                    break
            if attempt < self.retries:
                time.sleep(0.5 * 2**attempt)
        raise EngineError(error)

    def json(self, path: str, **params: object) -> dict:
        try:
            body = self._get(path, params).json()
        except ValueError as exc:
            raise EngineError(f"réponse illisible sur {path}") from exc
        if not isinstance(body, dict):
            raise EngineError(f"format inattendu sur {path}")
        return body

    # --- état -----------------------------------------------------------------------
    def status(self) -> dict:
        return self.json("status")

    def price(self) -> dict:
        return self.json("price")

    def probe(self) -> dict:
        """Contrôle complet du contrat : ce qui est disponible et ce qui manque."""
        catalog = self.json("catalog")
        series = {(c["source"], c["market"], c["timeframe"]): c for c in catalog["candles"]}
        missing = [tf for tf in TIMEFRAMES if ("binance", "spot", tf) not in series]
        datasets = self.json("datasets")["data"]
        ready = sorted({d["timeframe"] for d in datasets if d["source"] == "binance" and d["market"] == "spot"})
        return {
            "state": self.status()["state"], "missing_timeframes": missing,
            "datasets_ready": ready, "datasets_missing": [tf for tf in TIMEFRAMES if tf not in ready],
            "candles": {tf: series[("binance", "spot", tf)]["candles"] for tf in TIMEFRAMES if tf not in missing},
            "first_open": series.get(("binance", "spot", "1d"), {}).get("first_open"),
            "derivatives": sorted({d["metric"] for d in catalog["derivatives"]}),
            "fundamentals": sorted({f["series"] for f in catalog["fundamentals"]}),
            "ok": not missing and len(ready) == len(TIMEFRAMES)}

    # --- séries ---------------------------------------------------------------------
    def frame(self, path: str, **params: object) -> pd.DataFrame:
        rows = self.json(path, **params).get("data")
        if not rows:
            raise EngineError(f"aucune donnée pour {path} {params}")
        frame = pd.DataFrame(rows)
        for column in ("open_time", "close_time", "available_at"):
            if column in frame:
                frame[column] = as_utc(frame[column])
        numeric = [c for c in frame if c not in ("open_time", "close_time", "available_at", "flags", "origin", "is_closed")]
        frame[numeric] = frame[numeric].apply(pd.to_numeric)
        return frame.sort_values("open_time", ignore_index=True)

    def features(self, timeframe: str, limit: int) -> pd.DataFrame:
        return self.frame("features", timeframe=timeframe, limit=limit)

    def candles(self, timeframe: str, limit: int) -> pd.DataFrame:
        return self.frame("ohlcv", timeframe=timeframe, limit=limit)

    def history(self, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
        parts, cursor = [], None
        while True:
            body = self.json("history", timeframe=timeframe, start=start.isoformat(), end=end.isoformat(),
                             limit=10_000, cursor=cursor)
            parts += body["data"]
            cursor = body["meta"]["next_cursor"]
            if not cursor:
                break
        frame = pd.DataFrame(parts)
        if not frame.empty:
            frame["open_time"], frame["close_time"] = as_utc(frame["open_time"]), as_utc(frame["close_time"])
        return frame

    def news(self, start: datetime, limit: int = 300) -> list[dict]:
        return self.json("news", start=start.isoformat(), limit=limit)["data"]

    def calendar(self, start: datetime, end: datetime) -> list[dict]:
        return self.json("calendar", start=start.isoformat(), end=end.isoformat(), limit=200)["data"]

    def fundamentals(self) -> list[dict]:
        return self.json("fundamentals")["data"]

    # --- jeux de données ------------------------------------------------------------
    def sync_datasets(self, folder: Path, timeframes: tuple[str, ...] = TIMEFRAMES) -> dict[str, int]:
        """Télécharge les Parquet annuels nouveaux ou modifiés. Remplacement atomique."""
        listing = [d for d in self.json("datasets")["data"] if d["source"] == "binance" and d["market"] == "spot"]
        absent = [tf for tf in timeframes if tf not in {d["timeframe"] for d in listing}]
        if absent:
            raise EngineError(f"jeux de données non prêts dans le Data Engine : {', '.join(absent)}")
        result = {"downloaded": 0, "unchanged": 0}
        for item in listing:
            if item["timeframe"] not in timeframes:
                continue
            target = Path(folder) / item["timeframe"] / f"{item['year']}.parquet"
            stamp = pd.Timestamp(item["updated_at"]).timestamp()
            if target.exists() and abs(target.stat().st_mtime - stamp) < 1:
                result["unchanged"] += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".part")
            temp.write_bytes(self._get(item["url"]).content)
            pd.read_parquet(temp, columns=["open_time"])  # un fichier tronqué ne remplace jamais le bon
            os.utime(temp, (stamp, stamp))
            temp.replace(target)
            result["downloaded"] += 1
            log.info("Téléchargé : %s %s", item["timeframe"], item["year"])
        return result


def load_dataset(folder: Path, timeframe: str, columns: list[str] | None = None,
                 start: pd.Timestamp | None = None) -> pd.DataFrame:
    paths = sorted((Path(folder) / timeframe).glob("*.parquet"))
    if not paths:
        raise EngineError(f"jeu de données {timeframe} absent : lancer btc-ai sync")
    frame = pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)
    for column in ("open_time", "available_at"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], utc=True).dt.as_unit("us")
    if start is not None:
        frame = frame[frame["open_time"] >= start]
    return frame.drop_duplicates("open_time", keep="last").sort_values("open_time", ignore_index=True)


def utcnow() -> datetime:
    return datetime.now(UTC)
