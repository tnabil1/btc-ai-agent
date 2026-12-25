"""Journal SQLite : décisions avec leurs données d'entrée, prédictions suivies jusqu'à leur dénouement, réglages."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from btc_ai.registry import clean

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, candle_close TEXT NOT NULL UNIQUE, action TEXT NOT NULL,
  message TEXT NOT NULL, model_version TEXT, detail TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL REFERENCES decisions(id), created_at TEXT NOT NULL, opened_at TEXT NOT NULL,
  side INTEGER NOT NULL, published INTEGER NOT NULL, model_version TEXT, entry REAL NOT NULL, sl REAL NOT NULL, tp REAL NOT NULL,
  sl_distance REAL NOT NULL, tp_distance REAL NOT NULL, rr REAL NOT NULL, p_tp REAL, p_sl REAL, p_timeout REAL, base_tp REAL, ev REAL,
  expected_minutes REAL, risk_cash REAL, cost_r REAL, setups TEXT NOT NULL, timeframes TEXT NOT NULL, explanation TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open', outcome TEXT, exit_price REAL, closed_at TEXT, minutes REAL, net_r REAL, pnl REAL);
CREATE INDEX IF NOT EXISTS predictions_status ON predictions(status, published);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        if "horizon" not in {r["name"] for r in self.db.execute("PRAGMA table_info(predictions)")}:
            self.db.execute("ALTER TABLE predictions ADD COLUMN horizon REAL")  # base créée par la version 1.0

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")

    def rows(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.lock:
            found = [dict(r) for r in self.db.execute(sql, args).fetchall()]
        for row in found:
            for name in ("detail", "setups", "timeframes"):
                if isinstance(row.get(name), str):
                    row[name] = json.loads(row[name])
        return found

    def record(self, decision: dict) -> int:
        """Enregistre la décision et toutes ses prédictions en une transaction."""
        with self.transaction() as db:
            cursor = db.execute(
                "INSERT INTO decisions (created_at, candle_close, action, message, model_version, detail) VALUES (?,?,?,?,?,?)",
                (decision["created_at"], decision["candle_close"], decision["action"], decision["message"], decision["model_version"],
                 json.dumps(clean(decision), ensure_ascii=False)))
            number = cursor.lastrowid
            for c in decision["candidates"]:
                if not c["valid"]:
                    continue
                values = {"decision_id": number, "created_at": decision["created_at"], "opened_at": decision["candle_close"],
                          "side": 1 if c["side"] == "LONG" else -1, "published": int(c["published"]), "model_version": decision["model_version"],
                          **{k: c.get(k) for k in ("entry", "sl", "tp", "sl_distance", "tp_distance", "rr", "p_tp", "p_sl", "p_timeout", "base_tp", "ev",
                                                   "expected_minutes", "risk_cash", "cost_r", "explanation")},
                          "setups": json.dumps(c["setups"], ensure_ascii=False), "timeframes": json.dumps(c["timeframes"])}
                values = clean(values)
                db.execute(f"INSERT INTO predictions ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})", tuple(values.values()))
        assert number
        return number

    def record_moment(self, decision_id: int, created_at: str, opened_at: str, moment: dict) -> bool:
        """Occurrence d'un moment surveillé, suivie comme une prédiction. Une seule à la fois par moment."""
        version = f"moment:{moment['id']}"
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM predictions WHERE model_version=? AND (status='open' OR opened_at=?)", (version, opened_at)).fetchone():
                return False
            values = clean({"decision_id": decision_id, "created_at": created_at, "opened_at": opened_at, "published": 0, "model_version": version,
                            **{k: moment[k] for k in ("side", "entry", "sl", "tp", "sl_distance", "tp_distance", "rr", "cost_r", "horizon")},
                            "setups": json.dumps([f"Moment {moment['id']}"], ensure_ascii=False), "timeframes": "[]", "explanation": " ; ".join(moment["criteria"])})
            db.execute(f"INSERT INTO predictions ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})", tuple(values.values()))
        return True

    def close_prediction(self, number: int, **values: object) -> None:
        values = clean(values)
        with self.lock:
            self.db.execute(f"UPDATE predictions SET {', '.join(f'{k}=?' for k in values)} WHERE id=? AND status='open'", (*values.values(), number))

    def get(self, key: str, default: object = None):
        found = self.rows("SELECT value FROM kv WHERE key=?", (key,))
        return json.loads(found[0]["value"]) if found else default

    def set(self, key: str, value: object) -> None:
        with self.lock:
            self.db.execute("INSERT INTO kv VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(clean(value), ensure_ascii=False)))

    def paper_equity(self, capital: float) -> float:
        return capital + self.rows("SELECT coalesce(sum(pnl),0) AS x FROM predictions WHERE published=1 AND status='closed'")[0]["x"]
