"""Versions des modèles sur disque : une version par dossier, jamais écrasée, et un pointeur vers celle en service."""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import pandas as pd

from btc_ai.models import log_loss
from btc_ai.training import Bundle

MAX_DEGRADATION = 0.005  # perte logarithmique : tolérance de 0,5 %


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


class Registry:
    def __init__(self, data_dir: Path) -> None:
        self.root = Path(data_dir) / "models"
        self.root.mkdir(parents=True, exist_ok=True)

    def _write(self, path: Path, value: dict) -> None:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=1), encoding="utf-8")
        temp.replace(path)

    def save(self, bundle: Bundle, report: dict, oos: pd.DataFrame) -> None:
        folder = self.root / bundle.version
        folder.mkdir(parents=True)
        joblib.dump(bundle, folder / "bundle.joblib", compress=3)
        oos.to_parquet(folder / "oos.parquet")
        self._write(folder / "report.json", report)

    def versions(self) -> list[dict]:
        current = self.current()
        out = []
        for path in sorted(self.root.glob("*/report.json"), reverse=True):
            r = json.loads(path.read_text(encoding="utf-8"))
            out.append({"version": r["version"], "created_at": r["created_at"], "data_end": r["data_end"], "deployable": r["deployable"],
                        "decision": r.get("decision"), "active": r["version"] == current, "chosen": r["chosen"], "min_ev": r["min_ev"],
                        "holdout_brier_skill_pct": r["holdout_brier_skill_pct"], "test": _short(r["backtest"]["test"]),
                        "holdout": _short(r["backtest"]["holdout"]), "checks": r["checks"], "seconds": r.get("seconds")})
        return out

    def report(self, version: str) -> dict | None:
        path = self.root / version / "report.json"
        return json.loads(path.read_text(encoding="utf-8")) if self._known(version) else None

    def _known(self, version: str) -> bool:
        return version in {p.parent.name for p in self.root.glob("*/report.json")}

    def oos(self, version: str) -> pd.DataFrame | None:
        return pd.read_parquet(self.root / version / "oos.parquet") if self._known(version) else None

    def load(self, version: str) -> Bundle | None:
        return joblib.load(self.root / version / "bundle.joblib") if self._known(version) else None

    def current(self) -> str | None:
        path = self.root / "current.json"
        return json.loads(path.read_text(encoding="utf-8")).get("version") if path.exists() else None

    def latest(self) -> str | None:
        found = sorted(p.parent.name for p in self.root.glob("*/report.json"))
        return found[-1] if found else None

    def consider(self, version: str) -> tuple[bool, str]:
        """Met la version en service seulement si elle passe la porte et ne dégrade pas la version actuelle."""
        report = self.report(version)
        assert report
        current = self.current()
        if not report["deployable"]:
            failed = [c["name"] for c in report["checks"] if not c["passed"]]
            accepted, reason = False, "Refusée : " + " ; ".join(failed)
        elif current is None or not self._known(current):
            accepted, reason = True, "Première version déployable"
        else:
            change = self._degradation(current, version)
            accepted = change is not None and change <= MAX_DEGRADATION
            reason = ("Refusée : aucune période commune avec la version en service" if change is None else
                      f"{'Déployée' if accepted else 'Refusée'} : perte logarithmique {change * 100:+.2f} % par rapport à la version en service")
        if accepted:
            self._write(self.root / "current.json", {"version": version})
        report["decision"] = reason
        self._write(self.root / version / "report.json", report)
        return accepted, reason

    def _degradation(self, old: str, new: str) -> float | None:
        """Compare des prédictions hors échantillon des deux versions, sur les mêmes occasions."""
        a, b = self.oos(old), self.oos(new)
        both = a.merge(b, on=["available_at", "side", "outcome"], suffixes=("_a", "_b"))
        if len(both) < 200:
            return None
        y = both["outcome"].to_numpy()
        losses = [log_loss(both[[f"p_sl_{k}", f"p_timeout_{k}", f"p_tp_{k}"]].to_numpy(), y) for k in ("a", "b")]
        return losses[1] / losses[0] - 1

    def suspend(self) -> None:
        (self.root / "current.json").unlink(missing_ok=True)


def _short(m: dict) -> dict:
    return {k: m.get(k) for k in ("trades", "roi_pct", "win_rate_pct", "profit_factor", "max_drawdown_pct", "sharpe", "average_r", "average_r_low")}
