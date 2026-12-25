"""Entraînement walk-forward, comparaison, sélection et porte de déploiement.

1. Les périodes de test se suivent ; chaque modèle n'est entraîné que sur ce qui précède, dénouements compris.
2. La calibration utilise une période située entre l'entraînement et le test.
3. Modèles et seuil d'espérance sont choisis sur ces périodes, sans regarder la période finale (holdout).
4. La période finale sert une fois, pour décider si la version est déployable. Sinon l'agent reste en NO TRADE.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from btc_ai import features as fx
from btc_ai.backtest import BacktestParams, run
from btc_ai.config import Settings
from btc_ai.dataset import WARMUP
from btc_ai.models import DEEP_MODELS, TITLES, TREE_MODELS, Calibrator, brier, cores, create, log_loss, reliability

log = logging.getLogger(__name__)
EMBARGO = pd.Timedelta(days=1)
CALIBRATION = pd.DateOffset(months=6)
MIN_TRAIN, MIN_CALIBRATION, MIN_TEST = 1500, 200, 50
EV_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
GEOMETRY = ["plan_sl_atr", "plan_rr", "plan_sl_pct", "plan_clear_path"]
MAX_MODELS = 3
SIDES = {1: "long", -1: "short"}


@dataclass
class Bundle:
    """Tout ce qu'il faut pour prédire en direct, et rien d'autre."""
    version: str
    columns: list[str]
    models: dict[int, dict[str, object]]
    calibrators: dict[int, dict[str, Calibrator]]
    timeout_r: dict[int, float]
    min_ev: float
    auxiliary: dict[str, object]
    reference: dict[str, dict] = field(default_factory=dict)

    def predict(self, side: int, x: np.ndarray, seq: np.ndarray) -> dict[str, np.ndarray]:
        return {name: self.calibrators[side][name].transform(model.predict(x, seq)) for name, model in self.models[side].items()}


def matrix(table: pd.DataFrame, rows: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    positions = rows["position"].to_numpy()
    x = np.hstack([table[columns].to_numpy("float32")[positions], rows[GEOMETRY].to_numpy("float32")])
    x[~np.isfinite(x)] = np.nan
    return x, fx.sequences(table, positions)


def weights(rows: pd.DataFrame) -> np.ndarray:
    """Des occasions qui se chevauchent racontent la même histoire : leur poids est partagé."""
    start = rows["available_at"].to_numpy("datetime64[us]").astype("int64")
    end = np.sort(rows["label_end"].to_numpy("datetime64[us]").astype("int64"))
    concurrent = np.searchsorted(start, rows["label_end"].to_numpy("datetime64[us]").astype("int64"), "right") - np.searchsorted(end, start, "left")
    w = 1 / np.maximum(concurrent, 1) ** 0.5
    return w / w.mean()


def folds(first: pd.Timestamp, end: pd.Timestamp, months: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    out = []
    while first < end:
        stop = min(first + pd.DateOffset(months=months), end)
        out.append((first, stop))
        first = stop
    return out


def split(rows: pd.DataFrame, start: pd.Timestamp, stop: pd.Timestamp) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Masques entraînement, calibration, test. Un dénouement postérieur à la frontière exclut la ligne."""
    calibration_start = start - CALIBRATION
    train = rows["label_end"] < calibration_start - EMBARGO
    calibrate = (rows["available_at"] >= calibration_start) & (rows["label_end"] < start - EMBARGO)
    test = (rows["available_at"] >= start) & (rows["available_at"] < stop)
    return train, calibrate, test


def ev_gross(p: np.ndarray, rr: np.ndarray, timeout_r: float) -> np.ndarray:
    return p[:, 2] * rr - p[:, 0] + p[:, 1] * timeout_r


def combine(rows: pd.DataFrame, predictions: dict[str, np.ndarray], timeout_r: np.ndarray | float, cost_pct: float = 0.14) -> pd.DataFrame:
    """Moyenne des modèles retenus, et part d'entre eux qui voient une espérance nette positive."""
    p = np.mean(list(predictions.values()), axis=0)
    cost = cost_pct / 100 * rows["entry"].to_numpy() / rows["sl_distance"].to_numpy()
    votes = [(ev_gross(q, rows["rr"].to_numpy(), timeout_r) - cost) > 0 for q in predictions.values()]
    keep = ["available_at", "label_end", "side", "entry", "sl", "tp", "sl_distance", "tp_distance", "rr", "outcome", "gross_r", "minutes", "funding"]
    out = rows[[c for c in keep if c in rows]].copy()
    out["p_sl"], out["p_timeout"], out["p_tp"] = p.T
    out["ev_gross"], out["agreement"] = ev_gross(p, rows["rr"].to_numpy(), timeout_r), np.mean(votes, axis=0)
    return out


class Trainer:
    def __init__(self, settings: Settings, progress: Callable[[str, float], None] | None = None,
                 models: tuple[str, ...] | None = None) -> None:
        self.s, self.progress = settings, progress or (lambda text, share: log.info("%3.0f %% %s", share * 100, text))
        self.names = models or (*TREE_MODELS, *(DEEP_MODELS if settings.deep_learning else ()))

    def _create(self, name: str):
        return create(name, self.s.threads, self.s.deep_epochs, self.s.deep_max_samples)

    def run(self, table: pd.DataFrame, sides: dict[int, pd.DataFrame], aux: pd.DataFrame, version: str) -> tuple[Bundle, dict, pd.DataFrame]:
        started = time.time()
        columns = fx.model_columns(table)
        begin = table["available_at"].iloc[0] + WARMUP
        sides = {side: rows[rows["available_at"] >= begin].sort_values("available_at") for side, rows in sides.items()}
        end = table["available_at"].iloc[-1]
        holdout = (end - pd.DateOffset(months=self.s.holdout_months)).floor("D")
        first = max(pd.Timestamp(self.s.first_test, tz="UTC"), (begin + pd.DateOffset(months=12)).ceil("D"))
        if first >= holdout:
            raise ValueError("historique trop court : il faut au moins un an d'entraînement, une période de test et la période finale")
        periods = [(*f, False) for f in folds(first, holdout, self.s.fold_months)] + [(holdout, end + pd.Timedelta("1us"), True)]
        steps, done = len(periods) * 2 * len(self.names) + 2 * MAX_MODELS + 1, 0

        predictions: dict[int, dict[str, list]] = {side: {n: [] for n in self.names} for side in sides}
        kept: dict[int, list[pd.DataFrame]] = {side: [] for side in sides}
        fold_scores: list[dict] = []
        for start, stop, final in periods:
            for side, rows in sides.items():
                train, calibrate, test = split(rows, start, stop)
                if train.sum() < MIN_TRAIN or calibrate.sum() < MIN_CALIBRATION or test.sum() < MIN_TEST:
                    done += len(self.names)
                    continue
                parts = [rows[m] for m in (train, calibrate, test)]
                (xt, st), (xc, sc), (xe, se) = (matrix(table, p, columns) for p in parts)
                yt, yc, ye = (p["outcome"].to_numpy() for p in parts)
                prior = np.bincount(np.r_[yt, yc].astype(int), minlength=3) / (len(yt) + len(yc))
                base = np.tile(prior, (len(ye), 1))
                timeouts = parts[0].loc[parts[0]["outcome"] == 1, "gross_r"]
                block = parts[2].copy()
                block["fold"], block["holdout"], block["timeout_r"] = f"{start:%Y-%m}", final, float(timeouts.mean()) if len(timeouts) else 0.0
                block[["base_sl", "base_timeout", "base_tp"]] = base
                kept[side].append(block)
                for name in self.names:
                    self.progress(f"{SIDES[side].upper()} {start:%Y-%m} {name}", done / steps)
                    model = self._create(name).fit(xt, st, yt, weights(parts[0]))
                    p = Calibrator().fit(model.predict(xc, sc), yc).transform(model.predict(xe, se))
                    predictions[side][name].append(p)
                    fold_scores.append({"side": SIDES[side], "fold": f"{start:%Y-%m}", "holdout": final, "model": name, "count": int(len(ye)),
                                        "log_loss": log_loss(p, ye), "base_log_loss": log_loss(base, ye)})
                    done += 1
        if not all(any(not b["holdout"].iloc[0] for b in blocks) for blocks in kept.values()):
            raise ValueError("trop peu d'occasions pour un test hors échantillon")
        report = {"version": version, "created_at": pd.Timestamp.now(tz="UTC").isoformat(), "data_end": end.isoformat(),
                  "holdout_start": holdout.isoformat(), "models_tested": list(self.names), "fold_scores": fold_scores}
        oos, chosen = self._select(kept, predictions, report)
        self._gate(oos, report)
        self.progress("Modèles finaux", done / steps)
        bundle = self._final(table, sides, aux, columns, chosen, report, end, version)
        report["seconds"] = round(time.time() - started)
        self.progress("Terminé", 1.0)
        return bundle, report, oos

    def _select(self, kept, predictions, report) -> tuple[pd.DataFrame, dict[int, list[str]]]:
        """Choix sur les périodes de test hors période finale, uniquement d'après la qualité des probabilités."""
        comparison, chosen, tables = [], {}, []
        for side, blocks in kept.items():
            rows = pd.concat(blocks)
            y, wf = rows["outcome"].to_numpy(), ~rows["holdout"].to_numpy()
            base = rows[["base_sl", "base_timeout", "base_tp"]].to_numpy()
            whole = {name: np.concatenate(p) for name, p in predictions[side].items()}
            scores = []
            for name, p in whole.items():
                per_fold = [r for r in report["fold_scores"] if r["side"] == SIDES[side] and r["model"] == name and not r["holdout"]]
                entry = {"side": SIDES[side], "model": name, "folds_won": sum(r["log_loss"] < r["base_log_loss"] for r in per_fold), "folds": len(per_fold)}
                for label_, mask in (("test", wf), ("holdout", ~wf)):
                    if not mask.any():
                        continue
                    hit = (y[mask] == 2).astype(float)
                    entry[label_] = {
                        "count": int(mask.sum()), "log_loss": log_loss(p[mask], y[mask]), "base_log_loss": log_loss(base[mask], y[mask]),
                        "skill_pct": (1 - log_loss(p[mask], y[mask]) / log_loss(base[mask], y[mask])) * 100,
                        "brier_tp": brier(p[mask, 2], hit), "base_brier_tp": brier(base[mask, 2], hit),
                        "calibration_error": reliability(p[mask, 2], hit)[1], "tp_rate": float(hit.mean())}
                scores.append(entry)
            scores.sort(key=lambda e: e["test"]["log_loss"])
            useful = [e["model"] for e in scores if e["test"]["skill_pct"] > 0 and e["folds_won"] > e["folds"] / 2]
            chosen[side] = (useful or [scores[0]["model"]])[:MAX_MODELS]
            for e in scores:
                e["selected"], e["useful"] = e["model"] in chosen[side], e["model"] in useful
            comparison += scores
            merged = combine(rows, {n: whole[n] for n in chosen[side]}, rows["timeout_r"].to_numpy())
            merged[["fold", "holdout", "position", "base_tp"]] = rows[["fold", "holdout", "position", "base_tp"]]
            for name in whole:
                merged[f"p_tp_{name}"] = whole[name][:, 2]
            tables.append(merged)
        report["comparison"], report["chosen"] = comparison, {SIDES[s]: names for s, names in chosen.items()}
        return pd.concat(tables).sort_values("available_at", ignore_index=True), chosen

    def _gate(self, oos: pd.DataFrame, report: dict) -> None:
        """Le seuil d'espérance vient des périodes de test. La période finale ne fait que confirmer ou refuser."""
        wf, hold = oos[~oos["holdout"]], oos[oos["holdout"]]
        grid = []
        for value in EV_GRID:
            m = run(wf, BacktestParams(min_expected_value_r=value, risk_per_trade_pct=0.5))["metrics"]
            grid.append({"min_ev": value, "trades": m["trades"], "average_r": m.get("average_r"), "average_r_low": m.get("average_r_low")})
        eligible = [g for g in grid if g["trades"] >= 100 and g["average_r_low"] is not None]
        best = max(eligible, key=lambda g: g["average_r_low"]) if eligible else {"min_ev": 0.10, "trades": 0, "average_r_low": None}
        report["threshold_grid"], report["min_ev"] = grid, best["min_ev"]
        params = BacktestParams(min_expected_value_r=best["min_ev"], risk_per_trade_pct=0.5)
        test, final = run(wf, params)["metrics"], run(hold, params)["metrics"]
        naive = {k: run(part, BacktestParams(strategy="setups", risk_per_trade_pct=0.5))["metrics"] for k, part in (("test", wf), ("holdout", hold))}
        report["backtest"] = {"test": test, "holdout": final, "setups_only": naive}
        report["reliability"] = {}
        for name, part in (("test", wf), ("holdout", hold)):
            if len(part):
                curve, error = reliability(part["p_tp"].to_numpy(), (part["outcome"] == 2).to_numpy(float))
                report["reliability"][name] = {"curve": curve, "error": error}
        useful = all(any(e["useful"] for e in report["comparison"] if e["side"] == s) for s in ("long", "short"))
        hold_skill = None
        if len(hold):
            hit = (hold["outcome"] == 2).to_numpy(float)
            hold_skill = (1 - brier(hold["p_tp"].to_numpy(), hit) / brier(hold["base_tp"].to_numpy(), hit)) * 100
        report["holdout_brier_skill_pct"] = hold_skill
        low = best["average_r_low"]
        checks = [
            {"name": "Chaque direction a un modèle meilleur que le taux de base", "passed": useful, "detail": " ; ".join(f"{s.upper()} : {', '.join(TITLES[n] for n in names)}" for s, names in report["chosen"].items())},
            {"name": "Espérance nette positive en test, borne basse à 90 %", "passed": low is not None and low > 0,
             "detail": "moins de 100 trades" if low is None else f"{low:+.3f} R sur {best['trades']} trades"},
            {"name": "Probabilités meilleures que le taux de base sur la période finale", "passed": hold_skill is not None and hold_skill > 0,
             "detail": "indisponible" if hold_skill is None else f"{hold_skill:+.2f} %"},
            {"name": "Résultat net positif sur la période finale, au moins 20 trades", "passed": final["trades"] >= 20 and final["net_profit"] > 0,
             "detail": f"{final['trades']} trades, {final['net_profit']:+.0f} $ pour 10 000 $"},
            {"name": "Calibration correcte sur la période finale (écart moyen sous 5 points)",
             "passed": report["reliability"].get("holdout", {}).get("error", 1) < 0.05,
             "detail": f"{report['reliability'].get('holdout', {}).get('error', float('nan')) * 100:.1f} points"}]
        report["checks"], report["deployable"] = checks, all(c["passed"] for c in checks)

    def _final(self, table, sides, aux, columns, chosen, report, end, version) -> Bundle:
        """Réentraînement des modèles retenus sur toutes les données, les 6 derniers mois servant à calibrer."""
        models, calibrators, timeout_r, importance = {}, {}, {}, {}
        for side, rows in sides.items():
            cut = end - CALIBRATION
            train, calibrate = rows[rows["label_end"] < cut - EMBARGO], rows[rows["available_at"] >= cut]
            (xt, st), (xc, sc) = matrix(table, train, columns), matrix(table, calibrate, columns)
            models[side], calibrators[side] = {}, {}
            for name in chosen[side]:
                model = self._create(name).fit(xt, st, train["outcome"].to_numpy(), weights(train))
                models[side][name] = model
                calibrators[side][name] = Calibrator().fit(model.predict(xc, sc), calibrate["outcome"].to_numpy())
                if name in TREE_MODELS:
                    total = importance.setdefault(SIDES[side], np.zeros(len(columns) + len(GEOMETRY)))
                    total += model.importance()
            late = train.loc[train["outcome"] == 1, "gross_r"]
            timeout_r[side] = float(late.mean()) if len(late) else 0.0
        names = [*columns, *GEOMETRY]
        report["importance"] = {s: [{"feature": names[i], "share": float(v[i] / v.sum())} for i in np.argsort(-v)[:25]] for s, v in importance.items()}
        auxiliary, report["auxiliary"] = self._auxiliary(table, sides, aux, columns, end)
        recent = table[table["available_at"] >= end - pd.DateOffset(months=12)]
        return Bundle(version, columns, models, calibrators, timeout_r, report["min_ev"], auxiliary, reference(recent, columns))

    def _auxiliary(self, table, sides, aux, columns, end) -> tuple[dict, dict]:
        """Direction à 4 h, volatilité à 4 h, durée probable. Évalués sur les 12 derniers mois avant réentraînement complet."""
        n_jobs = cores(self.s.threads)
        common = {"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 400, "colsample_bytree": 0.4,
                  "subsample": 0.7, "subsample_freq": 1, "reg_lambda": 10, "n_jobs": n_jobs, "random_state": 7, "verbose": -1}
        usable = aux["up"].notna() & (aux["rv_next"] > 0) & (aux["rv_last"] > 0)
        usable &= table["available_at"] >= table["available_at"].iloc[0] + WARMUP
        index = np.flatnonzero(usable.to_numpy())[::4]
        x = table[columns].to_numpy("float32")[index]
        x[~np.isfinite(x)] = np.nan
        when, up = table["available_at"].iloc[index].reset_index(drop=True), aux["up"].to_numpy()[index]
        rv, last = np.log(aux["rv_next"].to_numpy()[index]), np.log(aux["rv_last"].to_numpy()[index])
        cut = end - pd.DateOffset(months=self.s.holdout_months)
        cal = ((when >= cut - CALIBRATION) & (when < cut - EMBARGO)).to_numpy()
        train, test = (when < cut - CALIBRATION - EMBARGO).to_numpy(), (when >= cut).to_numpy()

        def fit_direction(fit: np.ndarray, tune: np.ndarray):
            from sklearn.linear_model import LogisticRegression
            model = LGBMClassifier(objective="binary", **common).fit(x[fit], up[fit])
            return model, LogisticRegression(C=0.5).fit(_logit(model.predict_proba(x[tune])[:, 1]), up[tune])
        model, scaler = fit_direction(train, cal)
        p = scaler.predict_proba(_logit(model.predict_proba(x[test])[:, 1]))[:, 1]
        rate = up[train | cal].mean()
        vol = LGBMRegressor(objective="regression", **common).fit(x[train | cal], (rv - last)[train | cal])
        predicted = vol.predict(x[test]) + last[test]
        metrics = {
            "direction": {"count": int(test.sum()), "brier": brier(p, up[test]), "base_brier": brier(np.full(test.sum(), rate), up[test]),
                          "accuracy_pct": float(((p > 0.5) == up[test]).mean() * 100), "calibration_error": reliability(p, up[test])[1]},
            "volatility": {"mae_log": float(np.abs(predicted - rv[test]).mean()), "naive_mae_log": float(np.abs(last[test] - rv[test]).mean())}}
        recent = (when >= end - CALIBRATION).to_numpy()
        direction = fit_direction(~recent & (when < end - CALIBRATION - EMBARGO).to_numpy(), recent)
        volatility = LGBMRegressor(objective="regression", **common).fit(x, rv - last)
        duration = {}
        for side, rows in sides.items():
            wins = rows[rows["outcome"] == 2]
            if len(wins) >= 300:
                early = wins[wins["available_at"] < cut - EMBARGO]
                late = wins[wins["available_at"] >= cut]
                def fit_duration(part):
                    return LGBMRegressor(objective="quantile", alpha=0.5, **{**common, "min_child_samples": 50}).fit(
                        matrix(table, part, columns)[0], np.log(part["minutes"].to_numpy()))
                if len(early) >= 200 and len(late) >= 30:
                    guess = np.exp(fit_duration(early).predict(matrix(table, late, columns)[0]))
                    metrics[f"duration_{SIDES[side]}"] = {
                        "mae_minutes": float(np.abs(guess - late["minutes"]).mean()),
                        "naive_mae_minutes": float(np.abs(early["minutes"].median() - late["minutes"]).mean())}
                duration[side] = fit_duration(wins)
        return {"direction": direction, "volatility": volatility, "duration": duration}, metrics


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


def direction_probability(bundle: Bundle, x: np.ndarray) -> float:
    model, scaler = bundle.auxiliary["direction"]
    return float(scaler.predict_proba(_logit(model.predict_proba(x)[:, 1]))[0, 1])


def reference(recent: pd.DataFrame, columns: list[str]) -> dict[str, dict]:
    """Répartition de chaque variable continue, pour mesurer la dérive ensuite."""
    out = {}
    for name in columns:
        if name.startswith(("ev15_", "ev1h_", "t_")) or "_reg_" in name:
            continue
        values = recent[name].to_numpy(float)
        values = values[np.isfinite(values)]
        edges = np.unique(np.quantile(values, np.linspace(0.1, 0.9, 9))) if len(values) > 500 else []
        if len(edges) >= 4:
            share = np.bincount(np.searchsorted(edges, values), minlength=len(edges) + 1) / len(values)
            out[name] = {"edges": edges.tolist(), "share": share.tolist()}
    return out
