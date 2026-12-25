"""Recherche de déclics : l'instant rare qui précède un grand mouvement sans que le stop soit touché.

Contrairement à `moments.py`, aucune règle n'est écrite. Des réseaux et des arbres lisent la courbe brute à trois
échelles (1 min, 5 min, 1 h) toutes les 5 minutes et apprennent eux-mêmes à reconnaître l'instant.
1. Chaque période est notée par des modèles entraînés uniquement sur ce qui la précède.
2. Seules les notes les plus hautes déclenchent ; le seuil est fixé avant la période, jamais après.
3. Le résultat est comparé au hasard (mêmes déclenchements, déplacés dans le temps) et corrigé du nombre d'essais.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from btc_ai.config import SL_HARD_LIMIT
from btc_ai.moments import FAMILY_ALPHA, FEE_PCT, SLIPPAGE_PCT, episodes, measure
from btc_ai.plans import MIN_SL_PRICE, MinutePath, cost_r
from btc_ai.registry import clean

log = logging.getLogger(__name__)
MINUTE = 60_000_000
DAY = 1440 * MINUTE
GRID = 5  # un instant examiné toutes les 5 minutes
SCALES = ((1, 60), (5, 72), (60, 96))  # (minutes par bougie, nombre de bougies)
HISTORY = 60 * 97  # minutes nécessaires avant un instant
CHANNELS = 5
RISK_REWARD, HOURS = 5.0, 24  # le « grand mouvement » : 5 fois le risque en 24 h au plus
SHARES = {"très rare": 0.001, "rare": 0.005}  # part des instants qui déclenchent
MODELS = {"tcn": "Réseau à convolutions", "gru": "Réseau récurrent", "arbres": "Arbres sur la courbe", "ensemble": "Vote des trois"}
SIDES = (1, -1)
FIRST_DAYS, TAIL_DAYS, FOLD_DAYS, FINAL_DAYS = 730, 180, 182, 365
MIN_COUNT, MIN_WEEKS, MIN_FINAL = 40, 25, 8
SHIFTS = 20_000


class Curve:
    """Courbe brute à la minute, et ce qu'un modèle peut en voir à chaque instant."""

    def __init__(self, minutes: pd.DataFrame) -> None:
        source = minutes["open_time"].to_numpy("datetime64[us]").astype("int64")
        self.start = int(source[0] - source[0] % (GRID * MINUTE))
        n = int((source[-1] - self.start) // MINUTE) + 1
        at = (source - self.start) // MINUTE
        raw = {}
        for name in ("open", "high", "low", "close", "volume", "buy_volume"):
            x = np.full(n, np.nan)
            x[at] = minutes[name].to_numpy(float)  # une minute absente reste absente
            raw[name] = x
        self.minutes = n
        self.scales = {}
        for size, _ in SCALES:
            self.scales[size] = self._bars(raw, size)
        # ends[k] : nombre de minutes écoulées à l'instant k. La dernière minute visible est ends[k] - 1.
        self.ends = np.arange(GRID, n + 1, GRID)
        self.time = self.start + self.ends * MINUTE
        self.price = raw["close"][self.ends - 1]
        missing = np.r_[0, np.cumsum(np.isnan(raw["close"]))]
        ok = self.ends >= HISTORY
        ok[ok] = missing[self.ends[ok]] == missing[self.ends[ok] - HISTORY]
        self.usable = ok
        # Amplitude horaire moyenne des 24 dernières heures ; le stop vaut au moins 0,5 % du prix et jamais plus de 400.
        hourly = self.scales[60]["high"] - self.scales[60]["low"]
        self.atr = np.full(len(self.ends), np.nan)
        rows = np.flatnonzero(ok)
        self.atr[rows] = np.mean([hourly[self.ends[rows] - 1 - 60 * k] for k in range(24)], axis=0) if len(rows) else np.nan
        self.stop = np.minimum(np.maximum(self.atr, MIN_SL_PRICE * self.price), SL_HARD_LIMIT)
        self.week = ((self.time - self.start) // (7 * DAY)).astype(int)
        average = pd.Series(raw["volume"]).rolling(HISTORY, min_periods=HISTORY).mean().to_numpy()
        self.volume = average[self.ends - 1]

    @staticmethod
    def _bars(raw: dict[str, np.ndarray], size: int) -> dict[str, np.ndarray]:
        """Bougies glissantes : la valeur à la minute i couvre les minutes i - size + 1 à i, jamais la suite."""
        if size == 1:
            return {k: v.astype("float64") for k, v in raw.items()}
        r = {k: pd.Series(raw[k]).rolling(size, min_periods=size) for k in ("high", "low", "volume", "buy_volume")}
        first = np.r_[np.full(size - 1, np.nan), raw["open"][: len(raw["open"]) - size + 1]]
        return {"open": first, "high": r["high"].max().to_numpy(), "low": r["low"].min().to_numpy(), "close": raw["close"],
                "volume": r["volume"].sum().to_numpy(), "buy_volume": r["buy_volume"].sum().to_numpy()}

    def __len__(self) -> int:
        return len(self.ends)

    def look(self, rows: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Ce que voit un modèle : trois séries (bougies, canaux) mesurées en multiples du stop, et le contexte."""
        out, price, stop = [], self.price[rows][:, None], self.stop[rows][:, None]
        for size, count in SCALES:
            bars = self.scales[size]
            index = self.ends[rows][:, None] - 1 - size * np.arange(count - 1, -1, -1)[None, :]
            o, h, l, c, v, b = (bars[k][index] for k in ("open", "high", "low", "close", "volume", "buy_volume"))
            unit = stop * np.sqrt(size / 60)
            flow = np.where(v > 0, b / np.where(v > 0, v, 1) - 0.5, 0.0)
            x = np.stack([(c - o) / unit, (h - l) / unit, (c - price) / (2 * stop * np.sqrt(size * count / 60)),
                          np.log((v / size + 1e-3 * self.volume[rows][:, None]) / (self.volume[rows][:, None] + 1e-12)) / 2, flow * 4], axis=1)
            out.append(np.clip(x, -8, 8).astype("float32"))
        moment = pd.to_datetime(self.time[rows], unit="us")
        hour = (moment.hour + moment.minute / 60).to_numpy(float) * np.pi / 12
        context = np.column_stack([np.sin(hour), np.cos(hour), moment.dayofweek >= 5, self.stop[rows] / self.price[rows] * 100, np.log(self.atr[rows] / self.stop[rows])])
        return out, np.nan_to_num(np.clip(context, -8, 8)).astype("float32")


# --- résumé lisible, pour les arbres et pour décrire un déclic -----------------------------
def summarise(curve: Curve, rows: np.ndarray) -> pd.DataFrame:
    parts = []
    for i in range(0, max(len(rows), 1), 20_000):
        parts.append(_summary(curve, rows[i:i + 20_000]))
    return pd.concat(parts, ignore_index=True)


def _summary(curve: Curve, rows: np.ndarray) -> pd.DataFrame:
    views, context = curve.look(rows)
    out: dict[str, np.ndarray] = {}
    for (size, count), x, spans in zip(SCALES, views, ((5, 15, 60), (6, 24, 72), (6, 24, 96)), strict=True):
        scale = 2 * np.sqrt(size * count / 60)
        for n in spans:
            label = _span(size * n)
            start = x[:, 2, -n - 1] if n < count else x[:, 2, 0]
            recent = x[:, :, -n:]
            out[f"mouvement du prix sur {label} (en SL)"] = -start * scale
            out[f"amplitude moyenne des bougies de {_span(size)} sur {label}"] = recent[:, 1].mean(1)
            out[f"volume sur {label} par rapport à la normale"] = np.exp(2 * recent[:, 3]).mean(1)
            out[f"flux acheteur moins vendeur sur {label} (%)"] = recent[:, 4].mean(1) * 25
            path = recent[:, 2] * scale
            out[f"distance au plus haut de {label} (en SL)"] = path.max(1)
            out[f"distance au plus bas de {label} (en SL)"] = -path.min(1)
            moves = np.abs(np.diff(path, axis=1)).sum(1)
            out[f"régularité du mouvement sur {label} (0 = agité, 1 = droit)"] = np.abs(path[:, -1] - path[:, 0]) / np.where(moves > 0, moves, 1)
        out[f"dernière bougie de {_span(size)} (en SL)"] = x[:, 0, -1] * np.sqrt(size / 60)
        out[f"accélération des bougies de {_span(size)}"] = x[:, 1, -5:].mean(1) / np.maximum(x[:, 1].mean(1), 1e-3)
    out |= {"heure (sinus)": context[:, 0], "heure (cosinus)": context[:, 1], "week-end": context[:, 2], "SL en % du prix": context[:, 3], "agitation horaire / SL": np.exp(context[:, 4])}
    return pd.DataFrame(out).astype("float32")


def _span(minutes: int) -> str:
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h" if minutes <= 1440 else f"{minutes // 1440} jours"


# --- résultats ----------------------------------------------------------------------------
class Results:
    """Pour chaque instant et chaque sens : le grand mouvement est-il venu avant le stop ?"""

    def __init__(self, curve: Curve, path: MinutePath) -> None:
        n = len(curve)
        self.win = np.full((2, n), np.nan, "float32")
        self.net = np.full((2, n), np.nan, "float32")
        self.end = np.zeros((2, n), "int64")
        cost = cost_r(curve.price, curve.stop, FEE_PCT, SLIPPAGE_PCT)
        rows = np.flatnonzero(curve.usable)
        for k, side in enumerate(SIDES):
            for i in rows:
                price, d = curve.price[i], curve.stop[i]
                found = path.resolve(int(curve.time[i]), side, price - side * d, price + side * RISK_REWARD * d, HOURS * 60)
                if found:
                    self.win[k, i] = found["outcome"] == "tp"
                    self.net[k, i] = side * (found["price"] - price) / d - cost[i]
                    self.end[k, i] = found["exit_us"]
        self.known = np.isfinite(self.net).all(0) & curve.usable


# --- modèles ------------------------------------------------------------------------------
def _net(kind: str, hidden: int = 24):
    import torch
    from torch import nn

    class Reader(nn.Module):
        """Une branche par échelle ; chaque branche ne reçoit que des bougies déjà fermées."""

        def __init__(self) -> None:
            super().__init__()
            if kind == "gru":
                self.branches = nn.ModuleList(nn.GRU(CHANNELS, hidden, batch_first=True) for _ in SCALES)
            else:
                self.branches = nn.ModuleList(nn.Sequential(
                    nn.Conv1d(CHANNELS, hidden, 5, 2, 2), nn.ReLU(), nn.Conv1d(hidden, hidden, 5, 2, 2), nn.ReLU(),
                    nn.Conv1d(hidden, hidden, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.LazyLinear(hidden)) for _ in SCALES)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(3 * hidden + 5, 48), nn.ReLU(), nn.Dropout(0.2), nn.Linear(48, 2))

        def forward(self, views, context):
            if kind == "gru":
                seen = [branch(x.transpose(1, 2))[0][:, -1] for branch, x in zip(self.branches, views, strict=True)]
            else:
                seen = [branch(x) for branch, x in zip(self.branches, views, strict=True)]
            return self.head(torch.cat([*seen, context], 1))
    net = Reader()
    net([torch.zeros(1, CHANNELS, count) for _, count in SCALES], torch.zeros(1, 5))
    return net


class Deep:
    def __init__(self, kind: str, seed: int, threads: int, epochs: int, samples: int) -> None:
        self.kind, self.seed, self.threads, self.epochs, self.samples = kind, seed, threads, epochs, samples

    def fit(self, curve: Curve, results: Results, train: np.ndarray, check: np.ndarray) -> Deep:
        import torch
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        net = _net(self.kind)
        optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
        loss_of = torch.nn.BCEWithLogitsLoss()
        held = np.sort(rng.choice(check, min(12_000, len(check)), replace=False))
        held_x, held_y = self._tensors(curve, held), torch.from_numpy(results.win[:, held].T)
        best, state = np.inf, None
        for _ in range(self.epochs):  # chaque passage relit d'autres instants de toute la courbe disponible
            rows = rng.choice(train, min(self.samples, len(train)), replace=False)
            net.train()
            for i in range(0, len(rows), 256):
                part = rows[i:i + 256]
                optimizer.zero_grad()
                loss_of(net(*self._tensors(curve, part)), torch.from_numpy(results.win[:, part].T)).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            net.eval()
            with torch.no_grad():
                score = float(loss_of(net(*held_x), held_y))
            if score < best:
                best, state = score, {k: v.clone() for k, v in net.state_dict().items()}
        self.state = {k: v.numpy() for k, v in (state or net.state_dict()).items()}
        return self

    @staticmethod
    def _tensors(curve: Curve, rows: np.ndarray):
        import torch
        views, context = curve.look(rows)
        return [torch.from_numpy(v) for v in views], torch.from_numpy(context)

    def predict(self, curve: Curve, rows: np.ndarray) -> np.ndarray:
        import torch
        net = _net(self.kind)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in self.state.items()})
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 4096):
                out.append(torch.sigmoid(net(*self._tensors(curve, rows[i:i + 4096]))).numpy())
        return np.concatenate(out).T


class Trees:
    def __init__(self, seed: int, threads: int, samples: int) -> None:
        self.seed, self.threads, self.samples = seed, threads, samples

    def fit(self, curve: Curve, results: Results, train: np.ndarray, check: np.ndarray) -> Trees:
        from lightgbm import LGBMClassifier
        rows = np.sort(np.random.default_rng(self.seed).choice(train, min(self.samples, len(train)), replace=False))
        x = summarise(curve, rows).to_numpy()
        self.models = [LGBMClassifier(n_estimators=250, num_leaves=15, learning_rate=0.03, min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.4,
                                      reg_lambda=10, n_jobs=self.threads, random_state=self.seed, verbose=-1).fit(x, results.win[k, rows].astype(int)) for k in range(2)]
        return self

    def predict(self, curve: Curve, rows: np.ndarray) -> np.ndarray:
        x = summarise(curve, rows).to_numpy()
        return np.stack([m.predict(x, raw_score=True) for m in self.models])


class Panel:
    """Les trois lecteurs, leur vote et leurs seuils, tels qu'ils étaient connus à une date donnée."""

    def __init__(self, seed: int, threads: int, epochs: int, samples: int) -> None:
        self.members = {"tcn": Deep("tcn", seed, threads, epochs, samples), "gru": Deep("gru", seed + 1, threads, epochs, samples), "arbres": Trees(seed + 2, threads, samples)}

    def fit(self, curve: Curve, results: Results, train: np.ndarray, tail: np.ndarray) -> Panel:
        for model in self.members.values():
            model.fit(curve, results, train, tail)
        raw = {name: model.predict(curve, tail) for name, model in self.members.items()}
        self.reference = {name: np.sort(x, axis=1)[:, ::max(1, x.shape[1] // 20_000)] for name, x in raw.items()}
        scores = self._ranked(raw)
        # Seuils fixés sur les 180 jours qui précèdent la période notée, que les modèles n'ont pas appris.
        self.limits = {(name, share): np.quantile(scores[name], 1 - SHARES[share], axis=1) for name in MODELS for share in SHARES}
        return self

    def _ranked(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Le vote additionne des rangs, transformés pour que seul un accord sur un instant exceptionnel compte."""
        out, votes = dict(raw), []
        for name, x in raw.items():
            ref = self.reference[name]
            rank = np.stack([np.searchsorted(ref[k], x[k]) / (ref.shape[1] + 1) for k in range(2)])
            votes.append(-np.log(1 - np.clip(rank, 0, 1 - 1e-5)))
        out["ensemble"] = np.mean(votes, axis=0) + 1e-6 * raw["tcn"]
        return out

    def scores(self, curve: Curve, rows: np.ndarray) -> dict[str, np.ndarray]:
        return self._ranked({name: model.predict(curve, rows) for name, model in self.members.items()})


# --- épreuve ------------------------------------------------------------------------------
def shifted_p(net: np.ndarray, rows: np.ndarray, chosen: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Probabilité que les mêmes déclenchements, déplacés en bloc dans le temps, fassent aussi bien, et leur moyenne."""
    place = np.searchsorted(rows, chosen)
    values, n = net[rows].astype("float64"), len(rows)
    gap = min(2 * 288, n // 4)
    means = np.empty(SHIFTS)
    for i in range(0, SHIFTS, 500):
        moves = rng.integers(gap, n - gap, 500)
        means[i:i + 500] = values[(place[None, :] + moves[:, None]) % n].mean(1)
    return float((1 + (means >= values[place].mean()).sum()) / (SHIFTS + 1)), float(means.mean())


def excursion(path: MinutePath, start: int, end: int, side: int, price: float, stop: float) -> tuple[float, float]:
    """Pire recul et meilleure avance pendant la position, en multiples du stop."""
    i, j = np.searchsorted(path.time, [start, end])
    high, low = path.high[i:j].max(), path.low[i:j].min()
    worst, best = (price - low, high - price) if side > 0 else (high - price, price - low)
    return float(max(worst, 0) / stop), float(max(best, 0) / stop)


def hunt(minutes: pd.DataFrame, run: int, progress: Callable[[str, float, dict], bool] = lambda *_: True, epochs: int = 6, samples: int = 40_000, threads: int = 0,
         seed: int = 0, first_days: int = FIRST_DAYS, fold_days: int = FOLD_DAYS, tail_days: int = TAIL_DAYS, final_days: int = FINAL_DAYS) -> tuple[dict, dict]:
    """Rejoue toute la courbe dans l'ordre. Renvoie le rapport, et les modèles à surveiller en direct."""
    started, threads = time.time(), threads or max(1, (os.cpu_count() or 1) - ((os.cpu_count() or 1) > 2))
    progress("Lecture de la courbe à la minute", 0, {})
    curve, path = Curve(minutes), MinutePath(minutes)
    progress("Pour chaque instant : le grand mouvement est-il venu avant le stop ?", 0.01, {})
    results = Results(curve, path)
    known = np.flatnonzero(results.known)
    first, last = int(curve.time[known[0]]), int(curve.time[known[-1]])
    final_from = last - final_days * DAY
    bounds = [first + first_days * DAY]
    while bounds[-1] + 1.5 * fold_days * DAY < last:
        bounds.append(bounds[-1] + fold_days * DAY)
    bounds.append(last + 1)
    if len(bounds) < 3:
        raise ValueError("historique trop court pour cette recherche")
    purge = HOURS * 60 * MINUTE

    def train_until(limit: int, number: int) -> Panel:
        moment = curve.time[known]
        tail = known[(moment >= limit - tail_days * DAY) & (moment < limit - purge)]
        train = known[moment < limit - tail_days * DAY - purge]
        return Panel(1000 * run + 10 * number + seed, threads, epochs, samples).fit(curve, results, train, tail)

    fired = {(m, s, k): [] for m in MODELS for s in SHARES for k in range(2)}
    tested, folds = [], len(bounds) - 1
    for f in range(folds):
        go_on = progress(f"Période {f + 1} sur {folds} : apprentissage sur le passé, puis lecture de {pd.Timestamp(bounds[f], unit='us'):%m/%Y} et de la suite", 0.05 + 0.85 * f / (folds + 1), {})
        if not go_on:
            raise KeyboardInterrupt("recherche arrêtée avant la fin : aucun résultat partiel n'est retenu")
        panel = train_until(bounds[f], f)
        rows = known[(curve.time[known] >= bounds[f]) & (curve.time[known] < bounds[f + 1])]
        tested.append(rows)
        scores = panel.scores(curve, rows)
        for (m, s, k), found in fired.items():
            found.append(rows[scores[m][k] >= panel.limits[m, s][k]])
    everything = np.concatenate(tested)
    zones = {"test": everything[curve.time[everything] < final_from - purge], "final": everything[curve.time[everything] >= final_from]}
    rng, alpha, entries = np.random.default_rng(run), FAMILY_ALPHA / 2**run, []
    for (m, s, k), found in fired.items():
        hits, parts = np.concatenate(found), {}
        for name, rows in zones.items():
            chosen = episodes(np.intersect1d(hits, rows), curve.time, results.end[k], results.net[k])
            values = results.net[k][chosen].astype(float)
            parts[name] = measure(values, curve.week[chosen]) | {"baseline_r": float(results.net[k][rows].mean()), "moves": int(results.win[k][chosen].sum()), "usual_moves": float(results.win[k][rows].mean()), "rows": chosen}
        t = parts["test"]
        enough = t["count"] >= MIN_COUNT and t["weeks"] >= MIN_WEEKS
        luck, _ = shifted_p(results.net[k], zones["test"], t["rows"], rng) if enough else (1.0, 0.0)
        entries.append({"model": m, "share": s, "k": k, "periods": parts, "p": max(t["p"], luck) if enough else 1.0, "luck": luck})
    entries.sort(key=lambda e: e["p"])
    still = True
    for rank, e in enumerate(entries):  # Holm : toutes les combinaisons essayées comptent
        still = still and e["p"] <= alpha / (len(entries) - rank)
        e["passed"] = still
    progress("Description des meilleurs déclics", 0.92, {})
    usual = summarise(curve, np.sort(rng.choice(zones["test"], min(20_000, len(zones["test"])), replace=False)))
    out = [describe(curve, results, path, e, f"D{run}-{i + 1}", usual) for i, e in enumerate(entries)]
    confirmed = [m for m in out if m["status"] == "confirmé"]
    report = {"run": run, "created_at": pd.Timestamp.now(tz="UTC").isoformat(), "alpha": alpha, "tried": len(entries), "instants": int(len(everything)), "folds": folds,
              "risk_reward": RISK_REWARD, "hours": HOURS, "models": MODELS, "zones": {n: [_iso(curve.time[r[0]]), _iso(curve.time[r[-1]])] for n, r in zones.items()}, "confirmed": len(confirmed)}
    # Le direct est le seul terrain entièrement neuf : on y suit les confirmés, sinon le meilleur de chaque sens.
    watched = confirmed or [next(m for m in out if m["side"] == side) for side in ("LONG", "SHORT")]
    progress("Dernier apprentissage, pour la surveillance en direct", 0.94, {})
    live = {"panel": train_until(last + purge, folds), "watched": [{"id": m["id"], "status": m["status"], "model": m["model"], "share": m["share"], "side": m["side"], "criteria": m["criteria"]} for m in watched]}
    # Tous les résultats chiffrés sont gardés ; seuls les plus proches sont détaillés.
    shown = {m["id"] for m in [*confirmed, *out[:4], *watched]}
    for m in out:
        if m["id"] not in shown:
            m["path"], m["occurrences"] = [], []
    report |= {"triggers": out, "seconds": round(time.time() - started)}
    return clean(report), live


def _iso(us: int) -> str:
    return pd.Timestamp(int(us), unit="us", tz="UTC").isoformat()


def describe(curve: Curve, results: Results, path: MinutePath, e: dict, number: str, usual: pd.DataFrame) -> dict:
    k, parts = e["k"], e["periods"]
    side, rows = SIDES[k], np.concatenate([p.pop("rows") for p in parts.values()]).astype(int)
    t, f = parts["test"], parts["final"]
    checks = [
        {"name": f"Au moins {MIN_COUNT} déclenchements sur {MIN_WEEKS} semaines différentes", "passed": t["count"] >= MIN_COUNT and t["weeks"] >= MIN_WEEKS, "detail": f"{t['count']} sur {t['weeks']} semaines"},
        {"name": "Gagne plus que le hasard, corrigé du nombre d'essais", "passed": e["passed"], "detail": f"{t['mean_r'] or 0:+.2f} R, p = {e['p']:.4f}"},
        {"name": f"Encore positif sur la dernière année, au moins {MIN_FINAL} déclenchements", "passed": f["count"] >= MIN_FINAL and (f["mean_r"] or -9) > 0, "detail": f"{f['count']} déclenchements, {f['mean_r'] or 0:+.2f} R"}]
    values = results.net[k][rows].astype(float)
    swings = [excursion(path, int(curve.time[i]), int(results.end[k][i]), side, curve.price[i], curve.stop[i]) for i in rows if results.win[k][i] == 1]
    years = pd.DataFrame({"year": pd.to_datetime(curve.time[rows], unit="us").year, "r": values}).groupby("year")["r"].agg(["size", "mean"])
    return {"id": number, "model": e["model"], "share": e["share"], "side": "LONG" if side > 0 else "SHORT", "status": "confirmé" if all(c["passed"] for c in checks) else "non confirmé",
            "p": e["p"], "checks": checks, "periods": parts, "criteria": portrait(curve, rows, usual), "years": [{"year": int(y), "count": int(r["size"]), "mean_r": float(r["mean"])} for y, r in years.iterrows()],
            "worst_dip_r": float(np.median([a for a, _ in swings])) if swings else None, "path": average(curve, rows),
            "occurrences": [{"time": _iso(curve.time[i]), "price": float(curve.price[i]), "stop": float(curve.stop[i]), "net_r": float(results.net[k][i])} for i in rows[-20:][::-1]]}


def portrait(curve: Curve, rows: np.ndarray, usual: pd.DataFrame, size: int = 5) -> list[str]:
    """Ce qui distingue le plus ces instants des instants ordinaires. Une description, pas la règle du modèle."""
    if len(rows) < 10:
        return []
    here, spread = summarise(curve, rows), (usual.quantile(0.75) - usual.quantile(0.25)).replace(0, np.nan)
    middle, normal = here.median(), usual.median()
    gap = ((middle - normal) / spread).drop(["heure (sinus)", "heure (cosinus)", "week-end"]).dropna()
    chosen: list[str] = []
    for name in gap.abs().sort_values(ascending=False).index:
        if all(abs(here[name].corr(here[c])) < 0.7 for c in chosen):
            chosen.append(name)
        if len(chosen) == size:
            break
    return [f"{name} : {middle[name]:.2f} (d'habitude {normal[name]:.2f})".replace(".", ",") for name in chosen]


def average(curve: Curve, rows: np.ndarray, before: int = 72, after: int = 144) -> list[dict]:
    """Prix moyen autour du déclic, en multiples du SL, une valeur toutes les 15 minutes."""
    offsets = np.arange(-before, after + 1, 3)
    good = rows[(rows >= before) & (rows + after < len(curve))]
    if len(good) < 5:
        return []
    moves = (curve.price[good[:, None] + offsets] - curve.price[good][:, None]) / curve.stop[good][:, None]
    return [{"hour": round(float(h) * GRID / 60, 2), "value": float(v)} for h, v in zip(offsets, np.nanmean(moves, axis=0), strict=True)]


# --- stockage et direct -------------------------------------------------------------------
class DeclicBook:
    def __init__(self, data_dir: Path) -> None:
        self.root = Path(data_dir) / "declics"
        self.root.mkdir(parents=True, exist_ok=True)
        self._loaded: tuple[float, dict | None] = (-1.0, None)

    def save(self, report: dict, live: dict) -> None:
        temp = self.root / "live.tmp"
        joblib.dump(live, temp)
        temp.replace(self.root / "live.joblib")
        (self.root / f"{report['run']}.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")

    def reports(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.root.glob("[0-9]*.json"), key=lambda p: -int(p.stem))]

    def live(self) -> dict | None:
        file = self.root / "live.joblib"
        if not file.exists():
            return None
        stamp = file.stat().st_mtime
        if stamp != self._loaded[0]:
            self._loaded = (stamp, joblib.load(file))
        return self._loaded[1]

    def detect(self, minutes: pd.DataFrame, at: pd.Timestamp) -> list[dict] | None:
        """Déclics présents à l'instant `at`. None si la dernière minute n'est pas encore arrivée ou s'il manque des données."""
        live = self.live()
        if live is None:
            return []
        curve = Curve(minutes)
        if int(curve.time[-1]) != at.value // 1000 or not curve.usable[-1]:
            return None
        row = np.array([len(curve) - 1])
        scores, price, stop, out = live["panel"].scores(curve, row), float(curve.price[-1]), float(curve.stop[-1]), []
        for w in live["watched"]:
            k = 0 if w["side"] == "LONG" else 1
            if scores[w["model"]][k][0] >= live["panel"].limits[w["model"], w["share"]][k]:
                side = SIDES[k]
                out.append({"id": w["id"], "status": w["status"], "criteria": w["criteria"], "side": side, "entry": price, "sl": price - side * stop, "tp": price + side * RISK_REWARD * stop,
                            "sl_distance": stop, "tp_distance": RISK_REWARD * stop, "rr": RISK_REWARD, "horizon": HOURS * 60, "cost_r": float(cost_r(price, stop, FEE_PCT, SLIPPAGE_PCT))})
        return out
