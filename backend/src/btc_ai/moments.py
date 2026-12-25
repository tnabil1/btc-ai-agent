"""Recherche en boucle de moments qui se répètent, puis vérification et définition de leurs critères.

Une recherche assez longue trouve toujours quelque chose, même dans du bruit. D'où quatre garde-fous :
1. Les chercheurs ne voient que la première partie de la courbe (découverte).
2. Chaque tour est refait sur des résultats décalés dans le temps : on mesure ce que le hasard seul produit.
3. Les meilleurs candidats sont vérifiés UNE fois sur la suite de la courbe, avec correction du nombre d'essais.
4. Relancer une recherche durcit l'exigence de la suivante, puis le direct tranche.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.cluster import MiniBatchKMeans
from sklearn.tree import DecisionTreeRegressor

from btc_ai import features as fx
from btc_ai import technical as ta
from btc_ai.config import SL_HARD_LIMIT
from btc_ai.plans import MIN_SL_PRICE, MinutePath, cost_r
from btc_ai.registry import clean

log = logging.getLogger(__name__)
HOUR_US = 3_600_000_000
DISCOVERY, CONFIRMATION = 0.60, 0.25  # le reste est la période finale
GEOMETRIES = ((2.0, 12), (3.0, 24), (5.0, 72))  # Risk/Reward, durée maximale en heures
COMBOS = [(side, rr, hours) for side in (1, -1) for rr, hours in GEOMETRIES]
MIN_EPISODES, FOLDS, MIN_T = 60, 4, 2.5
MIN_WEEKS = 40  # semaines différentes : 60 occurrences dans le même mois ne sont pas une répétition
MAX_TESTED = 12
FAMILY_ALPHA = 0.05
SHAPE_HOURS = (24, 48, 96, 168)
SEARCHERS = {"arbres": "Arbres de décision", "genetique": "Évolution génétique", "formes": "Formes de la courbe", "neuronal": "Réseau de neurones"}
FEE_PCT, SLIPPAGE_PCT = 0.05, 0.02


# --- critères ---------------------------------------------------------------------------
TIMEFRAMES = {"m15": "15 min", "m5": "5 min", "h1": "1 h", "h4": "4 h", "h12": "12 h", "d1": "1 jour"}
NAMES = {
    "ret1": "variation sur 1 bougie (en ATR)", "ret4": "variation sur 4 bougies (en ATR)", "ret16": "variation sur 16 bougies (en ATR)", "rsi": "RSI", "rsi_d3": "variation du RSI sur 3 bougies",
    "macd": "histogramme MACD (en ATR)", "macd_d1": "variation du MACD (en ATR)", "ema20": "écart à l'EMA 20 (en ATR)", "ema50": "écart à l'EMA 50 (en ATR)", "ema200": "écart à l'EMA 200 (en ATR)",
    "ema_fan": "écart EMA 20 / EMA 50 (en ATR)", "bb_pos": "position dans les Bollinger (0 = bas, 1 = haut)", "bb_width": "largeur des Bollinger (en ATR)", "adx": "ADX", "di": "DI+ moins DI-",
    "stoch": "Stochastic RSI", "stoch_d": "Stochastic RSI, %K moins %D", "vwap20": "écart au VWAP 20 (en ATR)", "atr_pct": "ATR (% du prix)", "atr_rank": "rang de volatilité sur 200 bougies",
    "obv": "pente de l'OBV", "vol_ratio": "volume / volume moyen", "buy": "part d'achats au-dessus de 50 %", "buy10": "part d'achats au-dessus de 50 %, 10 bougies", "range_pos": "position dans le range de 50 bougies",
    "trend_score": "structure des sommets et creux (-2 à +2)", "fib": "retracement de Fibonacci", "leg": "sens de la dernière jambe", "sup_dist": "distance au support (en ATR)", "res_dist": "distance à la résistance (en ATR)",
    "upline": "écart à la ligne de tendance basse (en ATR)", "downline": "écart à la ligne de tendance haute (en ATR)", "n_long": "figures haussières récentes", "n_short": "figures baissières récentes",
    "reg_trend": "tendance (-1, 0, +1)", "reg_vol": "volatilité (-1, 0, +1)", "reg_phase": "phase (-1 distribution, +1 accumulation)"}
OTHERS = {
    "d_oi_1h": "Open interest, variation 1 h (%)", "d_oi_4h": "Open interest, variation 4 h (%)", "d_oi_24h": "Open interest, variation 24 h (%)", "d_basis": "Écart perpétuel / spot (%)", "d_taker": "Ratio achats / ventes agressifs",
    "d_ls_z": "Ratio long/short, écart à la normale", "d_ls_top_z": "Ratio long/short des gros comptes, écart à la normale", "d_funding": "Funding (pour 10 000)", "d_funding_gap": "Funding Binance moins Bybit (pour 10 000)",
    "d_perp_share": "Volume perpétuel / spot", "x_fear": "Fear and Greed", "x_fear_d7": "Fear and Greed, variation 7 jours", "x_mvrv": "MVRV", "x_mvrv_d30": "MVRV, variation 30 jours", "x_dxy_d20": "Dollar, variation 20 jours (%)",
    "x_us2y_d20": "Taux US 2 ans, variation 20 jours", "x_addr_d30": "Adresses actives, variation 30 jours (%)", "m1_rv15": "Volatilité 1 min sur 15 min", "m1_rv60": "Volatilité 1 min sur 1 h", "m1_rv240": "Volatilité 1 min sur 4 h",
    "m1_flow15": "Déséquilibre acheteurs, 15 min", "m1_flow60": "Déséquilibre acheteurs, 1 h", "m1_ret5": "Variation sur 5 min (%)", "t_sin": "Heure (sinus)", "t_cos": "Heure (cosinus)", "t_weekend": "Week-end",
    "mtf_sum": "Somme des tendances sur 5 échelles", "mtf_conflict": "Conflit entre échelles"}
PERCENT = {"rsi", "rsi_d3", "adx", "di", "stoch", "stoch_d", "buy", "buy10", "atr_rank"}


def title(column: str) -> tuple[str, float]:
    """Nom lisible d'une variable et facteur d'affichage."""
    if column in OTHERS:
        return OTHERS[column], 100.0 if column in ("x_fear", "x_fear_d7", "m1_flow15", "m1_flow60") else 1.0
    prefix, _, rest = column.partition("_")
    if prefix in ("ev15", "ev1h"):
        return f"{ta.LABELS.get(rest, rest)} ({'15 min' if prefix == 'ev15' else '1 h'})", 1.0
    return f"{NAMES.get(rest, rest)}, {TIMEFRAMES.get(prefix, prefix)}", 100.0 if rest in PERCENT else 1.0


@dataclass(frozen=True)
class Rule:
    """Conditions simultanées sur des variables connues à l'instant de la décision."""
    conditions: tuple[tuple[str, str, float], ...]
    searcher: str

    def mask(self, c: Context) -> np.ndarray:
        out = np.ones(len(c), bool)
        for column, op, value in self.conditions:
            x = c.column(column)
            out &= (x > value) if op == ">" else (x <= value)  # une valeur absente ne valide jamais une condition
        return out

    def describe(self) -> list[str]:
        out = []
        for column, op, value in self.conditions:
            name, factor = title(column)
            if column.startswith(("ev15_", "ev1h_", "t_weekend", "mtf_conflict")):
                out.append(f"{name} : {'oui' if op == '>' else 'non'}")
            else:
                out.append(f"{name} {'supérieur à' if op == '>' else 'inférieur ou égal à'} {f'{value * factor:.4g}'.replace('.', ',')}")
        return out


@dataclass(frozen=True, eq=False)
class Shape:
    """La courbe des dernières heures ressemble à un modèle, quels que soient le prix et l'amplitude."""
    template: np.ndarray
    similarity: float
    searcher: str = "formes"

    def mask(self, c: Context) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return c.windows(len(self.template)) @ self.template / len(self.template) >= self.similarity

    def describe(self) -> list[str]:
        return [f"Forme des {len(self.template)} dernières heures semblable au modèle à {self.similarity * 100:.0f} % au moins (corrélation)"]


@dataclass(frozen=True, eq=False)
class Neural:
    """Un auto-encodeur résume les 16 dernières heures (prix, volume, flux) ; le moment est une zone de ce résumé."""
    network: dict
    center: np.ndarray
    radius: float
    searcher: str = "neuronal"

    def mask(self, c: Context) -> np.ndarray:
        return np.linalg.norm(c.embedding(self.network) - self.center, axis=1) <= self.radius

    def describe(self) -> list[str]:
        return ["Prix, volume et flux acheteur des 16 dernières heures proches du modèle appris par le réseau",
                f"Distance au modèle de {self.radius:.3g} au plus"]


# --- données ----------------------------------------------------------------------------
class Context:
    """Une ligne par heure pleine. Le même objet sert à la recherche et au direct."""

    def __init__(self, table: pd.DataFrame, columns: list[str]) -> None:
        table = table.reset_index(drop=True)
        when = table["available_at"]
        self.rows = np.flatnonzero((when.dt.minute == 0).to_numpy())
        self.table, self.columns = table, columns
        self.time = when.to_numpy("datetime64[us]").astype("int64")[self.rows]
        self.close = table["close"].to_numpy(float)[self.rows]
        self.usable = (table["bars_since_gap"].to_numpy(float) >= fx.MIN_CONTIGUOUS)[self.rows]
        self._columns: dict[str, np.ndarray] = {}
        self._windows: dict[int, np.ndarray] = {}
        self._embedding: tuple[int, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def column(self, name: str) -> np.ndarray:
        if name not in self._columns:
            self._columns[name] = self.table[name].to_numpy("float32")[self.rows]
        return self._columns[name]

    def windows(self, hours: int) -> np.ndarray:
        """Courbes normalisées (moyenne 0, écart-type 1). NaN s'il manque une heure."""
        if hours not in self._windows:
            out = np.full((len(self), hours), np.nan, "float32")
            if len(self) >= hours:
                view = np.lib.stride_tricks.sliding_window_view(np.log(self.close), hours)
                complete = self.time[hours - 1:] - self.time[:len(self) - hours + 1] == (hours - 1) * HOUR_US
                spread = view.std(1, keepdims=True)
                z = (view - view.mean(1, keepdims=True)) / np.where(spread > 0, spread, np.nan)
                out[hours - 1:][complete] = z[complete]
            self._windows[hours] = out
        return self._windows[hours]

    def embedding(self, network: dict) -> np.ndarray:
        if self._embedding is None or self._embedding[0] != id(network):
            self._embedding = (id(network), encode(network, self.table, self.rows))
        return self._embedding[1]


@dataclass
class Outcomes:
    """Résultat net, en R, d'une entrée à chaque heure, pour chaque sens et chaque objectif."""
    net: np.ndarray  # (combinaisons, heures)
    end: np.ndarray  # fin de la position, en microsecondes
    week: np.ndarray


def stop_distance(price: np.ndarray, atr_pct: np.ndarray) -> np.ndarray:
    """1 ATR horaire, au moins 0,5 % du prix ; rejeté (NaN) si l'ATR exige plus de 400 unités."""
    atr = price * atr_pct / 100
    distance = np.maximum(atr, np.minimum(MIN_SL_PRICE * price, SL_HARD_LIMIT))
    return np.where(distance <= SL_HARD_LIMIT, distance, np.nan)


def outcomes(c: Context, path: MinutePath, fee_pct: float = FEE_PCT, slippage_pct: float = SLIPPAGE_PCT) -> Outcomes:
    distance = stop_distance(c.close, c.column("h1_atr_pct").astype(float))
    net, end = np.full((len(COMBOS), len(c)), np.nan), np.zeros((len(COMBOS), len(c)), "int64")
    valid = np.flatnonzero(np.isfinite(distance) & c.usable)
    for k, (side, rr, hours) in enumerate(COMBOS):
        for i in valid:
            price, d = c.close[i], distance[i]
            found = path.resolve(int(c.time[i]), side, price - side * d, price + side * rr * d, hours * 60)
            if found:
                net[k, i] = side * (found["price"] - price) / d - cost_r(price, d, fee_pct, slippage_pct)
                end[k, i] = found["exit_us"]
    return Outcomes(net.astype("float32"), end, ((c.time - c.time[0]) // (7 * 24 * HOUR_US)).astype(int))


# --- mesure -----------------------------------------------------------------------------
def episodes(hits: np.ndarray, time_us: np.ndarray, end: np.ndarray, net: np.ndarray) -> np.ndarray:
    """Occurrences successives, sans chevauchement : une nouvelle ne compte qu'une fois la précédente terminée."""
    hits = hits[np.isfinite(net[hits])]
    if not len(hits):
        return hits
    times, out, i = time_us[hits], [], 0
    while i < len(hits):
        out.append(hits[i])
        i = max(i + 1, int(np.searchsorted(times, end[hits[i]])))
    return np.array(out)


def measure(values: np.ndarray, weeks: np.ndarray) -> dict:
    """Moyenne et significativité, en regroupant par semaine les occurrences voisines."""
    n = len(values)
    if n < 2:
        return {"count": n, "weeks": n, "mean_r": float(values.mean()) if n else None, "t": 0.0, "p": 1.0, "win_rate": None}
    mean = float(values.mean())
    sums = np.bincount(np.unique(weeks, return_inverse=True)[1], weights=values - mean)
    groups = len(sums)
    grouped = np.sqrt((sums**2).sum() * groups / max(groups - 1, 1)) / n
    # Avec peu de semaines, l'erreur groupée peut s'annuler par hasard et gonfler le score (défaut de la version 1.1).
    # L'incertitude n'est donc jamais inférieure à celle d'occurrences indépendantes.
    error = max(grouped, float(values.std(ddof=1)) / np.sqrt(n))
    t = mean / error if error > 0 and groups > 5 else 0.0
    return {"count": n, "weeks": groups, "mean_r": mean, "t": float(t), "p": float(st.t.sf(t, groups - 1)) if t else 1.0, "win_rate": float((values > 0).mean())}


@dataclass
class Candidate:
    rule: object
    combo: int
    hits: np.ndarray
    score: float
    discovery: dict
    extra: dict = field(default_factory=dict)


class Search:
    """Un terrain de recherche : la partie découverte, avec de vrais résultats ou des résultats décalés (hasard)."""

    def __init__(self, c: Context, o: Outcomes, rows: np.ndarray, rng: np.random.Generator, shift: int = 0) -> None:
        self.c, self.o, self.rows, self.rng = c, o, rows, rng
        self.allowed = np.zeros(len(c), bool)
        self.allowed[rows] = True
        self.allowed &= c.usable
        self.net, self.end = o.net, o.end
        if shift:  # les prix restent vrais, mais le résultat attribué à chaque heure vient d'un autre moment
            self.net, self.end = o.net.copy(), o.end.copy()
            length = o.end[:, rows] - c.time[rows]
            self.net[:, rows], self.end[:, rows] = np.roll(o.net[:, rows], shift, axis=1), c.time[rows] + np.roll(length, shift, axis=1)
        self.fold = np.full(len(c), -1)
        for k, part in enumerate(np.array_split(rows, FOLDS)):
            self.fold[part] = k
        self.evaluated = 0

    def evaluate(self, rule: object, combo: int, mask: np.ndarray | None = None) -> Candidate | None:
        """Un moment doit être fréquent et positif dans chaque quart de la période : c'est cela, se répéter."""
        self.evaluated += 1
        mask = rule.mask(self.c) if mask is None else mask
        hits = np.flatnonzero(mask & self.allowed)
        if not MIN_EPISODES <= len(hits) <= 0.25 * len(self.rows):
            return None
        net = self.net[combo]
        chosen = episodes(hits, self.c.time, self.end[combo], net)
        if len(chosen) < MIN_EPISODES:
            return None
        values = net[chosen].astype(float)
        found = measure(values, self.o.week[chosen])
        if found["weeks"] < MIN_WEEKS:
            return None
        parts = [values[self.fold[chosen] == k] for k in range(FOLDS)]
        steady = sum(len(p) >= 8 and p.mean() > 0 for p in parts)
        return Candidate(rule, combo, hits, found["t"] - 1.5 * (FOLDS - steady), found | {"steady": steady})


# --- chercheurs -------------------------------------------------------------------------
def _thresholds(s: Search, columns: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for name in columns:
        x = s.c.column(name)[s.rows]
        x = x[np.isfinite(x)]
        if len(x) < 0.3 * len(s.rows):
            continue
        edges = np.unique(np.quantile(x, np.linspace(0.05, 0.95, 19)))
        values = np.unique(x) if len(edges) < 6 else None
        edges = (values[1:] + values[:-1]) / 2 if values is not None and len(values) <= 12 else edges
        if len(edges):
            out[name] = np.asarray(edges, float)
    return out


def search_trees(s: Search, thresholds: dict[str, np.ndarray], tries: int = 24) -> list[Candidate]:
    """Arbres peu profonds sur des variables tirées au sort ; chaque feuille est une hypothèse."""
    out, names = [], list(thresholds)
    for _ in range(tries):
        combo = int(s.rng.integers(len(COMBOS)))
        chosen = list(s.rng.choice(names, min(25, len(names)), replace=False))
        y = s.net[combo]
        rows = s.rows[np.isfinite(y[s.rows]) & s.allowed[s.rows]]
        rows = rows[np.isin(s.o.week[rows] % 5, s.rng.choice(5, 4, replace=False))]
        if len(rows) < 2000:
            continue
        x = np.column_stack([np.nan_to_num(s.c.column(n)[rows], nan=-1e6) for n in chosen])
        tree = DecisionTreeRegressor(max_depth=int(s.rng.integers(2, 5)), min_samples_leaf=max(150, len(rows) // 150), max_features=0.5, random_state=int(s.rng.integers(1 << 30))).fit(x, y[rows])
        t = tree.tree_
        leaves: list[tuple[float, tuple]] = []

        def walk(node: int, path: tuple, t=t, leaves=leaves, chosen=chosen) -> None:
            if t.children_left[node] == -1:
                leaves.append((float(t.value[node].ravel()[0]), path))
                return
            name, value = chosen[t.feature[node]], float(t.threshold[node])
            walk(t.children_left[node], (*path, (name, "<=", value)))
            walk(t.children_right[node], (*path, (name, ">", value)))
        walk(0, ())
        for _, path in sorted(leaves, reverse=True)[:2]:
            if path and all(v > -9e5 for *_, v in path):
                out.append(s.evaluate(Rule(_simplify(path), "arbres"), combo))
    return [x for x in out if x]


def _simplify(conditions: tuple) -> tuple:
    """Deux bornes de même sens sur une variable : seule la plus stricte compte."""
    kept: dict[tuple[str, str], float] = {}
    for name, op, value in conditions:
        old = kept.get((name, op))
        kept[(name, op)] = value if old is None else (max(old, value) if op == ">" else min(old, value))
    return tuple((name, op, value) for (name, op), value in kept.items())


def search_genetic(s: Search, thresholds: dict[str, np.ndarray], population: int = 50, generations: int = 10) -> list[Candidate]:
    """Des règles se croisent et mutent ; les plus régulières survivent."""
    rng, names = s.rng, list(thresholds)
    combo = int(rng.integers(len(COMBOS)))

    def condition() -> tuple[str, str, float]:
        name = names[int(rng.integers(len(names)))]
        return name, ">" if rng.random() < 0.5 else "<=", float(rng.choice(thresholds[name]))

    def score(conditions: tuple) -> Candidate | None:
        return s.evaluate(Rule(_simplify(conditions), "genetique"), combo)
    alive = [c for c in (score(tuple(condition() for _ in range(int(rng.integers(2, 4))))) for _ in range(population * 3)) if c]
    for _ in range(generations):
        alive = sorted(alive, key=lambda x: -x.score)[:population // 3]
        if len(alive) < 2:
            break
        children = []
        for _ in range(population):
            a, b = (alive[int(i)].rule.conditions for i in rng.integers(0, len(alive), 2))
            genes = list(dict.fromkeys([*a, *b]))
            rng.shuffle(genes)
            genes = [tuple(g) for g in genes[:int(rng.integers(2, 5))]]
            genes = [(n, o, float(v)) for n, o, v in genes]
            if rng.random() < 0.5:
                genes[int(rng.integers(len(genes)))] = condition()
            children.append(score(tuple(genes)))
        alive += [c for c in children if c]
    return alive


def search_shapes(s: Search) -> list[Candidate]:
    """Regroupe les courbes semblables, puis regarde ce qui suit chaque forme."""
    hours = int(s.rng.choice(SHAPE_HOURS))
    z = s.c.windows(hours)
    rows = s.rows[np.isfinite(z[s.rows]).all(1) & s.allowed[s.rows]]
    if len(rows) < 2000:
        return []
    model = MiniBatchKMeans(int(s.rng.integers(15, 61)), batch_size=2048, n_init=1, random_state=int(s.rng.integers(1 << 30))).fit(z[rows])
    out = []
    for center in model.cluster_centers_:
        if center.std() < 1e-6:
            continue
        template = ((center - center.mean()) / center.std()).astype("float32")
        with np.errstate(invalid="ignore"):
            likeness = z @ template / hours
        for share in (0.01, 0.03):
            limit = float(np.quantile(likeness[rows], 1 - share))
            mask = np.nan_to_num(likeness, nan=-1) >= limit
            out += [s.evaluate(Shape(template, limit), combo, mask) for combo in range(len(COMBOS))]
    return [x for x in out if x]


def _autoencoder(channels: int, size: int = 8):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(nn.Conv1d(channels, 16, 5, 2, 2), nn.ReLU(), nn.Conv1d(16, 24, 5, 2, 2), nn.ReLU(), nn.Flatten(), nn.Linear(24 * (fx.SEQ_LEN // 4), size))
            self.decoder = nn.Sequential(nn.Linear(size, 128), nn.ReLU(), nn.Linear(128, channels * fx.SEQ_LEN))

        def forward(self, x):
            return self.decoder(self.encoder(x)).view(x.shape)
    return Net(), torch


def encode(network: dict, table: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    net, torch = _autoencoder(network["channels"])
    net.load_state_dict({k: torch.from_numpy(v) for k, v in network["state"].items()})
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 4096):
            x = torch.from_numpy(fx.sequences(table, rows[i:i + 4096])).transpose(1, 2)
            out.append(net.encoder(x).numpy())
    return np.concatenate(out)


def search_neural(s: Search, network: dict) -> list[Candidate]:
    embedded = s.c.embedding(network)
    rows = s.rows[s.allowed[s.rows]]
    model = MiniBatchKMeans(int(s.rng.integers(20, 81)), batch_size=2048, n_init=1, random_state=int(s.rng.integers(1 << 30))).fit(embedded[rows])
    out = []
    for center in model.cluster_centers_:
        distance = np.linalg.norm(embedded - center, axis=1)
        for share in (0.01, 0.03):
            radius = float(np.quantile(distance[rows], share))
            out += [s.evaluate(Neural(network, center, radius), combo, distance <= radius) for combo in range(len(COMBOS))]
    return [x for x in out if x]


def train_autoencoder(c: Context, rows: np.ndarray, rng: np.random.Generator, epochs: int = 6) -> dict:
    """Appris sur la partie découverte seulement, sans aucun résultat de trade."""
    channels = len(fx.SEQUENCE)
    net, torch = _autoencoder(channels)
    torch.manual_seed(int(rng.integers(1 << 30)))
    for layer in net.modules():
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()
    sample = np.sort(rng.choice(rows, min(20_000, len(rows)), replace=False))
    x = torch.from_numpy(fx.sequences(c.table, c.rows[sample])).transpose(1, 2)
    optimizer = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(256):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(net(x[batch]), x[batch]).backward()
            optimizer.step()
    return {"channels": channels, "state": {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}}


# --- boucle -----------------------------------------------------------------------------
def merge(pool: list[Candidate], new: list[Candidate], size: int = 40) -> list[Candidate]:
    """Garde les meilleurs moments réellement différents : deux règles qui visent les mêmes heures n'en font qu'une."""
    kept: list[Candidate] = []
    for x in sorted([*pool, *new], key=lambda k: -k.score):
        same = any(COMBOS[k.combo][0] == COMBOS[x.combo][0] and len(np.intersect1d(k.hits, x.hits, True)) > 0.4 * min(len(k.hits), len(x.hits)) for k in kept)
        if not same:
            kept.append(x)
        if len(kept) >= size:
            break
    return kept


def periods(c: Context) -> dict[str, np.ndarray]:
    """Trois tranches successives, séparées par la durée maximale d'une position."""
    n = len(c)
    a, b, gap = int(n * DISCOVERY), int(n * (DISCOVERY + CONFIRMATION)), max(h for _, h in GEOMETRIES) + 1
    return {"discovery": np.arange(0, a - gap), "confirmation": np.arange(a, b - gap), "final": np.arange(b, n)}


def summary(c: Context, o: Outcomes, mask: np.ndarray, combo: int, rows: np.ndarray) -> tuple[dict, np.ndarray]:
    inside = np.zeros(len(c), bool)
    inside[rows] = True
    chosen = episodes(np.flatnonzero(mask & inside & c.usable), c.time, o.end[combo], o.net[combo])
    everything = o.net[combo][rows]
    return measure(o.net[combo][chosen].astype(float), o.week[chosen]) | {"baseline_r": float(np.nanmean(everything)) if np.isfinite(everything).any() else None}, chosen


def explore(c: Context, o: Outcomes, minutes: float, run: int, progress: Callable[[str, float, dict], bool] = lambda *_: True,
            rounds: int | None = None, seed: int = 0, searchers: tuple[str, ...] = tuple(SEARCHERS)) -> tuple[dict, list[Candidate]]:
    """Boucle de recherche, puis vérification unique. `progress` renvoie False pour arrêter la boucle."""
    rng, started = np.random.default_rng(1000 * run + seed), time.time()
    zones = periods(c)
    columns = [n for n in c.columns if n not in ("t_sin", "t_cos")]
    # Deux terrains : les vrais résultats, et les mêmes résultats décalés, où rien de réel ne peut être trouvé.
    pools: dict[str, list[Candidate]] = {"real": [], "chance": []}
    counts, network, turn = {"real": 0, "chance": 0}, None, 0
    history = []
    while True:
        turn += 1
        if "neuronal" in searchers and (network is None or turn % 8 == 0):
            network = train_autoencoder(c, zones["discovery"], rng)
        n = len(zones["discovery"])
        for ground, shift in (("real", 0), ("chance", int(rng.integers(n // 5, 4 * n // 5)))):
            s = Search(c, o, zones["discovery"], rng, shift)
            thresholds = _thresholds(s, list(rng.choice(columns, min(90, len(columns)), replace=False)))
            work = {"arbres": lambda s=s, t=thresholds: search_trees(s, t), "genetique": lambda s=s, t=thresholds: search_genetic(s, t),
                    "formes": lambda s=s: search_shapes(s), "neuronal": lambda s=s, net=network: search_neural(s, net)}
            for name in searchers:
                pools[ground] = merge(pools[ground], work[name]())
            counts[ground] += s.evaluated
        best = {k: round(v[0].score, 2) if v else 0.0 for k, v in pools.items()}
        history.append({"round": turn, **best})
        share = turn / rounds if rounds else (time.time() - started) / 60 / minutes
        go_on = progress(f"Tour {turn} : {counts['real']} hypothèses, meilleur score {best['real']:.1f} (hasard : {best['chance']:.1f})", min(share, 0.99), {"history": history[-200:]})
        if share >= 1 or not go_on:
            break
    # La recherche est finie : seulement maintenant, la suite de la courbe est regardée.
    limit = max(MIN_T, pools["chance"][0].score if pools["chance"] else MIN_T)
    steady = [x for x in pools["real"] if x.discovery["steady"] == FOLDS and x.score >= MIN_T]
    tested = steady[:MAX_TESTED]
    alpha = FAMILY_ALPHA / 2**run
    results = []
    for x in tested:
        mask = x.rule.mask(c)
        parts = {name: summary(c, o, mask, x.combo, rows)[0] for name, rows in zones.items()}
        x.extra = {"mask": mask, "periods": parts}
        results.append(parts["confirmation"]["p"])
    order, passed, still = np.argsort(results), set(), True
    for rank, i in enumerate(order):  # Holm : l'exigence tient compte du nombre de moments vérifiés
        still = still and results[i] <= alpha / (len(results) - rank)
        if still:
            passed.add(int(i))
    report = {"run": run, "created_at": pd.Timestamp.now(tz="UTC").isoformat(), "seconds": round(time.time() - started), "rounds": turn, "hypotheses": counts["real"], "alpha": alpha,
              "chance_score": round(limit, 2), "best_score": round(pools["real"][0].score, 2) if pools["real"] else None, "history": history, "searchers": list(searchers),
              "tradable": {k: float(np.isfinite(o.net[0][v]).mean()) for k, v in zones.items()},
              "zones": {k: [_iso(c.time[v[0]]), _iso(c.time[v[-1]])] for k, v in zones.items()}, "moments": []}
    for i, x in enumerate(tested):
        report["moments"].append(describe(c, o, x, f"{run}-{i + 1}", zones, i in passed, x.score > limit))
    report["confirmed"] = sum(m["status"] == "confirmé" for m in report["moments"])
    return clean(report), tested


def _iso(us: int) -> str:
    return pd.Timestamp(int(us), unit="us", tz="UTC").isoformat()


def describe(c: Context, o: Outcomes, x: Candidate, number: str, zones: dict, passed: bool, above_chance: bool) -> dict:
    side, rr, hours = COMBOS[x.combo]
    parts, mask = x.extra["periods"], x.extra["mask"]
    chosen = np.concatenate([summary(c, o, mask, x.combo, rows)[1] for rows in zones.values()]).astype(int)
    values, confirmation, final = o.net[x.combo][chosen].astype(float), parts["confirmation"], parts["final"]
    checks = [
        {"name": "Se répète dans chaque quart de la période de découverte", "passed": True, "detail": f"{parts['discovery']['count']} occurrences sur {parts['discovery']['weeks']} semaines, {parts['discovery']['mean_r']:+.2f} R en moyenne"},
        {"name": "Plus net que le meilleur moment trouvé par hasard", "passed": above_chance, "detail": f"score {x.score:.1f}"},
        {"name": "Confirmé sur une période jamais vue, corrigé du nombre d'essais", "passed": passed,
         "detail": f"{confirmation['count']} occurrences sur {confirmation['weeks']} semaines, {confirmation['mean_r'] or 0:+.2f} R, p = {confirmation['p']:.3f}"},
        {"name": "Meilleur qu'une entrée au hasard dans le même sens", "passed": (confirmation["mean_r"] or -9) > (confirmation["baseline_r"] or 0), "detail": f"hasard : {confirmation['baseline_r'] or 0:+.2f} R"},
        {"name": "Encore positif sur la période finale, au moins 10 occurrences", "passed": final["count"] >= 10 and (final["mean_r"] or -9) > 0, "detail": f"{final['count']} occurrences, {final['mean_r'] or 0:+.2f} R"}]
    years = pd.DataFrame({"year": pd.to_datetime(c.time[chosen], unit="us").year, "r": values}).groupby("year")["r"].agg(["size", "mean", "sum"])
    return {
        "id": number, "searcher": x.rule.searcher, "side": "LONG" if side > 0 else "SHORT", "risk_reward": rr, "hours": hours, "criteria": x.rule.describe(), "score": round(x.score, 2),
        "status": "confirmé" if all(k["passed"] for k in checks) else "non confirmé", "checks": checks, "periods": parts,
        "years": [{"year": int(y), "count": int(r["size"]), "mean_r": float(r["mean"]), "total_r": float(r["sum"])} for y, r in years.iterrows()],
        "paths": {name: average_path(c, summary(c, o, mask, x.combo, rows)[1]) for name, rows in zones.items()},
        "occurrences": [{"time": _iso(c.time[i]), "price": float(c.close[i]), "net_r": float(o.net[x.combo][i])} for i in chosen[-30:][::-1]]}


def average_path(c: Context, chosen: np.ndarray, before: int = 48, after: int = 72) -> list[dict]:
    """Courbe moyenne autour du moment, en % du prix à cet instant."""
    offsets = np.arange(-before, after + 1, 3)
    good = chosen[(chosen >= before) & (chosen + after < len(c))]
    good = good[c.time[good + after] - c.time[good - before] == (before + after) * HOUR_US]
    if len(good) < 5:
        return []
    mean = (np.log(c.close[good[:, None] + offsets]) - np.log(c.close[good])[:, None]).mean(0) * 100
    return [{"hour": int(h), "value": float(v)} for h, v in zip(offsets, mean, strict=True)]


# --- stockage et direct -----------------------------------------------------------------
class MomentBook:
    """Résultats de chaque recherche, et moments surveillés en direct."""

    def __init__(self, data_dir: Path) -> None:
        self.root = Path(data_dir) / "moments"
        self.root.mkdir(parents=True, exist_ok=True)
        self._loaded: tuple[float, list[dict]] = (-1.0, [])

    def next_run(self) -> int:
        """Numéro commun aux moments et aux déclics : tout essai sur la même courbe durcit le suivant."""
        found = [*self.root.glob("[0-9]*.json"), *self.root.parent.glob("declics/[0-9]*.json")]
        return max((int(p.stem) for p in found), default=0) + 1

    def save(self, report: dict, tested: list[Candidate]) -> None:
        watched = [w for w in self.watched() if w["status"] == "confirmé"]
        ranked = sorted(zip(report["moments"], tested, strict=True), key=lambda x: (x[0]["status"] != "confirmé", x[0]["periods"]["confirmation"]["p"]))
        # Sans moment confirmé, les cinq meilleurs sont suivis pour information : le direct est le seul juge neuf.
        for m, x in ranked:
            if m["status"] == "confirmé" or len([w for w in watched if w["status"] != "confirmé"]) < 5:
                watched.append({"id": m["id"], "status": m["status"], "combo": x.combo, "rule": x.rule, "criteria": m["criteria"]})
        temp = self.root / "watch.tmp"
        joblib.dump(watched, temp)
        temp.replace(self.root / "watch.joblib")
        (self.root / f"{report['run']}.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")

    def reports(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.root.glob("[0-9]*.json"), key=lambda p: -int(p.stem))]

    def watched(self) -> list[dict]:
        path = self.root / "watch.joblib"
        if not path.exists():
            return []
        stamp = path.stat().st_mtime
        if stamp != self._loaded[0]:
            self._loaded = (stamp, joblib.load(path))
        return list(self._loaded[1])

    def detect(self, table: pd.DataFrame) -> list[dict]:
        """Moments présents sur la dernière bougie, à une heure pleine, avec le même calcul que la recherche."""
        watched = self.watched()
        if not watched or table["available_at"].iloc[-1].minute != 0:
            return []
        c = Context(table, [])
        price = float(c.close[-1])
        distance = float(stop_distance(np.array([price]), c.column("h1_atr_pct")[-1:].astype(float))[0])
        if not c.usable[-1] or not np.isfinite(distance):
            return []
        out = []
        for w in watched:
            if w["rule"].mask(c)[-1]:
                side, rr, hours = COMBOS[w["combo"]]
                out.append({"id": w["id"], "status": w["status"], "criteria": w["criteria"], "side": side, "entry": price, "sl": price - side * distance, "tp": price + side * rr * distance,
                            "sl_distance": distance, "tp_distance": rr * distance, "rr": rr, "horizon": hours * 60, "cost_r": float(cost_r(price, distance, FEE_PCT, SLIPPAGE_PCT))})
        return out
