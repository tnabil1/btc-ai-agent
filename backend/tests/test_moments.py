"""Recherche de moments : ce qui est caché est trouvé, ce qui n'existe pas n'est pas confirmé."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btc_ai import features as fx
from btc_ai import moments as mo
from btc_ai.plans import MinutePath
from synthetic import market


def prepare(frames: dict) -> tuple[pd.DataFrame, mo.Context, mo.Outcomes]:
    table = fx.build(frames)
    c = mo.Context(table, fx.model_columns(table))
    return table, c, mo.outcomes(c, MinutePath(frames["1m"]))


@pytest.fixture(scope="module")
def hidden():
    return prepare(market(1100, seed=4, edge=0.08, price=30_000))


@pytest.fixture(scope="module")
def found(hidden):
    _, c, o = hidden
    return mo.explore(c, o, 1, 1, rounds=2)


@pytest.mark.parametrize("seed", [4, 9])
def test_random_curve_confirms_nothing(seed):
    _, c, o = prepare(market(1100, seed=seed, price=30_000))
    report, _ = mo.explore(c, o, 1, 1, rounds=3)
    assert report["hypotheses"] > 2000 and report["confirmed"] == 0


def test_hidden_cause_is_found_with_its_criteria(hidden, found):
    report, _ = found
    confirmed = [m for m in report["moments"] if m["status"] == "confirmé"]
    assert confirmed
    text = " ".join(" ".join(m["criteria"]) for m in confirmed)
    assert "part d'achats" in text or "Déséquilibre acheteurs" in text or "OBV" in text  # la vraie cause
    for m in confirmed:
        assert m["periods"]["confirmation"]["mean_r"] > 0 and m["periods"]["final"]["mean_r"] > 0 and m["criteria"] and m["years"] and m["paths"]["discovery"]


def test_repeated_shape_is_found():
    """Une forme précise, répétée 260 fois et suivie d'une hausse, est retrouvée par sa seule silhouette."""
    frames = market(1100, seed=21, price=30_000)
    minutes = frames["1m"]
    rng = np.random.default_rng(5)
    x = np.linspace(0, 1, 24 * 60)
    shape = 0.02 * np.sin(2 * np.pi * x) * (1 + x)
    after = np.r_[np.linspace(0, 0.03, 12 * 60), np.linspace(0.03, 0, 24 * 60)]
    bump = np.r_[shape, after]
    log_price = np.log(minutes["close"].to_numpy()) * 0.0 + np.log(30_000) + np.cumsum(rng.normal(0, 1.5e-4, len(minutes)))
    for k in range(260):
        start = 86_400 + k * 5760 + int(rng.integers(0, 24)) * 60
        if start + len(bump) < len(minutes):
            log_price[start:start + len(bump)] += bump
    close = np.exp(log_price)
    open_ = np.r_[close[0], close[:-1]]
    minutes["open"], minutes["close"], minutes["high"], minutes["low"] = open_, close, np.maximum(open_, close) * 1.0001, np.minimum(open_, close) * 0.9999
    from synthetic import RULE, indicators
    for tf in ("5m", "15m", "1h", "4h", "12h", "1d"):
        base = minutes.set_index("open_time")[["open", "high", "low", "close", "volume", "buy_volume"]].resample(RULE[tf]).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "buy_volume": "sum"})
        fresh = pd.concat([base, indicators(base)], axis=1).reset_index(drop=True)
        frames[tf][fresh.columns] = fresh
    _, c, o = prepare(frames)
    report, _ = mo.explore(c, o, 1, 1, rounds=4, searchers=("formes",))
    best = [m for m in report["moments"] if m["status"] == "confirmé" and m["side"] == "LONG"]
    assert best and "Forme des" in best[0]["criteria"][0]


def test_episodes_do_not_overlap(hidden):
    _, c, o = hidden
    chosen = mo.episodes(np.arange(len(c)), c.time, o.end[2], o.net[2])
    assert (c.time[chosen[1:]] >= o.end[2][chosen[:-1]]).all()


def test_verification_never_touches_discovery():
    class Fake:
        def __len__(self) -> int:
            return 10_000
    zones = mo.periods(Fake())
    longest = max(h for _, h in mo.GEOMETRIES)
    assert zones["discovery"][-1] + longest < zones["confirmation"][0] and zones["confirmation"][-1] + longest < zones["final"][0]


def test_search_cannot_see_the_verification_period(hidden, found):
    """Changer tous les résultats après la découverte ne change aucun moment proposé."""
    _, c, o = hidden
    start = mo.periods(c)["confirmation"][0]
    other = mo.Outcomes(o.net.copy(), o.end, o.week)
    other.net[:, start:] *= -1
    report, _ = mo.explore(c, other, 1, 1, rounds=2)
    assert [m["criteria"] for m in report["moments"]] == [m["criteria"] for m in found[0]["moments"]]
    assert report["confirmed"] < found[0]["confirmed"]


def test_stop_limit_applies_to_moments():
    d = mo.stop_distance(np.array([30_000.0, 100_000, 100_000]), np.array([0.6, 0.2, 0.9]))
    assert d[0] == pytest.approx(180) and d[1] == 400 and np.isnan(d[2])


def test_each_new_search_is_stricter(hidden):
    _, c, o = hidden
    assert mo.explore(c, o, 1, 3, rounds=1, searchers=("arbres",))[0]["alpha"] == pytest.approx(mo.FAMILY_ALPHA / 8)


def test_live_detection_equals_history(hidden, found, tmp_path):
    table, c, _ = hidden
    report, tested = found
    book = mo.MomentBook(tmp_path)
    book.save(report, tested)
    assert book.watched() and book.next_run() == 2 and mo.MomentBook(tmp_path).reports()[0]["run"] == 1
    masks = {w["id"]: w["rule"].mask(c) & c.usable & np.isfinite(mo.stop_distance(c.close, c.column("h1_atr_pct").astype(float))) for w in book.watched()}
    seen = 0
    for i in range(len(c) - 60, len(c)):
        window = table.iloc[max(0, c.rows[i] - 1199):c.rows[i] + 1]
        now = {m["id"] for m in book.detect(window)}
        assert now == {k for k, v in masks.items() if v[i]}
        seen += len(now)
    assert seen
    assert book.detect(table.iloc[:c.rows[-1]]) == []  # hors heure pleine


@pytest.mark.parametrize("name", ["formes", "neuronal"])
def test_curve_rules_give_the_same_answer_live(hidden, name):
    """La forme et le réseau n'ont besoin que des 300 dernières heures."""
    table, c, o = hidden
    rng = np.random.default_rng(1)
    if name == "formes":
        z = c.windows(168)[5000]
        rule = mo.Shape(z.copy(), 0.6)
    else:
        network = mo.train_autoencoder(c, mo.periods(c)["discovery"], rng, epochs=1)
        rule = mo.Neural(network, c.embedding(network)[5000], float(np.quantile(np.linalg.norm(c.embedding(network) - c.embedding(network)[5000], axis=1), 0.3)))
    whole = rule.mask(c)
    for i in range(len(c) - 30, len(c)):
        live = mo.Context(table.iloc[c.rows[i] - 1199:c.rows[i] + 1], [])
        assert rule.mask(live)[-1] == whole[i]


def test_score_is_not_inflated_by_a_few_weeks():
    """Défaut de la version 1.1 : des occurrences concentrées sur peu de semaines obtenaient un score absurde."""
    rng = np.random.default_rng(0)
    for weeks in (6, 8, 12):
        for _ in range(3000):
            values = rng.choice([2.8, -1.2], 97, p=[0.5, 0.5])
            simple = values.mean() / (values.std(ddof=1) / np.sqrt(97))
            assert mo.measure(values, rng.integers(0, weeks, 97))["t"] <= max(simple, 0) + 1e-9
    # Des résultats identiques toute une semaine ne comptent pas comme autant de preuves.
    repeated = np.repeat(rng.choice([2.8, -1.2], 40), 5)
    assert abs(mo.measure(repeated, np.repeat(np.arange(40), 5))["t"]) < 0.6 * abs(repeated.mean() / (repeated.std() / np.sqrt(200)))


def test_candidates_are_spread_over_time(found):
    assert all(m["periods"]["discovery"]["weeks"] >= mo.MIN_WEEKS for m in found[0]["moments"])
    assert all(0 < v <= 1 for v in found[0]["tradable"].values())
