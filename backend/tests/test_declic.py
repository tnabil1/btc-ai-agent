"""Déclics : rien n'est vu à l'avance, un déclic caché est trouvé, le hasard n'est pas confirmé."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btc_ai import declic as de
from btc_ai.config import SL_HARD_LIMIT
from btc_ai.plans import MinutePath

FAST = {"epochs": 3, "samples": 15_000, "first_days": 240, "fold_days": 120, "tail_days": 60, "final_days": 120}


def minutes(days: int, seed: int, events: int = 0, price: float = 60_000) -> pd.DataFrame:
    """Marché au hasard. Un événement = 12 minutes de calme et d'achats, sans mouvement, puis 3 % de hausse en 3 h."""
    rng, n = np.random.default_rng(seed), days * 1440
    move, volume, share = rng.normal(0, 4e-4, n), rng.gamma(2, 5, n), np.clip(0.5 + rng.normal(0, 0.08, n), 0.02, 0.98)
    for start in rng.choice(np.arange(6000, n - 2000, 400), events, replace=False) if events else []:
        start += int(rng.integers(0, 200))
        move[start:start + 12] *= 0.2
        volume[start:start + 12] *= 4
        share[start:start + 12] = 0.72
        move[start + 15:start + 195] = move[start + 15:start + 195] * 0.5 + 0.03 / 180
    walk = np.cumsum(move)
    close = price * np.exp(walk - walk[-1] * np.linspace(0, 1, n))
    open_ = np.r_[close[0], close[:-1]]
    when = pd.date_range("2022-01-01", periods=n, freq="1min", tz="UTC").as_unit("us")
    return pd.DataFrame({"open_time": when, "open": open_, "high": np.maximum(open_, close) * 1.0001, "low": np.minimum(open_, close) * 0.9999, "close": close, "volume": volume, "buy_volume": volume * share})


def test_an_instant_never_sees_the_future():
    data = minutes(8, 3)
    cut = 6 * 1440
    changed = data.copy()
    changed.loc[cut:, ["open", "high", "low", "close", "volume", "buy_volume"]] *= 3
    a, b = de.Curve(data), de.Curve(changed)
    row = np.array([cut // de.GRID - 1])
    assert a.usable[row[0]] and a.time[row[0]] == data["open_time"].iloc[cut].value // 1000  # connu à la clôture de la minute précédente
    for x, y in zip([*a.look(row)[0], a.look(row)[1]], [*b.look(row)[0], b.look(row)[1]], strict=True):
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(a.look(row + 1)[0][0], b.look(row + 1)[0][0])


def test_stop_never_exceeds_the_limit_and_gaps_are_not_filled():
    data = minutes(8, 5, price=120_000)
    curve = de.Curve(data.drop(index=range(5 * 1440, 5 * 1440 + 3)))
    ok = curve.usable
    assert ok.any() and (curve.stop[ok] <= SL_HARD_LIMIT).all()
    after = curve.ends > 5 * 1440 + 3
    assert not ok[after & (curve.ends < 5 * 1440 + 3 + de.HISTORY)].any()


def test_live_reads_exactly_what_history_reads():
    data = minutes(12, 6)
    full = de.Curve(data)
    end = 10 * 1440
    recent = de.Curve(data.iloc[end - 5 * 1440:end].reset_index(drop=True))
    row = np.array([end // de.GRID - 1])
    for x, y in zip(full.look(row)[0], recent.look(np.array([len(recent) - 1]))[0], strict=True):
        np.testing.assert_allclose(x, y, atol=1e-4)


@pytest.fixture(scope="module")
def hidden():
    data = minutes(900, 11, events=700)
    return data, *de.hunt(data, 3, **FAST)


def test_hidden_trigger_is_found(hidden, tmp_path):
    data, report, live = hidden
    confirmed = [m for m in report["triggers"] if m["status"] == "confirmé"]
    assert confirmed and all(m["side"] == "LONG" for m in confirmed)
    best = confirmed[0]
    assert best["periods"]["test"]["mean_r"] > 0.5 and best["criteria"] and best["path"] and best["worst_dip_r"] < 1
    book = de.DeclicBook(tmp_path)
    book.save(report, live)
    assert book.reports()[0]["confirmed"] == len(confirmed)
    seen = 0
    for end in range(850 * 1440, 850 * 1440 + 2880, 60):
        at = data["open_time"].iloc[end]
        found = book.detect(data.iloc[end - 5 * 1440:end].reset_index(drop=True), at)
        assert found is not None and all(abs(m["entry"] - m["sl"]) <= SL_HARD_LIMIT + 1e-6 for m in found)
        seen += 1
    assert seen == 48 and book.detect(data.iloc[:7000], data["open_time"].iloc[7010]) is None


@pytest.mark.parametrize("seed", [21, 22])
def test_random_market_confirms_nothing(seed):
    report, live = de.hunt(minutes(900, seed), 3, **FAST)
    assert report["confirmed"] == 0 and report["tried"] == 16 and len(live["watched"]) == 2


def test_shift_test_is_fair():
    """Sur des tirages au hasard, la probabilité annoncée est bien celle observée."""
    rng, small = np.random.default_rng(0), []
    for _ in range(200):
        net = rng.normal(0, 1, 5000)
        small.append(de.shifted_p(net, np.arange(5000), np.sort(rng.choice(5000, 60, replace=False)), rng)[0] < 0.1)
    assert 0.04 < np.mean(small) < 0.17
    assert MinutePath


def test_service_follows_a_trigger_without_publishing(hidden, tmp_path):
    from btc_ai.config import Settings
    from btc_ai.moments import MomentBook
    from btc_ai.service import Service
    data, report, live = hidden
    declic = next(m for m in report["triggers"] if m["id"] == live["watched"][0]["id"])
    first, asked = data["open_time"].iloc[0], []

    class Engine:
        def history(self, timeframe, start, end):
            asked.append(timeframe)
            return data[(data["open_time"] >= start) & (data["open_time"] <= end)].reset_index(drop=True)
    service = Service(Settings(AI_DATA_DIR=str(tmp_path), data_dir=tmp_path), Engine())
    now = pd.Timestamp(declic["occurrences"][0]["time"]) + pd.Timedelta("20s")
    assert service.watch_declics(now) is None and not asked  # rien à surveiller
    service.declics.save(report, live)
    assert MomentBook(tmp_path).next_run() == report["run"] + 1
    service.store.db.execute("INSERT INTO decisions (created_at, candle_close, action, message, detail) VALUES ('a','b','NO TRADE','','{}')")
    assert service.watch_declics(now + pd.Timedelta("3min")) is None and not asked  # trop tard pour cet instant
    found = service.watch_declics(now)
    assert found is not None and service.watch_declics(now) is None and len(asked) == 1 and first < now
    # Le modèle du direct connaît un déclic franc quand il en voit un.
    seen = 0
    for o in declic["occurrences"]:
        seen += bool(service.watch_declics(pd.Timestamp(o["time"]) + pd.Timedelta("20s")))
    rows = service.store.rows("SELECT published, sl_distance, model_version FROM predictions")
    assert seen >= 5 and rows and all(r["published"] == 0 and r["sl_distance"] <= SL_HARD_LIMIT and r["model_version"].startswith("moment:D3-") for r in rows)
