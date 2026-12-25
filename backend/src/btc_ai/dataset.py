"""Assemblage du jeu d'entraînement : features, plans, étiquettes. Mis en cache tant que les données ne changent pas."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from btc_ai import features as fx
from btc_ai.config import TIMEFRAMES, Settings
from btc_ai.engine_client import load_dataset
from btc_ai.plans import MinutePath, build_plans, label

log = logging.getLogger(__name__)
DATASET_VERSION = 1
WARMUP = pd.Timedelta(days=260)
UP_HORIZON = 16  # 4 heures, pour la direction et la volatilité


def load_frames(folder: Path, start: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    return {tf: load_dataset(folder, tf, fx.COLUMNS[tf], start) for tf in TIMEFRAMES}


def side_table(table: pd.DataFrame, path: MinutePath, side: int) -> pd.DataFrame:
    """Occasions d'une direction : une configuration identifiable et un plan valide, avec leur dénouement."""
    rows = table[table["setup_long" if side > 0 else "setup_short"]]
    plans = build_plans(rows, side)
    result = label(plans, rows["available_at"], path, side)
    out = pd.concat([rows[["available_at"]], plans, result], axis=1)
    out["side"], out["funding"], out["position"] = side, rows["binance_funding_rate"], rows.index
    end = out["available_at"] + pd.to_timedelta(out["minutes"].fillna(0), unit="min")
    out["label_end"] = end.dt.as_unit("us")
    return out[out["valid"] & out["outcome"].notna()]


def assemble(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], pd.DataFrame]:
    table = fx.build(frames)
    path = MinutePath(frames["1m"])
    sides = {side: side_table(table, path, side) for side in (1, -1)}
    return table, sides, auxiliary_targets(table, frames["1m"])


def auxiliary_targets(table: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    """Direction et volatilité des 4 heures suivantes, connues seulement 4 heures plus tard."""
    close, time = table["close"], table["open_time"]
    contiguous = time.shift(-UP_HORIZON) - time == pd.Timedelta(minutes=15 * UP_HORIZON)
    future = close.shift(-UP_HORIZON)
    squared = pd.DataFrame({"t": minutes["available_at"], "r2": np.log(minutes["close"]).diff() ** 2})
    total = squared["r2"].rolling(240).sum()
    realized = pd.DataFrame({"available_at": squared["t"], "rv": np.sqrt(total) * 100})
    known = pd.merge_asof(table[["available_at"]], realized, on="available_at", tolerance=pd.Timedelta("2min"))["rv"]
    return pd.DataFrame({
        "up": (future > close).where(contiguous & future.notna()).astype(float),
        "rv_next": known.shift(-UP_HORIZON).where(contiguous), "rv_last": known})


def fingerprint(folder: Path) -> str:
    state = [(p.parent.name, p.name, p.stat().st_size, int(p.stat().st_mtime)) for p in sorted(Path(folder).glob("*/*.parquet"))]
    code = "".join((Path(__file__).parent / name).read_text(encoding="utf-8")
                   for name in ("features.py", "technical.py", "plans.py", "regime.py", "dataset.py"))
    return hashlib.sha256(json.dumps([DATASET_VERSION, state, code]).encode()).hexdigest()[:16]


def load_or_build(settings: Settings) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], pd.DataFrame]:
    folder, cache = Path(settings.data_dir) / "engine", Path(settings.data_dir) / "cache"
    key = fingerprint(folder)
    files = {name: cache / f"{key}-{name}.parquet" for name in ("table", "long", "short", "aux")}
    if all(p.exists() for p in files.values()):
        return pd.read_parquet(files["table"]), {1: pd.read_parquet(files["long"]), -1: pd.read_parquet(files["short"])}, pd.read_parquet(files["aux"])
    log.info("Construction des variables et des étiquettes")
    table, sides, aux = assemble(load_frames(folder))
    floats = table.select_dtypes("float64").columns.difference(fx.CONTEXT)
    table[floats] = table[floats].astype("float32")
    cache.mkdir(parents=True, exist_ok=True)
    for old in cache.glob("*.parquet"):
        old.unlink()
    for name, frame in (("table", table), ("long", sides[1]), ("short", sides[-1]), ("aux", aux)):
        frame.to_parquet(files[name])
    log.info("%s bougies de 15 min, %s occasions LONG, %s occasions SHORT", len(table), len(sides[1]), len(sides[-1]))
    return table, sides, aux
