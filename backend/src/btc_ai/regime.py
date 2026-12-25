"""Régime de marché : trois axes indépendants, calculés par des règles causales et vérifiables.

Tendance (haussier, baissier, latéral), volatilité (haute, basse, normale), phase (accumulation, distribution).
Ce sont des classements, pas des probabilités : aucun pourcentage n'est affiché pour un régime.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TREND = {1: "haussier", -1: "baissier", 0: "latéral"}
VOLATILITY = {1: "haute volatilité", -1: "basse volatilité", 0: "volatilité normale"}
PHASE = {1: "accumulation", -1: "distribution", 0: "aucune"}


def regimes(f: pd.DataFrame) -> pd.DataFrame:
    close, atr = f["close"], f["atr_14"]
    slope = (f["ema_50"] - f["ema_50"].shift(5)) / atr
    aligned_up = (close > f["ema_50"]) & (f["ema_20"] > f["ema_50"]) & (slope > 0)
    aligned_down = (close < f["ema_50"]) & (f["ema_20"] < f["ema_50"]) & (slope < 0)
    trending = f["adx_14"] >= 20
    trend = np.select([aligned_up & trending, aligned_down & trending], [1, -1], 0)

    rank = (atr / close).rolling(200, min_periods=100).rank(pct=True)
    volatility = np.select([rank >= 0.8, rank <= 0.2], [1, -1], 0)

    # Range près d'un extrême, avec un flux acheteur (ou vendeur) qui contredit l'immobilité du prix.
    top, bottom = f["high"].rolling(100).max(), f["low"].rolling(100).min()
    place = (close - bottom) / (top - bottom).where(top > bottom)
    flow = f["obv"].diff(30) / f["volume"].rolling(30).sum().where(lambda v: v > 0)
    flat = (close.diff(30).abs() < 2.5 * atr) & (trend == 0)
    phase = np.select([flat & (place < 0.4) & (flow > 0.05), flat & (place > 0.6) & (flow < -0.05)], [1, -1], 0)
    known = f["ema_50"].notna() & atr.notna()
    return pd.DataFrame({"trend": trend, "vol": volatility, "phase": phase}, index=f.index).where(known, 0).astype("int8")


def describe(row: pd.Series, prefix: str = "") -> dict:
    return {"trend": TREND[int(row[f"{prefix}trend"])], "volatility": VOLATILITY[int(row[f"{prefix}vol"])],
            "phase": PHASE[int(row[f"{prefix}phase"])]}
