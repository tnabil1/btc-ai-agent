"""Plan de trade (entrée, SL, TP) et étiquettes.

La même fonction fixe le SL et le TP à l'entraînement, en backtest et en direct. C'est ce qui permet aux
probabilités de porter exactement sur le TP et le SL affichés.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from btc_ai.config import SL_HARD_LIMIT

MIN_SL_ATR, MAX_SL_ATR = 1.0, 3.0
BUFFER_ATR = 0.25
# Les frais aller-retour représentent environ 0,14 % du prix. Avec un stop de 0,2 %, ils coûtent 0,7 R : aucun modèle
# réaliste ne compense cela. Le stop vise donc au moins 0,5 % du prix, sans jamais dépasser la limite de 400 unités.
MIN_SL_PRICE = 0.005
TARGET_RR, MAX_RR = 2.0, 3.0
HORIZON_MINUTES = 12 * 60
CLASSES = ("sl", "timeout", "tp")


def build_plans(f: pd.DataFrame, side: int) -> pd.DataFrame:
    """side = 1 (LONG) ou -1 (SHORT). `f` contient close, atr_14, swing_low, swing_high, support(_2), resistance(_2)."""
    entry, atr = f["close"].to_numpy(float), f["atr_14"].to_numpy(float)
    swing = f["swing_low" if side > 0 else "swing_high"].to_numpy(float)
    near = f["resistance" if side > 0 else "support"].to_numpy(float)
    far = f["resistance_2" if side > 0 else "support_2"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        structural = side * (entry - swing) + BUFFER_ATR * atr  # derrière le dernier creux ou sommet
        floor = np.maximum(MIN_SL_ATR * atr, np.minimum(MIN_SL_PRICE * entry, SL_HARD_LIMIT))
        sl = np.where(structural >= floor, structural, floor)
        too_wide = sl > np.maximum(MAX_SL_ATR * atr, floor)
        # Objectif : juste avant le premier niveau situé entre 2 et 3 fois le risque, sinon 2 fois le risque.
        target = np.full(len(f), np.nan)
        for level in (far, near):
            distance = side * (level - entry) - 0.1 * atr
            usable = (distance >= TARGET_RR * sl) & (distance <= MAX_RR * sl)
            target = np.where(usable, distance, target)
        tp = np.where(np.isnan(target), TARGET_RR * sl, target)
        obstacle = side * (near - entry)
        valid = np.isfinite(sl) & (atr > 0) & ~too_wide & (sl <= SL_HARD_LIMIT) & (tp < 0.5 * entry)
    reason = np.select(
        [~np.isfinite(sl) | ~(atr > 0), too_wide, sl > SL_HARD_LIMIT],
        ["structure inconnue", "structure trop éloignée", "SL supérieur à 400"], "")
    return pd.DataFrame({
        "entry": entry, "sl_distance": sl, "tp_distance": tp, "sl": entry - side * sl, "tp": entry + side * tp,
        "rr": tp / sl, "valid": valid, "reason": reason,
        "plan_sl_atr": sl / atr, "plan_rr": tp / sl, "plan_sl_pct": sl / entry * 100,
        # Part du chemin vers le TP libre d'obstacle : 1 si aucun niveau ne gêne.
        "plan_clear_path": np.where(np.isfinite(obstacle), np.clip(obstacle / tp, 0, 1), 1.0),
    }, index=f.index)


class MinutePath:
    """Bougies d'une minute, pour savoir lequel du TP ou du SL est touché en premier."""

    def __init__(self, minutes: pd.DataFrame) -> None:
        self.time = minutes["open_time"].to_numpy("datetime64[us]").astype("int64")
        self.open, self.high, self.low, self.close = (minutes[k].to_numpy(float) for k in ("open", "high", "low", "close"))

    def resolve(self, start_us: int, side: int, sl: float, tp: float, minutes: int = HORIZON_MINUTES) -> dict | None:
        """Parcourt le chemin après `start_us`. None si les données manquent ou si l'horizon n'est pas écoulé.

        Si le TP et le SL sont touchés dans la même minute, l'ordre est inconnu : on retient le SL.
        """
        horizon = minutes * 60_000_000
        i = int(np.searchsorted(self.time, start_us))
        j = int(np.searchsorted(self.time, start_us + horizon))
        if i >= len(self.time) or self.time[i] - start_us > 5 * 60_000_000:
            return None
        high, low = self.high[i:j], self.low[i:j]
        hit_sl = low <= sl if side > 0 else high >= sl
        hit_tp = high >= tp if side > 0 else low <= tp
        a = int(hit_sl.argmax()) if hit_sl.any() else 10**9
        b = int(hit_tp.argmax()) if hit_tp.any() else 10**9
        if a == b == 10**9:
            if j - i < 0.98 * minutes:
                return None
            k, outcome, price = j - 1, "timeout", float(self.close[j - 1])
        elif a <= b:
            # Ouverture au-delà du SL : exécution au prix d'ouverture, pire que le SL prévu.
            k, outcome = i + a, "sl"
            gap = self.open[k]
            price = float(min(sl, gap) if side > 0 else max(sl, gap))
        else:
            k, outcome, price = i + b, "tp", float(tp)
        # Un trou de données avant le dénouement rend le résultat incertain.
        if (self.time[k] - self.time[i]) / 60_000_000 - (k - i) > 5:
            return None
        return {"outcome": outcome, "price": price, "exit_us": int(self.time[k]) + 60_000_000,
                "minutes": (int(self.time[k]) + 60_000_000 - start_us) / 60_000_000}


def label(plans: pd.DataFrame, available_at: pd.Series, path: MinutePath, side: int) -> pd.DataFrame:
    """Classe 0 = SL, 1 = délai écoulé, 2 = TP ; NaN si le résultat n'est pas connu avec certitude."""
    starts = available_at.to_numpy("datetime64[us]").astype("int64")
    n = len(plans)
    outcome, gross, minutes = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    entry, sl, tp, distance = (plans[k].to_numpy(float) for k in ("entry", "sl", "tp", "sl_distance"))
    for i in np.flatnonzero(plans["valid"].to_numpy()):
        result = path.resolve(int(starts[i]), side, sl[i], tp[i])
        if result:
            outcome[i] = CLASSES.index(result["outcome"])
            gross[i] = side * (result["price"] - entry[i]) / distance[i]
            minutes[i] = result["minutes"]
    return pd.DataFrame({"outcome": outcome, "gross_r": gross, "minutes": minutes}, index=plans.index)


def cost_r(entry: np.ndarray | float, sl_distance: np.ndarray | float, fee_pct: float, slippage_pct: float) -> np.ndarray | float:
    """Frais et slippage aller-retour, exprimés en multiples du risque."""
    return 2 * (fee_pct + slippage_pct) / 100 * entry / sl_distance


def expected_value(p_tp, p_sl, p_timeout, rr, timeout_r, cost):
    """Espérance nette en R d'un plan."""
    return p_tp * rr - p_sl + p_timeout * timeout_r - cost
