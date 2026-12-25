"""Analyse technique causale : pivots, structure, figures chartistes, chandeliers, supports et résistances.

Règle unique : à la bougie i, rien n'utilise une bougie postérieure à i. Un pivot en position p n'est connu
qu'à p + WING, une fois confirmé par les bougies suivantes ; il n'est jamais daté de p dans les features.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WING = 3  # bougies de confirmation de chaque côté d'un pivot
MAX_AGE = 160  # au-delà, un pivot n'entre plus dans les figures
HOLD = 4  # une figure reste active pendant HOLD bougies après son déclenchement

LONG_PATTERNS = ["breakout_up", "retest_up", "fakeout_down", "double_bottom", "inverse_head_shoulders", "triangle_up",
                 "bull_flag", "falling_wedge", "trendline_break_up", "bullish_engulfing", "hammer", "morning_star", "bull_pin_bar"]
SHORT_PATTERNS = ["breakout_down", "retest_down", "fakeout_up", "double_top", "head_shoulders", "triangle_down",
                  "bear_flag", "rising_wedge", "trendline_break_down", "bearish_engulfing", "shooting_star", "evening_star",
                  "bear_pin_bar"]
CANDLES = {"bullish_engulfing", "hammer", "morning_star", "bull_pin_bar", "bearish_engulfing", "shooting_star",
           "evening_star", "bear_pin_bar"}
STRUCTURE = ["higher_high", "higher_low", "lower_high", "lower_low"]
LABELS = {
    "breakout_up": "Cassure de résistance", "retest_up": "Retest de support après cassure", "fakeout_down": "Fausse cassure baissière",
    "double_bottom": "Double creux", "inverse_head_shoulders": "Tête-épaules inversée", "triangle_up": "Sortie de triangle par le haut",
    "bull_flag": "Drapeau haussier", "falling_wedge": "Biseau descendant", "trendline_break_up": "Cassure de ligne de tendance baissière",
    "bullish_engulfing": "Avalement haussier", "hammer": "Marteau", "morning_star": "Étoile du matin", "bull_pin_bar": "Pin bar haussière",
    "breakout_down": "Cassure de support", "retest_down": "Retest de résistance après cassure", "fakeout_up": "Fausse cassure haussière",
    "double_top": "Double sommet", "head_shoulders": "Tête-épaules", "triangle_down": "Sortie de triangle par le bas",
    "bear_flag": "Drapeau baissier", "rising_wedge": "Biseau ascendant", "trendline_break_down": "Cassure de ligne de tendance haussière",
    "bearish_engulfing": "Avalement baissier", "shooting_star": "Étoile filante", "evening_star": "Étoile du soir",
    "bear_pin_bar": "Pin bar baissière", "doji": "Doji", "higher_high": "Plus haut ascendant", "higher_low": "Plus bas ascendant",
    "lower_high": "Plus haut descendant", "lower_low": "Plus bas descendant",
}
FIB = (0.236, 0.382, 0.5, 0.618, 0.786)


def candlesticks(f: pd.DataFrame) -> pd.DataFrame:
    """Chandeliers, retenus seulement dans leur contexte (après un mouvement contraire)."""
    o, h, l, c, atr = (f[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr_14"))
    body, rng = np.abs(c - o), np.maximum(h - l, 1e-9)
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l

    def lag(x: np.ndarray, n: int = 1) -> np.ndarray:
        return np.r_[np.full(n, np.nan), x[:-n]] if len(x) > n else np.full(len(x), np.nan)

    with np.errstate(invalid="ignore"):
        move = (lag(c) - lag(c, 7)) / atr
        down, up, significant = move < -0.8, move > 0.8, rng > 0.6 * atr
        po, pc, pb = lag(o), lag(c), lag(body)
        out = {
            "doji": body < 0.08 * rng,
            "bullish_engulfing": down & (pc < po) & (c > o) & (c >= po) & (o <= pc) & (body > pb) & significant,
            "bearish_engulfing": up & (pc > po) & (c < o) & (c <= po) & (o >= pc) & (body > pb) & significant,
            "hammer": down & (lower > 2 * body) & (upper < 0.3 * rng) & (body > 0.1 * rng) & significant,
            "shooting_star": up & (upper > 2 * body) & (lower < 0.3 * rng) & (body > 0.1 * rng) & significant,
            "bull_pin_bar": down & (lower > 0.66 * rng) & (c > l + 0.6 * rng) & significant,
            "bear_pin_bar": up & (upper > 0.66 * rng) & (c < l + 0.4 * rng) & significant,
        }
        o2, c2, b2 = lag(o, 2), lag(c, 2), lag(body, 2)
        small = pb < 0.5 * b2
        out["morning_star"] = (lag(c, 2) - lag(c, 8) < -0.8 * atr) & (c2 < o2) & (b2 > 0.5 * atr) & small & (c > o) & (c > (o2 + c2) / 2)
        out["evening_star"] = (lag(c, 2) - lag(c, 8) > 0.8 * atr) & (c2 > o2) & (b2 > 0.5 * atr) & small & (c < o) & (c < (o2 + c2) / 2)
    return pd.DataFrame(out, index=f.index)


def pivots(high: np.ndarray, low: np.ndarray, wing: int = WING) -> tuple[np.ndarray, np.ndarray]:
    """Positions des sommets et des creux. Connus seulement `wing` bougies plus tard."""
    n, size = len(high), 2 * wing + 1
    if n < size:
        return np.array([], int), np.array([], int)
    hw = np.lib.stride_tricks.sliding_window_view(high, size)
    lw = np.lib.stride_tricks.sliding_window_view(low, size)
    tops = np.flatnonzero((hw.argmax(1) == wing) & (hw[:, wing] > hw[:, 0])) + wing
    bottoms = np.flatnonzero((lw.argmin(1) == wing) & (lw[:, wing] < lw[:, 0])) + wing
    return tops, bottoms


@dataclass(slots=True)
class Line:
    slope: float
    value: float  # valeur à la bougie courante


def _line(points: list[tuple[int, float]], i: int) -> Line:
    (x1, y1), (x2, y2) = points[-2], points[-1]
    slope = (y2 - y1) / (x2 - x1)
    return Line(slope, y2 + slope * (i - x2))


NUMERIC = ["support", "resistance", "support_2", "resistance_2", "swing_low", "swing_high", "fib_position",
           "leg_direction", "trend_score", "up_line", "down_line"]


def structure(f: pd.DataFrame) -> pd.DataFrame:
    """Parcourt les bougies une seule fois en ne gardant que les pivots déjà confirmés."""
    high, low, close, atr = (f[k].to_numpy(float) for k in ("high", "low", "close", "atr_14"))
    n = len(f)
    tops, bottoms = pivots(high, low)
    top_at, bottom_at = {t + WING: t for t in tops.tolist()}, {b + WING: b for b in bottoms.tolist()}
    names = [p for p in LONG_PATTERNS + SHORT_PATTERNS if p not in CANDLES]
    events = {name: np.zeros(n, bool) for name in names}
    shape = {name: np.zeros(n, np.int8) for name in STRUCTURE}
    numbers = {name: np.full(n, np.nan) for name in NUMERIC}
    H: list[tuple[int, float]] = []
    L: list[tuple[int, float]] = []
    last_break: dict[str, tuple[int, float]] = {}
    fired: dict[str, int] = {}

    def fire(name: str, i: int, cooldown: int = 12) -> None:
        if i - fired.get(name, -10**9) >= cooldown:
            events[name][i] = True
            fired[name] = i

    for i in range(n):
        if i in top_at:
            H.append((top_at[i], high[top_at[i]]))
            del H[:-12]
        if i in bottom_at:
            L.append((bottom_at[i], low[bottom_at[i]]))
            del L[:-12]
        a, c = atr[i], close[i]
        if not a > 0 or len(H) < 3 or len(L) < 3:
            continue
        prev = close[i - 1]
        hs, ls = [p for p in H if i - p[0] <= MAX_AGE], [p for p in L if i - p[0] <= MAX_AGE]
        # Niveaux : un ancien sommet cassé devient support, et inversement.
        levels = sorted([p[1] for p in hs] + [p[1] for p in ls])
        below, above = [x for x in levels if x < c - 0.1 * a], [x for x in levels if x > c + 0.1 * a]
        if below:
            numbers["support"][i] = below[-1]
            numbers["support_2"][i] = next((x for x in reversed(below) if x < below[-1] - 0.5 * a), np.nan)
        if above:
            numbers["resistance"][i] = above[0]
            numbers["resistance_2"][i] = next((x for x in above if x > above[0] + 0.5 * a), np.nan)
        numbers["swing_low"][i], numbers["swing_high"][i] = L[-1][1], H[-1][1]

        hh, hl = H[-1][1] > H[-2][1], L[-1][1] > L[-2][1]
        shape["higher_high"][i], shape["lower_high"][i] = hh, not hh
        shape["higher_low"][i], shape["lower_low"][i] = hl, not hl
        numbers["trend_score"][i] = (1 if hh else -1) + (1 if hl else -1)

        # Fibonacci sur la dernière jambe : 0 = fin du mouvement, 1 = origine.
        top, bottom = H[-1], L[-1]
        size = top[1] - bottom[1]
        if size > a:
            rising = top[0] > bottom[0]
            numbers["leg_direction"][i] = 1 if rising else -1
            numbers["fib_position"][i] = (top[1] - c) / size if rising else (c - bottom[1]) / size

        if len(hs) < 2 or len(ls) < 2:
            continue
        # Cassure, retest, fausse cassure.
        key_high, key_low = max(p[1] for p in hs[-3:]), min(p[1] for p in ls[-3:])
        if prev <= key_high < c - 0.1 * a:
            fire("breakout_up", i)
            last_break["up"] = (i, key_high)
        if prev >= key_low > c + 0.1 * a:
            fire("breakout_down", i)
            last_break["down"] = (i, key_low)
        if "up" in last_break:
            j, level = last_break["up"]
            if 2 <= i - j <= 24 and low[i] <= level + 0.25 * a and c > level + 0.1 * a and c > prev:
                fire("retest_up", i)
            if 1 <= i - j <= 6 and c < level - 0.1 * a:
                fire("fakeout_up", i)
                del last_break["up"]
        if "down" in last_break:
            j, level = last_break["down"]
            if 2 <= i - j <= 24 and high[i] >= level - 0.25 * a and c < level - 0.1 * a and c < prev:
                fire("retest_down", i)
            if 1 <= i - j <= 6 and c > level + 0.1 * a:
                fire("fakeout_down", i)
                del last_break["down"]

        # Doubles sommets et creux : validés par la cassure de la ligne de cou.
        (x1, y1), (x2, y2) = hs[-2:]
        neck = min((p[1] for p in L if x1 < p[0] < x2), default=np.nan)
        if x2 - x1 >= 6 and abs(y1 - y2) < 0.6 * a and (y1 + y2) / 2 - neck > 1.5 * a and prev >= neck > c:
            fire("double_top", i)
        (x1, y1), (x2, y2) = ls[-2:]
        neck = max((p[1] for p in H if x1 < p[0] < x2), default=np.nan)
        if x2 - x1 >= 6 and abs(y1 - y2) < 0.6 * a and neck - (y1 + y2) / 2 > 1.5 * a and prev <= neck < c:
            fire("double_bottom", i)

        # Tête-épaules : ligne de cou entre les deux creux (ou sommets) intermédiaires.
        if len(hs) >= 3:
            s1, head, s2 = hs[-3:]
            valleys = [p for p in L if s1[0] < p[0] < s2[0]]
            if len(valleys) >= 2 and head[1] > max(s1[1], s2[1]) + 0.7 * a and abs(s1[1] - s2[1]) < 1.2 * a:
                line = _line([valleys[0], valleys[-1]], i)
                if prev >= line.value - line.slope and c < line.value:
                    fire("head_shoulders", i)
        if len(ls) >= 3:
            s1, head, s2 = ls[-3:]
            peaks = [p for p in H if s1[0] < p[0] < s2[0]]
            if len(peaks) >= 2 and head[1] < min(s1[1], s2[1]) - 0.7 * a and abs(s1[1] - s2[1]) < 1.2 * a:
                line = _line([peaks[0], peaks[-1]], i)
                if prev <= line.value - line.slope and c > line.value:
                    fire("inverse_head_shoulders", i)

        # Lignes de tendance, triangles et biseaux.
        upper, lower = _line(hs[-2:], i), _line(ls[-2:], i)
        numbers["down_line"][i], numbers["up_line"][i] = upper.value, lower.value
        su, sl = upper.slope / a, lower.slope / a
        crossed_up = prev <= upper.value - upper.slope and c > upper.value
        crossed_down = prev >= lower.value - lower.slope and c < lower.value
        if crossed_up and su < -0.01:
            fire("trendline_break_up", i)
        if crossed_down and sl > 0.01:
            fire("trendline_break_down", i)
        start = max(hs[-2][0], ls[-2][0])
        width_then, width_now = (_line(hs[-2:], start).value - _line(ls[-2:], start).value), upper.value - lower.value
        if i - start >= 6 and width_then > 1.5 * a and 0 < width_now < 0.8 * width_then:
            if su > 0.02 and sl > 0.02 and crossed_down:
                fire("rising_wedge", i)
            elif su < -0.02 and sl < -0.02 and crossed_up:
                fire("falling_wedge", i)
            elif su <= 0.02 and sl >= -0.02:
                if crossed_up:
                    fire("triangle_up", i)
                elif crossed_down:
                    fire("triangle_down", i)

        # Drapeaux : impulsion forte, puis pause étroite et peu profonde, puis reprise.
        if i >= 24:
            flag_high, flag_low = high[i - 8:i].max(), low[i - 8:i].min()
            pole = close[i - 9] - close[i - 21]
            narrow = flag_high - flag_low < 0.5 * abs(pole)
            if pole > 3.5 * a and narrow and flag_low > close[i - 9] - 0.5 * pole and prev <= flag_high < c:
                fire("bull_flag", i)
            if pole < -3.5 * a and narrow and flag_high < close[i - 9] - 0.5 * pole and prev >= flag_low > c:
                fire("bear_flag", i)
    return pd.DataFrame({**events, **shape, **numbers}, index=f.index)


def analyse(f: pd.DataFrame) -> pd.DataFrame:
    """Toutes les colonnes techniques, alignées sur `f`."""
    return pd.concat([structure(f), candlesticks(f)], axis=1)


def active(flags: pd.Series, bars: int = HOLD) -> pd.Series:
    return flags.astype(float).rolling(bars, min_periods=1).max().astype(bool)


def fibonacci_levels(row: pd.Series) -> list[dict]:
    top, bottom = row.get("swing_high"), row.get("swing_low")
    if not (pd.notna(top) and pd.notna(bottom) and pd.notna(row.get("leg_direction"))) or top <= bottom:
        return []
    rising = row["leg_direction"] > 0
    return [{"ratio": r, "price": round(top - r * (top - bottom) if rising else bottom + r * (top - bottom), 2)} for r in FIB]
