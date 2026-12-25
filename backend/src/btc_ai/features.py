"""Construction des variables. Un seul code pour l'entraînement et le direct.

Chaque timeframe est joint sur `available_at` (sa clôture) : une bougie de 4 h n'est visible qu'une fois fermée.
Toutes les variables sont relatives (ATR, pourcentages, rangs) pour rester comparables entre 2017 et aujourd'hui.
Aucune fenêtre ne dépasse 200 bougies, donc le direct reproduit exactement l'historique avec peu de données.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from btc_ai import technical as ta
from btc_ai.config import BASE_TF
from btc_ai.engine_client import step
from btc_ai.regime import regimes

HIGHER = ("5m", "1h", "4h", "12h", "1d")
OHLCV = ["open", "high", "low", "close", "volume", "buy_volume"]
INDICATORS = ["rsi_14", "macd_hist", "ema_9", "ema_20", "ema_50", "ema_200", "bb_middle", "bb_upper", "bb_lower",
              "atr_14", "adx_14", "plus_di_14", "minus_di_14", "vwap_session", "vwap_20", "obv", "stochrsi_k",
              "stochrsi_d", "bars_since_gap"]
DERIVATIVES = ["perp_basis_pct", "perp_volume", "binance_open_interest_btc", "binance_ls_ratio_accounts",
               "binance_ls_ratio_top_positions", "binance_taker_buy_sell_ratio", "binance_funding_rate", "bybit_funding_rate"]
MACRO = ["fear_greed", "mvrv", "dxy_synthetic", "us_2y_pct", "active_addresses"]
COLUMNS = {
    "1m": ["open_time", "available_at", *OHLCV],
    "5m": ["open_time", "available_at", *OHLCV, *INDICATORS],
    "15m": ["open_time", "available_at", *OHLCV, *INDICATORS, *DERIVATIVES],
    "1h": ["open_time", "available_at", *OHLCV, *INDICATORS],
    "4h": ["open_time", "available_at", *OHLCV, *INDICATORS],
    "12h": ["open_time", "available_at", *OHLCV, *INDICATORS],
    "1d": ["open_time", "available_at", *OHLCV, *INDICATORS, *MACRO],
}
LIVE_BARS = {"1m": 1500, "5m": 700, "15m": 1200, "1h": 700, "4h": 600, "12h": 500, "1d": 500}
MIN_CONTIGUOUS = 60  # bougies de 15 min sans trou exigées avant toute décision
SEQUENCE = ["seq_ret", "seq_range", "seq_body", "seq_vol", "seq_buy", "seq_rsi", "seq_macd", "seq_bb", "seq_ema20", "seq_ema200"]
SEQ_LEN = 64
CONTEXT = ["close", "atr_14", "swing_low", "swing_high", "support", "resistance", "support_2", "resistance_2"]


def ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b.abs() > 1e-12)


def relative(f: pd.DataFrame) -> pd.DataFrame:
    """Variables d'un timeframe, toutes sans unité de prix."""
    c, atr, vol = f["close"], f["atr_14"].where(f["atr_14"] > 0), f["volume"]
    out = {
        "ret1": c.diff() / atr, "ret4": c.diff(4) / atr, "ret16": c.diff(16) / atr,
        "rsi": f["rsi_14"] / 100, "rsi_d3": f["rsi_14"].diff(3) / 100, "macd": f["macd_hist"] / atr,
        "macd_d1": f["macd_hist"].diff() / atr,
        "ema20": (c - f["ema_20"]) / atr, "ema50": (c - f["ema_50"]) / atr, "ema200": (c - f["ema_200"]) / atr,
        "ema_fan": (f["ema_20"] - f["ema_50"]) / atr,
        "bb_pos": ratio(c - f["bb_lower"], f["bb_upper"] - f["bb_lower"]), "bb_width": (f["bb_upper"] - f["bb_lower"]) / atr,
        "adx": f["adx_14"] / 100, "di": (f["plus_di_14"] - f["minus_di_14"]) / 100,
        "stoch": f["stochrsi_k"] / 100, "stoch_d": (f["stochrsi_k"] - f["stochrsi_d"]) / 100,
        "vwap20": (c - f["vwap_20"]) / atr, "atr_pct": atr / c * 100,
        "atr_rank": atr.div(c).rolling(200, min_periods=100).rank(pct=True),
        "obv": ratio(f["obv"].diff(10), vol.rolling(10).sum()),
        "vol_ratio": ratio(vol, vol.rolling(50, min_periods=20).mean()).clip(0, 20),
        "buy": ratio(f["buy_volume"], vol) - 0.5, "buy10": ratio(f["buy_volume"].rolling(10).sum(), vol.rolling(10).sum()) - 0.5,
        "range_pos": ratio(c - f["low"].rolling(50).min(), f["high"].rolling(50).max() - f["low"].rolling(50).min()),
    }
    return pd.DataFrame(out, index=f.index)


def technical_block(f: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    atr, c = f["atr_14"].where(f["atr_14"] > 0), f["close"]
    out = {
        "trend_score": t["trend_score"], "fib": t["fib_position"].clip(-2, 3), "leg": t["leg_direction"],
        "sup_dist": ((c - t["support"]) / atr).clip(0, 20), "res_dist": ((t["resistance"] - c) / atr).clip(0, 20),
        "upline": ((c - t["up_line"]) / atr).clip(-20, 20), "downline": ((c - t["down_line"]) / atr).clip(-20, 20),
        "n_long": t[ta.LONG_PATTERNS].rolling(8, min_periods=1).sum().sum(axis=1),
        "n_short": t[ta.SHORT_PATTERNS].rolling(8, min_periods=1).sum().sum(axis=1),
    }
    return pd.DataFrame(out, index=f.index)


def _micro(m: pd.DataFrame) -> pd.DataFrame:
    """Résumé des bougies d'une minute : volatilité réalisée et déséquilibre acheteurs / vendeurs."""
    log_return = np.log(m["close"]).diff()
    return pd.DataFrame({
        "available_at": m["available_at"],
        "m1_rv15": log_return.rolling(15).std() * 100, "m1_rv60": log_return.rolling(60).std() * 100,
        "m1_rv240": log_return.rolling(240).std() * 100,
        "m1_flow15": ratio(m["buy_volume"].rolling(15).sum(), m["volume"].rolling(15).sum()) - 0.5,
        "m1_flow60": ratio(m["buy_volume"].rolling(60).sum(), m["volume"].rolling(60).sum()) - 0.5,
        "m1_ret5": m["close"].pct_change(5) * 100,
    })


def _join(left: pd.DataFrame, right: pd.DataFrame, tolerance: pd.Timedelta) -> pd.DataFrame:
    return pd.merge_asof(left, right.dropna(subset=["available_at"]).sort_values("available_at"), on="available_at",
                         direction="backward", tolerance=tolerance)


def build(frames: dict[str, pd.DataFrame], with_timeframes: bool = False):
    """Table à une ligne par bougie de 15 min. Avec `with_timeframes`, renvoie aussi l'analyse de chaque timeframe."""
    frames = {tf: f.sort_values("open_time", ignore_index=True) for tf, f in frames.items()}
    for tf, f in frames.items():
        if "available_at" not in f:
            f["available_at"] = f["open_time"] + step(tf)
    base, details = frames[BASE_TF], {}
    technical = ta.analyse(base)
    rel = relative(base)
    out = pd.concat([
        base[["open_time", "available_at", "open", "high", "low", "volume", "bars_since_gap", "binance_funding_rate"]],
        base[["close", "atr_14"]], technical[CONTEXT[2:]],
        rel.add_prefix("m15_"), technical_block(base, technical).add_prefix("m15_"), regimes(base).add_prefix("m15_reg_"),
        technical[ta.STRUCTURE].add_prefix("ev15_"),
        technical[[*ta.LONG_PATTERNS, *ta.SHORT_PATTERNS, "doji"]].astype("int8").add_prefix("ev15_"),
    ], axis=1)
    if with_timeframes:
        details[BASE_TF] = (base, technical, regimes(base))

    # Dérivés : variations et rangs, car les niveaux bruts changent d'ordre de grandeur avec les années.
    oi = base["binance_open_interest_btc"]
    out["d_oi_1h"], out["d_oi_4h"], out["d_oi_24h"] = (oi.pct_change(n, fill_method=None).clip(-1, 1) * 100 for n in (4, 16, 96))
    out["d_basis"], out["d_taker"] = base["perp_basis_pct"], base["binance_taker_buy_sell_ratio"]
    for name, column in (("d_ls", "binance_ls_ratio_accounts"), ("d_ls_top", "binance_ls_ratio_top_positions")):
        mean, std = base[column].rolling(192, min_periods=96).mean(), base[column].rolling(192, min_periods=96).std()
        out[f"{name}_z"] = ratio(base[column] - mean, std).clip(-6, 6)
    out["d_funding"], out["d_funding_gap"] = base["binance_funding_rate"] * 1e4, (base["binance_funding_rate"] - base["bybit_funding_rate"]) * 1e4
    out["d_perp_share"] = ratio(base["perp_volume"], base["volume"]).clip(0, 100)

    sequence = {
        "seq_ret": rel["ret1"], "seq_range": (base["high"] - base["low"]) / base["atr_14"], "seq_body": (base["close"] - base["open"]) / base["atr_14"],
        "seq_vol": np.log1p(rel["vol_ratio"]), "seq_buy": rel["buy"] * 4, "seq_rsi": rel["rsi"] * 2 - 1, "seq_macd": rel["macd"],
        "seq_bb": rel["bb_pos"] * 2 - 1, "seq_ema20": rel["ema20"], "seq_ema200": rel["ema200"] / 5}
    out = pd.concat([out, pd.DataFrame(sequence).clip(-8, 8).fillna(0).astype("float32")], axis=1)

    hour = base["available_at"].dt.hour + base["available_at"].dt.minute / 60
    out["t_sin"], out["t_cos"] = np.sin(hour * np.pi / 12), np.cos(hour * np.pi / 12)
    out["t_weekend"] = (base["available_at"].dt.dayofweek >= 5).astype("int8")

    for tf in HIGHER:
        f = frames[tf]
        t, r = ta.analyse(f), regimes(f)
        if with_timeframes:
            details[tf] = (f, t, r)
        key = {"5m": "m5", "1h": "h1", "4h": "h4", "12h": "h12", "1d": "d1"}[tf]
        block = pd.concat([f[["available_at"]], relative(f).add_prefix(f"{key}_"), r.add_prefix(f"{key}_reg_")], axis=1)
        if tf != "5m":
            block = pd.concat([block, technical_block(f, t).add_prefix(f"{key}_")], axis=1)
        if tf == "1h":
            events = t[[*ta.LONG_PATTERNS, *ta.SHORT_PATTERNS]].astype("int8").add_prefix("ev1h_")
            block = pd.concat([block, events, f["available_at"].rename("h1_closed_at")], axis=1)
        if tf == "1d":
            block["x_fear"], block["x_fear_d7"] = f["fear_greed"] / 100, f["fear_greed"].diff(7) / 100
            block["x_mvrv"], block["x_mvrv_d30"] = f["mvrv"], f["mvrv"].diff(30)
            block["x_dxy_d20"] = f["dxy_synthetic"].pct_change(20, fill_method=None) * 100
            block["x_us2y_d20"] = f["us_2y_pct"].diff(20)
            block["x_addr_d30"] = f["active_addresses"].pct_change(30, fill_method=None) * 100
        out = _join(out, block, step(tf) * 2)
    minute = frames["1m"]
    out = _join(out, _micro(minute), pd.Timedelta("5min"))
    if with_timeframes:
        enriched = minute.copy()
        details["1m"] = (enriched, None, None)

    # Les figures 1 h ne déclenchent qu'au moment exact où leur bougie se ferme.
    fresh = out["h1_closed_at"] == out["available_at"]
    for name in [*ta.LONG_PATTERNS, *ta.SHORT_PATTERNS]:
        out[f"ev1h_{name}"] = (out[f"ev1h_{name}"].fillna(0).astype(bool) & fresh).astype("int8")
    out = out.drop(columns="h1_closed_at").copy()

    # Accord entre échelles : compté, jamais supposé.
    trends = out[["m15_reg_trend", "h1_reg_trend", "h4_reg_trend", "h12_reg_trend", "d1_reg_trend"]].fillna(0)
    out["mtf_sum"], out["mtf_conflict"] = trends.sum(axis=1), ((trends > 0).any(axis=1) & (trends < 0).any(axis=1)).astype("int8")
    for side, names, near in ((1, ta.LONG_PATTERNS, "m15_sup_dist"), (-1, ta.SHORT_PATTERNS, "m15_res_dist")):
        chart = [n for n in names if n not in ta.CANDLES]
        candles = [n for n in names if n in ta.CANDLES]
        # Un chandelier seul ne suffit pas : il doit apparaître près d'un support (ou d'une résistance).
        setup = out[[f"ev15_{n}" for n in chart]].any(axis=1) | out[[f"ev1h_{n}" for n in chart]].any(axis=1)
        setup |= out[[f"ev15_{n}" for n in candles]].any(axis=1) & (out[near] < 1.0)
        out[f"setup_{'long' if side > 0 else 'short'}"] = setup & (out["bars_since_gap"] >= MIN_CONTIGUOUS)
    return (out, details) if with_timeframes else out


def setup_names(row: pd.Series, side: int) -> list[str]:
    names = ta.LONG_PATTERNS if side > 0 else ta.SHORT_PATTERNS
    found = [f"{ta.LABELS[n]} (15m)" for n in names if row.get(f"ev15_{n}")]
    return found + [f"{ta.LABELS[n]} (1h)" for n in names if row.get(f"ev1h_{n}")]


def model_columns(table: pd.DataFrame) -> list[str]:
    prefixes = ("m15_", "m5_", "h1_", "h4_", "h12_", "d1_", "d_", "x_", "t_", "m1_", "mtf_", "ev15_", "ev1h_")
    return [c for c in table.columns if c.startswith(prefixes)]


def sequences(table: pd.DataFrame, positions: np.ndarray) -> np.ndarray:
    """Tenseur (n, SEQ_LEN, canaux) des bougies qui précèdent chaque position, elle-même incluse."""
    values = table[SEQUENCE].to_numpy("float32")
    padded = np.vstack([np.zeros((SEQ_LEN - 1, values.shape[1]), "float32"), values])
    index = np.asarray(positions)[:, None] + np.arange(SEQ_LEN)[None, :]
    return padded[index]
