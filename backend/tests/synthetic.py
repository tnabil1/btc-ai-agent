"""Marchés fictifs, réservés aux tests. `edge` > 0 cache un vrai signal dans le flux acheteur."""
from __future__ import annotations

import numpy as np
import pandas as pd

from btc_ai import features as fx

RULE = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "12h": "12h", "1d": "24h"}


def indicators(f: pd.DataFrame) -> pd.DataFrame:
    """Version compacte des indicateurs que fournit le Data Engine."""
    c, h, l, v = f["close"], f["high"], f["low"], f["volume"]
    d = c.diff()

    def wilder(x: pd.Series) -> pd.Series:
        return x.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    gain, loss = wilder(d.clip(lower=0)), wilder(-d.clip(upper=0))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    up, down, atr = h.diff(), -l.diff(), wilder(tr)
    plus, minus = (100 * wilder(x) / atr for x in (up.where((up > down) & (up > 0), 0), down.where((down > up) & (down > 0), 0)))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    middle, deviation, typical = c.rolling(20).mean(), c.rolling(20).std(ddof=0), (h + l + c) / 3
    rsi = 100 * gain / (gain + loss)
    raw = 100 * (rsi - rsi.rolling(14).min()) / (rsi.rolling(14).max() - rsi.rolling(14).min())
    day = f.index.floor("D")
    return pd.DataFrame({
        "rsi_14": rsi, "macd_hist": macd - macd.ewm(span=9, adjust=False).mean(), **{f"ema_{n}": c.ewm(span=n, adjust=False).mean() for n in (9, 20, 50, 200)},
        "bb_middle": middle, "bb_upper": middle + 2 * deviation, "bb_lower": middle - 2 * deviation, "atr_14": atr,
        "adx_14": wilder(100 * (plus - minus).abs() / (plus + minus)), "plus_di_14": plus, "minus_di_14": minus,
        "vwap_session": (typical * v).groupby(day).cumsum() / v.groupby(day).cumsum(), "vwap_20": (typical * v).rolling(20).sum() / v.rolling(20).sum(),
        "obv": (np.sign(d).fillna(0) * v).cumsum(), "stochrsi_k": raw.rolling(3).mean(), "stochrsi_d": raw.rolling(3).mean().rolling(3).mean(),
        "bars_since_gap": np.minimum(np.arange(len(f)) + 1, 1000)}, index=f.index)


def market(days: int, seed: int = 1, edge: float = 0.0, price: float = 30_000, end: str = "2026-12-23") -> dict[str, pd.DataFrame]:
    rng, n = np.random.default_rng(seed), days * 1440
    index = pd.date_range(pd.Timestamp(end, tz="UTC") - pd.Timedelta(days=days), periods=n, freq="1min", name="open_time").as_unit("us")
    volatility = np.exp(np.repeat(rng.normal(0, 0.35, days * 6), 240)) * 4.5e-4
    state = np.repeat(rng.choice([-1, 0, 1], n // 720 + 1), 720)[:n] if edge else np.zeros(n)
    walk = np.cumsum(rng.normal(0, 1, n) * volatility + state * edge * volatility)
    close = price * np.exp(walk - walk[-1] * np.linspace(0, 1, n) * 0.7)
    open_ = np.r_[close[0], close[:-1]]
    volume = rng.gamma(2, 5, n)
    minutes = pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 1.5e-4, n))), "low": np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 1.5e-4, n))),
        "close": close, "volume": volume, "buy_volume": volume * np.clip(0.5 + state * 0.06 + rng.normal(0, 0.08, n), 0.02, 0.98)}, index=index)
    out = {}
    for tf, rule in RULE.items():
        f = minutes if tf == "1m" else minutes.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "buy_volume": "sum"})
        if tf != "1m":
            f = pd.concat([f, indicators(f)], axis=1)
        f = f.reset_index()
        f["open_time"] = f["open_time"].dt.as_unit("us")
        f.insert(1, "available_at", (f["open_time"] + pd.Timedelta(rule)).dt.as_unit("us"))
        extra = {"15m": fx.DERIVATIVES, "1d": fx.MACRO}.get(tf, [])
        for name in extra:
            f[name] = rng.normal(1e-4, 5e-5, len(f)) if "funding" in name else np.abs(rng.normal(1, 0.05, len(f)))
        out[tf] = f
    return out
