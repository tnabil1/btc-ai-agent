"""Backtest séquentiel : une position à la fois, dénouement sur bougies d'une minute, frais, slippage et funding."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from btc_ai.config import SL_HARD_LIMIT
from btc_ai.plans import cost_r

MAX_LEVERAGE = 3.0


class BacktestParams(BaseModel):
    strategy: str = Field("ai", pattern="^(ai|setups)$")
    capital: float = Field(10_000, gt=0, le=1e9)
    start: datetime | None = None
    end: datetime | None = None
    fee_pct: float = Field(0.05, ge=0, le=1)
    slippage_pct: float = Field(0.02, ge=0, le=1)
    risk_per_trade_pct: float = Field(0.5, gt=0, le=5)
    allow_long: bool = True
    allow_short: bool = True
    max_sl_distance: float = Field(SL_HARD_LIMIT, gt=0, le=SL_HARD_LIMIT)
    min_risk_reward: float = Field(2.0, ge=1.0, le=5.0)
    min_expected_value_r: float = Field(0.05, ge=-1, le=2)
    min_model_agreement: float = Field(0.66, ge=0, le=1)
    include_funding: bool = True

    @model_validator(mode="after")
    def check(self) -> BacktestParams:
        for name in ("start", "end"):
            value = getattr(self, name)
            if value is not None:
                value = pd.Timestamp(value)
                setattr(self, name, value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC"))
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("la date de début doit précéder la date de fin")
        if not (self.allow_long or self.allow_short):
            raise ValueError("au moins une direction doit être autorisée")
        return self


def select(signals: pd.DataFrame, p: BacktestParams) -> pd.DataFrame:
    """Candidats admissibles, dans l'ordre chronologique ; le meilleur d'abord s'il y en a deux au même instant."""
    s = signals[signals["outcome"].notna()]
    keep = (s["sl_distance"] <= p.max_sl_distance) & (s["rr"] >= p.min_risk_reward - 1e-9)
    keep &= ((s["side"] > 0) & p.allow_long) | ((s["side"] < 0) & p.allow_short)
    if p.start is not None:
        keep &= s["available_at"] >= p.start
    if p.end is not None:
        keep &= s["available_at"] < p.end
    if p.strategy == "ai":
        # L'espérance est recalculée avec les frais demandés.
        ev = s["ev_gross"] - cost_r(s["entry"], s["sl_distance"], p.fee_pct, p.slippage_pct)
        s = s.assign(ev=ev)
        keep &= (ev >= p.min_expected_value_r) & (s["agreement"] >= p.min_model_agreement)
    s = s[keep]
    return s.sort_values(["available_at", "ev"] if "ev" in s else ["available_at"], ascending=[True, False] if "ev" in s else True)


def settlements(start_us: int, end_us: int) -> int:
    """Nombre de règlements de funding (00 h, 08 h, 16 h UTC) traversés."""
    period = 8 * 3600 * 1_000_000
    return end_us // period - start_us // period


def run(signals: pd.DataFrame, p: BacktestParams) -> dict:
    equity, busy_until, trades = p.capital, 0, []
    chosen = select(signals, p)
    starts = chosen["available_at"].to_numpy("datetime64[us]").astype("int64")
    for start, row in zip(starts.tolist(), chosen.itertuples(index=False), strict=True):
        if start < busy_until:
            continue
        risk_cash = equity * p.risk_per_trade_pct / 100
        quantity = min(risk_cash / row.sl_distance, MAX_LEVERAGE * equity / row.entry)
        risk_cash = quantity * row.sl_distance
        end = start + int(row.minutes * 60_000_000)
        cost = cost_r(row.entry, row.sl_distance, p.fee_pct, p.slippage_pct)
        funding = 0.0
        if p.include_funding and np.isfinite(getattr(row, "funding", np.nan)):
            funding = row.side * row.funding * settlements(start, end) * row.entry / row.sl_distance
        net_r = row.gross_r - cost - funding
        pnl = net_r * risk_cash
        equity += pnl
        busy_until = end
        trades.append({
            "opened_at": pd.Timestamp(start, unit="us", tz="UTC"), "closed_at": pd.Timestamp(end, unit="us", tz="UTC"),
            "side": "LONG" if row.side > 0 else "SHORT", "entry": row.entry, "sl": row.sl, "tp": row.tp,
            "exit": row.entry + row.side * row.gross_r * row.sl_distance, "rr": row.rr,
            "outcome": ("SL", "DÉLAI", "TP")[int(row.outcome)], "gross_r": row.gross_r, "net_r": net_r, "pnl": pnl, "equity": equity,
            "minutes": row.minutes, "p_tp": getattr(row, "p_tp", None), "ev": getattr(row, "ev", None)})
        if equity <= 0:
            break
    table = pd.DataFrame(trades)
    return {"metrics": metrics(table, p.capital, p, signals), "trades": table, "candidates": int(len(chosen))}


def metrics(t: pd.DataFrame, capital: float, p: BacktestParams | None = None, signals: pd.DataFrame | None = None) -> dict:
    if t.empty:
        return {"trades": 0, "net_profit": 0.0, "roi_pct": 0.0}
    wins, losses = t.loc[t["pnl"] > 0, "pnl"], t.loc[t["pnl"] <= 0, "pnl"]
    curve = np.r_[capital, t["equity"].to_numpy()]
    peak = np.maximum.accumulate(curve)
    first = p.start if p and p.start is not None else t["opened_at"].iloc[0]
    last = p.end if p and p.end is not None else t["closed_at"].iloc[-1]
    if signals is not None and len(signals):
        first, last = max(first, signals["available_at"].min()), min(last, max(signals["available_at"].max(), t["closed_at"].iloc[-1]))
    days = pd.date_range(first.floor("D"), last.ceil("D"), freq="D")
    daily = t.set_index("closed_at")["equity"].resample("D").last().reindex(days).ffill().fillna(capital)
    returns = daily.pct_change().dropna()
    downside = np.sqrt((returns.clip(upper=0) ** 2).mean())
    monthly = daily.resample("ME").last()
    monthly_returns = (monthly / monthly.shift(fill_value=capital) - 1) * 100
    low, high = bootstrap_mean(t["net_r"].to_numpy(), t["opened_at"])
    return {
        "trades": int(len(t)), "net_profit": float(curve[-1] - capital), "final_capital": float(curve[-1]),
        "roi_pct": float((curve[-1] / capital - 1) * 100), "win_rate_pct": float((t["pnl"] > 0).mean() * 100),
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else None,
        "max_drawdown_pct": float(((peak - curve) / peak).max() * 100),
        "sharpe": float(returns.mean() / returns.std() * np.sqrt(365)) if returns.std() > 0 else None,
        "sortino": float(returns.mean() / downside * np.sqrt(365)) if downside > 0 else None,
        "average_win": float(wins.mean()) if len(wins) else 0.0, "average_loss": float(losses.mean()) if len(losses) else 0.0,
        "average_r": float(t["net_r"].mean()), "average_r_low": low, "average_r_high": high,
        "average_minutes": float(t["minutes"].mean()), "longs": int((t["side"] == "LONG").sum()), "shorts": int((t["side"] == "SHORT").sum()),
        "monthly": [{"month": f"{k:%Y-%m}", "return_pct": round(float(v), 3)} for k, v in monthly_returns.items()],
        "from": first.isoformat(), "to": last.isoformat()}


def bootstrap_mean(values: np.ndarray, when: pd.Series, draws: int = 2000, seed: int = 3) -> tuple[float | None, float | None]:
    """Intervalle à 90 % du résultat moyen, par rééchantillonnage de semaines entières : des trades proches se ressemblent."""
    if len(values) < 10:
        return None, None
    weeks = pd.factorize(pd.Series(when).dt.tz_localize(None).dt.to_period("W"))[0]
    if weeks.max() < 3:
        return None, None
    total, count = np.bincount(weeks, weights=values), np.bincount(weeks)
    picks = np.random.default_rng(seed).integers(0, len(total), (draws, len(total)))
    means = total[picks].sum(1) / count[picks].sum(1)
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))
