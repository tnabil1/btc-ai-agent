"""Agent central : rassemble les analyses, applique les filtres dans l'ordre et choisit LONG, SHORT ou NO TRADE.

NO TRADE est la réponse par défaut. Un signal n'est publié que si TOUS les filtres passent.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from btc_ai import features as fx
from btc_ai.config import SL_HARD_LIMIT, TradingConfig
from btc_ai.engine_client import step
from btc_ai.plans import HORIZON_MINUTES, build_plans, cost_r, expected_value
from btc_ai.regime import describe
from btc_ai.training import GEOMETRY, Bundle, direction_probability, ev_gross

NOTHING = "Aucune opportunité suffisamment fiable actuellement."
MAJOR_EVENTS = {"fomc", "cpi", "employment", "ppi", "pce", "gdp"}
TREND_COLUMNS = {"15m": "m15_reg_trend", "1h": "h1_reg_trend", "4h": "h4_reg_trend", "12h": "h12_reg_trend", "1d": "d1_reg_trend"}
STATES = {"healthy": "en bonne santé", "warning": "avertissements mineurs", "degraded": "dégradé", "down": "collecte arrêtée"}
MAX_PRICE_DRIFT = 0.25  # part de la distance du SL


def gate(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def global_gates(table: pd.DataFrame, status: dict, price: dict | None, events: list[dict], config: TradingConfig, now: datetime,
                 deployed: bool, suspended: str | None, busy: bool) -> list[dict]:
    row = table.iloc[-1]
    late = (pd.Timestamp(now) - row["available_at"]).total_seconds() / 60
    contiguous = int(row["bars_since_gap"]) if pd.notna(row["bars_since_gap"]) else 0
    window = pd.Timedelta(minutes=config.event_blackout_minutes)
    close = [e for e in events if e["category"] in MAJOR_EVENTS and abs(pd.Timestamp(e["scheduled_at"]) - pd.Timestamp(now)) <= window]
    fresh = price is not None and not price["selected"]["stale"]
    return [
        gate("Data Engine opérationnel", status.get("state") in ("healthy", "warning"), f"état : {STATES.get(status.get('state'), 'inconnu')}"),
        gate("Prix en direct", fresh, f"{price['selected']['price']:.2f} $" if fresh else "prix absent ou périmé"),
        gate("Données à jour", 0 <= late <= 10, f"dernière bougie de 15 min close il y a {late:.0f} min"),
        gate("Données continues", contiguous >= fx.MIN_CONTIGUOUS, f"{contiguous} bougies sans trou"),
        gate("Modèle validé hors échantillon", deployed, "version en service" if deployed else "aucune version n'a passé la porte de déploiement"),
        gate("Pas de dérive de performance", not suspended, suspended or "aucune dégradation constatée"),
        gate("Pas d'annonce économique majeure proche", not close, close[0]["title"] if close else f"rien à moins de {config.event_blackout_minutes} min"),
        gate("Pas de position simulée ouverte", not busy, "une seule position à la fois" if busy else "aucune"),
    ]


def predict(table: pd.DataFrame, plans: pd.DataFrame, bundle: Bundle, side: int) -> dict:
    last = len(table) - 1
    x = np.hstack([table[bundle.columns].iloc[[-1]].to_numpy("float32"), plans[GEOMETRY].iloc[[-1]].to_numpy("float32")])
    x[~np.isfinite(x)] = np.nan
    each = bundle.predict(side, x, fx.sequences(table, np.array([last])))
    mean = np.mean(list(each.values()), axis=0)[0]
    duration = bundle.auxiliary["duration"].get(side)
    return {"p_sl": float(mean[0]), "p_timeout": float(mean[1]), "p_tp": float(mean[2]),
            "models": {name: {"p_sl": float(p[0, 0]), "p_timeout": float(p[0, 1]), "p_tp": float(p[0, 2])} for name, p in each.items()},
            "base_tp": float(np.mean([bundle.calibrators[side][n].prior[2] for n in each])),
            "expected_minutes": float(np.clip(np.exp(duration.predict(x)[0]), 5, HORIZON_MINUTES)) if duration is not None else None}


def outlook(table: pd.DataFrame, bundle: Bundle) -> dict:
    """Vue générale à 4 h, indépendante de toute configuration."""
    x = table[bundle.columns].iloc[[-1]].to_numpy("float32")
    x[~np.isfinite(x)] = np.nan
    up = direction_probability(bundle, x)
    realized = float(table["m1_rv240"].iloc[-1]) / 100 * np.sqrt(240) * 100  # % sur les 4 dernières heures
    volatility = float(np.exp(bundle.auxiliary["volatility"].predict(x)[0]) * realized) if realized > 0 else None
    return {"horizon_minutes": 240, "p_up": up, "p_down": 1 - up, "expected_volatility_pct": volatility, "last_volatility_pct": realized}


def candidate(table: pd.DataFrame, side: int, bundle: Bundle | None, config: TradingConfig, equity: float, price: float | None) -> dict:
    row, name = table.iloc[-1], "LONG" if side > 0 else "SHORT"
    plans = build_plans(table.tail(1), side)
    plan = plans.iloc[-1]
    setups = fx.setup_names(row, side) if row["setup_long" if side > 0 else "setup_short"] else []
    concordant = [tf for tf, column in TREND_COLUMNS.items() if row[column] == side]
    opposite = [tf for tf, column in TREND_COLUMNS.items() if row[column] == -side]
    out = {"side": name, "setups": setups, "timeframes": concordant, "opposite_timeframes": opposite, "valid": False, "published": False, "models": {}}
    gates = [gate("Direction autorisée", config.allow_long if side > 0 else config.allow_short, "réglage utilisateur"),
             gate("Configuration technique identifiable", bool(setups), ", ".join(setups) or "aucune figure sur la dernière bougie")]
    structure_known = np.isfinite(plan["sl_distance"])
    if structure_known:
        out |= {k: float(plan[k]) for k in ("entry", "sl", "tp", "sl_distance", "tp_distance", "rr")}
    limit = min(config.max_sl_distance, SL_HARD_LIMIT)
    fits = bool(plan["valid"]) and plan["sl_distance"] <= limit
    gates.append(gate(f"Stop loss à {limit:.0f} unités au plus", fits,
                      f"{plan['sl_distance']:.0f} unités" + (f" ({plan['reason']})" if plan["reason"] else "") if structure_known else plan["reason"]))
    gates.append(gate(f"Risk/Reward d'au moins {config.min_risk_reward:g}", structure_known and plan["rr"] >= config.min_risk_reward - 1e-9,
                      f"{plan['rr']:.2f}" if structure_known else "indéterminé"))
    if price is not None and structure_known:
        moved = abs(price - plan["entry"])
        gates.append(gate("Prix encore proche de l'entrée", moved <= MAX_PRICE_DRIFT * plan["sl_distance"], f"écart de {moved:.0f} unités"))
    if bundle is not None and setups and fits:
        out |= predict(table, plans, bundle, side) | {"valid": True}
        cost = float(cost_r(plan["entry"], plan["sl_distance"], config.fee_pct, config.slippage_pct))
        ev = float(expected_value(out["p_tp"], out["p_sl"], out["p_timeout"], plan["rr"], bundle.timeout_r[side], cost))
        votes = [ev_gross(np.array([[m["p_sl"], m["p_timeout"], m["p_tp"]]]), np.array([plan["rr"]]), bundle.timeout_r[side])[0] - cost > 0
                 for m in out["models"].values()]
        threshold, agreement = max(config.min_expected_value_r, bundle.min_ev), float(np.mean(votes))
        out |= {"ev": ev, "cost_r": cost, "agreement": agreement, "risk_cash": equity * config.risk_per_trade_pct / 100}
        gates.append(gate("Espérance nette suffisante", ev >= threshold, f"{ev:+.3f} R, minimum {threshold:+.3f} R, frais inclus"))
        gates.append(gate("Accord entre les modèles", agreement >= config.min_model_agreement, f"{agreement * 100:.0f} % favorables, minimum {config.min_model_agreement * 100:.0f} %"))
    out["gates"] = gates
    return out


def explain(c: dict, row: pd.Series, news: dict | None) -> str:
    """Explication construite à partir des seules valeurs utilisées pour décider."""
    parts = [f"{c['side']} proposé après : {', '.join(c['setups'])}."]
    if c["timeframes"]:
        parts.append(f"Tendance de même sens en {', '.join(c['timeframes'])}.")
    if c["opposite_timeframes"]:
        parts.append(f"Tendance contraire en {', '.join(c['opposite_timeframes'])}.")
    parts.append(f"Le stop tient compte du dernier {'creux' if c['side'] == 'LONG' else 'sommet'}, de l'ATR et des frais : il est à {c['sl_distance']:.0f} unités "
                 f"({c['sl_distance'] / row['atr_14']:.1f} fois l'ATR 15 min).")
    parts.append(f"Sur des cas comparables, les modèles estiment {c['p_tp'] * 100:.0f} % de chances de toucher le TP avant le SL et sous 12 h, contre "
                 f"{c['base_tp'] * 100:.0f} % en moyenne. Espérance nette : {c['ev']:+.2f} R.")
    if news and news["count"]:
        parts.append(f"Actualités, pour information : ton {'positif' if news['sentiment'] > 0.1 else 'négatif' if news['sentiment'] < -0.1 else 'neutre'}"
                     + (f", contradictions sur {', '.join(x['topic'] for x in news['contradictions'][:3])}." if news["contradictions"] else "."))
    return " ".join(parts)


def decide(table: pd.DataFrame, bundle: Bundle | None, config: TradingConfig, status: dict, price: dict | None, events: list[dict],
           news: dict | None, now: datetime, deployed: bool, suspended: str | None, busy: bool, equity: float) -> dict:
    row = table.iloc[-1]
    gates = global_gates(table, status, price, events, config, now, deployed, suspended, busy)
    live = price["selected"]["price"] if price else None
    candidates = [candidate(table, side, bundle, config, equity, live) for side in (1, -1)]
    ready = [c for c in candidates if c["valid"] and all(g["passed"] for g in c["gates"])] if all(g["passed"] for g in gates) else []
    best = max(ready, key=lambda c: c["ev"], default=None)
    for c in candidates:
        c["explanation"] = explain(c, row, news) if c["valid"] else ""
    if best:
        best["published"] = True
    inputs = {k: row[k] for k in table.columns if k not in fx.SEQUENCE and k not in ("open_time", "available_at")}
    return {
        "created_at": pd.Timestamp(now).isoformat(), "candle_close": row["available_at"].isoformat(), "action": best["side"] if best else "NO TRADE",
        "message": best["explanation"] if best else NOTHING, "model_version": bundle.version if bundle else None, "model_deployed": deployed,
        "price": live, "gates": gates, "candidates": candidates, "outlook": outlook(table, bundle) if bundle else None,
        "regime": {tf: describe(row, c.removesuffix("trend")) if pd.notna(row[c]) else None for tf, c in TREND_COLUMNS.items()},
        "news": {k: news[k] for k in ("count", "sentiment", "topics")} if news else None, "config": config.model_dump(),
        "inputs": {k: None if pd.isna(v) else (v if isinstance(v, str) else float(v)) for k, v in inputs.items()}}


def multi_timeframe(details: dict) -> dict:
    """Lecture par échelle et divergences entre échelles. Aucune échelle ne garantit le sens d'une autre."""
    rows = []
    for tf in ("1m", "5m", "15m", "1h", "4h", "12h", "1d"):
        f, technical, regime = details[tf]
        last = f.iloc[-1]
        entry = {"timeframe": tf, "closed_at": (last["open_time"] + step(tf)).isoformat(), "close": last["close"]}
        if regime is not None:
            r, t, r0 = regime.iloc[-1], technical.iloc[-1], relative_last(f)
            entry |= {**describe(r), "trend_value": int(r["trend"]), "rsi": last["rsi_14"], "adx": last["adx_14"], "macd_hist_atr": r0["macd"],
                      "distance_ema50_atr": r0["ema50"], "structure": [name for name, key in (("HH", "higher_high"), ("HL", "higher_low"), ("LH", "lower_high"), ("LL", "lower_low")) if t[key]]}
        else:
            ema_fast, ema_slow = (f["close"].ewm(span=n, adjust=False).mean().iloc[-1] for n in (20, 50))
            value = 1 if last["close"] > ema_fast > ema_slow else -1 if last["close"] < ema_fast < ema_slow else 0
            entry |= {"trend": {1: "haussier", -1: "baissier", 0: "latéral"}[value], "trend_value": value}
        rows.append(entry)
    divergences = []
    for low, high in (("15m", "1h"), ("1h", "4h"), ("4h", "12h"), ("12h", "1d")):
        a, b = (next(r for r in rows if r["timeframe"] == tf) for tf in (low, high))
        if a["trend_value"] * b["trend_value"] < 0:
            divergences.append(f"{low} {a['trend']} contre {high} {b['trend']} : mouvement de court terme opposé à l'échelle supérieure.")
        elif (a.get("rsi") or 50) > 70 and (b.get("rsi") or 50) < 50 or (a.get("rsi") or 50) < 30 and (b.get("rsi") or 50) > 50:
            divergences.append(f"RSI {low} à {a['rsi']:.0f} et RSI {high} à {b['rsi']:.0f} : extrême local non confirmé.")
    return {"rows": rows, "divergences": divergences, "agreement": sum(r["trend_value"] for r in rows)}


def relative_last(f: pd.DataFrame) -> pd.Series:
    return fx.relative(f.tail(260)).iloc[-1]
