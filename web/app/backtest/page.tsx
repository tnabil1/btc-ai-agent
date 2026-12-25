"use client";
import { type FormEvent, useState } from "react";
import { Check, Curve, Head, MetricFacts, Months, Notice, NumberField, Panel, Side, Table, tone } from "@/components/ui";
import { call, fmt } from "@/lib/api";
import type { Backtest } from "@/lib/types";

const START = { strategy: "ai", period: "all", start: "", end: "", capital: 10000, fee_pct: 0.05, slippage_pct: 0.02, risk_per_trade_pct: 0.5, max_sl_distance: 400, min_risk_reward: 2, min_expected_value_r: 0.05, min_model_agreement: 0.66,
  sl_multiplier: 1, risk_reward: 2, custom: false, allow_long: true, allow_short: true, include_funding: true };

export default function BacktestPage() {
  const [p, setP] = useState(START), [result, setResult] = useState<Backtest | null>(null), [capital, setCapital] = useState(10000), [error, setError] = useState<string | null>(null), [busy, setBusy] = useState(false);
  const set = <K extends keyof typeof START>(k: K) => (v: (typeof START)[K]) => setP((x) => ({ ...x, [k]: v }));
  const custom = p.strategy === "setups" && p.custom;
  async function submit(e: FormEvent) {
    e.preventDefault(); setBusy(true); setError(null);
    const { custom: _, start, end, sl_multiplier, risk_reward, ...rest } = p;
    try {
      setResult(await call<Backtest>("backtest", { method: "POST", body: JSON.stringify({ ...rest, start: start || null, end: end || null, ...(custom ? { sl_multiplier, risk_reward, min_risk_reward: 1 } : {}) }) })); setCapital(p.capital);
    } catch (x) { setError(x instanceof Error ? x.message : String(x)); } finally { setBusy(false); }
  }
  return <><Head title="Backtesting">Chaque prédiction utilisée vient d'un modèle qui n'avait pas vu la période. Le TP et le SL sont vérifiés minute par minute ; en cas de doute, le SL est retenu.</Head>
    <form className="panel wide" onSubmit={submit}><div className="fields">
      <div className="field"><label htmlFor="st">Stratégie</label><select id="st" value={p.strategy} onChange={(e) => set("strategy")(e.target.value)}><option value="ai">Agent IA</option><option value="setups">Figures seules, sans IA</option></select></div>
      <div className="field"><label htmlFor="pe">Données</label><select id="pe" value={p.period} onChange={(e) => set("period")(e.target.value)}><option value="all">Tout le hors échantillon</option><option value="test">Périodes de test</option><option value="holdout">Période finale</option></select></div>
      <div className="field"><label htmlFor="d1">Début</label><input id="d1" type="date" value={p.start} onChange={(e) => set("start")(e.target.value)} /></div><div className="field"><label htmlFor="d2">Fin</label><input id="d2" type="date" value={p.end} onChange={(e) => set("end")(e.target.value)} /></div>
      <NumberField label="Capital initial ($)" value={p.capital} onChange={set("capital")} min={1} max={1e9} step={1} /><NumberField label="Risque par trade (%)" value={p.risk_per_trade_pct} onChange={set("risk_per_trade_pct")} min={0.1} max={5} step={0.1} />
      <NumberField label="Frais par exécution (%)" value={p.fee_pct} onChange={set("fee_pct")} min={0} max={1} step={0.005} /><NumberField label="Slippage par exécution (%)" value={p.slippage_pct} onChange={set("slippage_pct")} min={0} max={1} step={0.005} />
      <NumberField label="SL maximal (unités)" value={p.max_sl_distance} onChange={set("max_sl_distance")} min={1} max={400} step={1} />{!custom && <NumberField label="Risk/Reward minimal" value={p.min_risk_reward} onChange={set("min_risk_reward")} min={1} max={5} step={0.1} />}
      {p.strategy === "ai" ? <><NumberField label="Espérance nette minimale (R)" value={p.min_expected_value_r} onChange={set("min_expected_value_r")} min={-1} max={2} step={0.01} /><NumberField label="Accord minimal des modèles" value={p.min_model_agreement} onChange={set("min_model_agreement")} min={0} max={1} step={0.01} /></>
        : custom && <><NumberField label="Multiplicateur du SL" value={p.sl_multiplier} onChange={set("sl_multiplier")} min={0.5} max={3} step={0.1} /><NumberField label="Risk/Reward imposé" value={p.risk_reward} onChange={set("risk_reward")} min={0.5} max={5} step={0.1} /></>}
    </div><div className="row"><Check label="LONG" value={p.allow_long} onChange={set("allow_long")} /><Check label="SHORT" value={p.allow_short} onChange={set("allow_short")} /><Check label="Inclure le funding" value={p.include_funding} onChange={set("include_funding")} />
      {p.strategy === "setups" && <Check label="Modifier SL et TP" value={p.custom} onChange={set("custom")} />}<button className="main" disabled={busy}>{busy ? "Calcul…" : "Lancer le backtest"}</button></div></form>
    {error && <Notice tone="bad">{error}</Notice>}
    {result && <><Panel wide title="Résultats" side={<span className="soft">modèle {result.version}</span>}><MetricFacts m={result.metrics} /><p className="soft">{result.note}</p></Panel>
      <Panel wide title="Courbe de capital"><Curve points={result.equity} base={capital} label="Capital, en dollars" /></Panel>
      {result.metrics.monthly && <Panel wide title="Performance mensuelle (%)"><Months data={result.metrics.monthly} /></Panel>}
      <Panel wide title="Derniers trades"><Table head={["Ouverture", "Sens", "#Entrée", "#Sortie", "Issue", "#Durée", "#Probabilité TP", "#Résultat", "#Gain"]} rows={result.trades.slice(0, 60).map((t) => [fmt.date(t.opened_at), <Side key="s" value={t.side} />, fmt.price(t.entry), fmt.price(t.exit), t.outcome, fmt.span(t.minutes), fmt.share(t.p_tp),
        <span key="r" className={tone(t.net_r)}>{fmt.r(t.net_r)}</span>, <span key="p" className={tone(t.pnl)}>{fmt.cash(t.pnl)}</span>])} /></Panel></>}
  </>;
}
