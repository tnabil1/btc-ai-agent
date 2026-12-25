"use client";
import { type FormEvent, useEffect, useState } from "react";
import { Check, Facts, Head, Load, Notice, NumberField, Panel } from "@/components/ui";
import { useStatus } from "@/components/shell";
import { call, fmt, useApi } from "@/lib/api";
import type { Config } from "@/lib/types";

const FIELDS: [string, string, number, number, number, string?][] = [
  ["max_sl_distance", "Distance maximale du SL", 1, 400, 1, "Limite absolue : 400 unités de prix"], ["min_risk_reward", "Risk/Reward minimal", 1, 5, 0.1], ["min_expected_value_r", "Espérance nette minimale (R)", 0, 2, 0.01, "Le seuil validé du modèle s'applique s'il est plus élevé"],
  ["min_model_agreement", "Accord minimal des modèles", 0.5, 1, 0.01], ["capital", "Capital simulé ($)", 1, 1e9, 1], ["risk_per_trade_pct", "Risque par trade (%)", 0.1, 2, 0.1], ["fee_pct", "Frais par exécution (%)", 0, 1, 0.005], ["slippage_pct", "Slippage par exécution (%)", 0, 1, 0.005],
  ["event_blackout_minutes", "Pause autour des annonces majeures (min)", 0, 720, 5, "FOMC, CPI, PPI, emploi, PCE, PIB"]];

export default function ConfigurationPage() {
  const { status } = useStatus(), { data, error } = useApi<{ values: Config; engine_url: string; retrain_days: number; auto_retrain: boolean }>("config");
  const { data: probe, error: probeError } = useApi<{ ok: boolean; candles: Record<string, number>; first_open: string; datasets_missing: string[]; derivatives: string[]; fundamentals: string[] }>("engine");
  const [c, setC] = useState<Config | null>(null), [message, setMessage] = useState<{ text: string; bad: boolean } | null>(null);
  useEffect(() => { if (data) setC(data.values); }, [data]);
  async function save(e: FormEvent) { e.preventDefault(); try { await call("config", { method: "PUT", body: JSON.stringify(c) }); setMessage({ text: "Réglages enregistrés. Ils s'appliquent à la prochaine décision.", bad: false }); } catch (x) { setMessage({ text: x instanceof Error ? x.message : String(x), bad: true }); } }
  if (!c) return <><Head title="Configuration" /><Load error={error} what="réglages" /></>;
  return <><Head title="Configuration" />
    <form className="panel wide" onSubmit={save}><div className="fields">{FIELDS.map(([k, label, min, max, step, hint]) => <NumberField key={k} label={label} hint={hint} min={min} max={max} step={step} value={c[k] as number} onChange={(v) => setC({ ...c, [k]: v })} />)}</div>
      <div className="row"><Check label="Autoriser LONG" value={c.allow_long as boolean} onChange={(v) => setC({ ...c, allow_long: v })} /><Check label="Autoriser SHORT" value={c.allow_short as boolean} onChange={(v) => setC({ ...c, allow_short: v })} /><button className="main">Enregistrer</button></div>
      {message && <div style={{ marginTop: 14 }}><Notice tone={message.bad ? "bad" : ""}>{message.text}</Notice></div>}</form>
    <Panel title="BTC Data Engine"><Facts items={[["Adresse", data?.engine_url], ["État", { healthy: "En bonne santé", warning: "Avertissements", degraded: "Dégradé", down: "Arrêté", unreachable: "Injoignable" }[status?.engine.state ?? ""] ?? "n.d."], ["Historique depuis", fmt.day(probe?.first_open)], ["Métriques dérivées", probe?.derivatives.length], ["Séries fondamentales", probe?.fundamentals.length]]} />{probeError && <Notice tone="bad">{probeError}</Notice>}
      {probe && <Facts items={Object.entries(probe.candles).map(([k, v]) => [`Bougies ${k}`, fmt.n(v, 0)])} />}{!!probe?.datasets_missing.length && <Notice tone="warn">Jeux de données pas encore prêts : {probe.datasets_missing.join(", ")}</Notice>}{status?.engine.problems.map((x) => <Notice key={x} tone="warn">{x}</Notice>)}</Panel>
    <Panel title="Sécurité"><ul className="list"><li>Simulation uniquement : ce projet ne contient aucun code d'envoi d'ordre.</li><li>Aucun signal si le Data Engine est indisponible ou dégradé.</li><li>Réentraînement automatique : {data?.auto_retrain ? `tous les ${data.retrain_days} jours` : "désactivé"}. Une version moins bonne n'est jamais mise en service.</li></ul></Panel>
  </>;
}
