"use client";
import { useState } from "react";
import { Gates, Head, Load, MetricFacts, Notice, Panel, Reliability, Table, tone } from "@/components/ui";
import { call, fmt, useApi } from "@/lib/api";
import type { Models, Report } from "@/lib/types";

export default function ModelsPage() {
  const { data: m, error, reload } = useApi<Models>("models", 5000), [picked, setPicked] = useState<string | null>(null), [failure, setFailure] = useState<string | null>(null);
  const version = picked ?? m?.active ?? m?.versions[0]?.version ?? null, { data: r } = useApi<Report>(version ? `models/${version}` : null);
  const running = m?.training.state === "running";
  async function train() { setFailure(null); try { await call("train", { method: "POST" }); await reload(); } catch (e) { setFailure(e instanceof Error ? e.message : String(e)); } }
  if (!m) return <><Head title="Performance des modèles" /><Load error={error} what="modèles" /></>;
  const name = (k: string) => m.titles[k] ?? k;
  return <><Head title="Performance des modèles">Un modèle n'est mis en service que s'il bat le taux de base, gagne après frais en test et confirme sur une période finale jamais utilisée pour choisir.</Head>
    <Panel wide title="Entraînement" side={<button className="main" type="button" disabled={running} onClick={train}>{running ? "En cours…" : "Lancer un entraînement"}</button>}>
      {failure && <Notice tone="bad">{failure}</Notice>}{running && <progress value={m.training.progress ?? 0} max={1} aria-label="Progression" />}<p className={m.training.state === "failed" ? "down" : "soft"}>{m.training.message ?? "Aucun entraînement lancé."}</p></Panel>
    <Panel wide title="Versions"><Table empty="Aucune version." head={["Version", "État", "#Trades (final)", "#ROI (final)", "Décision", ""]} rows={m.versions.map((v) => [v.version, v.active ? <span key="a" className="up">En service</span> : <span key="b" className="soft">{v.deployable ? "Remplacée ou écartée" : "Refusée"}</span>, v.holdout.trades, fmt.pct(v.holdout.roi_pct), <span key="d" className="wrap">{v.decision}</span>,
      <button key="s" type="button" aria-pressed={v.version === version} onClick={() => setPicked(v.version)}>Voir</button>])} /></Panel>
    {r && <><Panel title={`Porte de déploiement, ${r.version}`}><Gates gates={r.checks} /></Panel>
      <Panel title="Calibration sur la période finale">{r.reliability.holdout ? <><Reliability curve={r.reliability.holdout.curve} /><p className="soft">Écart moyen : {fmt.n(r.reliability.holdout.error * 100, 1)} points.</p></> : <p className="soft">Indisponible.</p>}</Panel>
      <Panel wide title="Comparaison des modèles, hors échantillon" side={<span className="soft">période finale à partir du {fmt.day(r.holdout_start)}</span>}><Table head={["Direction", "Modèle", "#Gain en test", "#Gain, période finale", "#Périodes gagnées", "#Erreur de calibration", "Retenu"]} rows={r.comparison.map((c) => [c.side.toUpperCase(), name(c.model), <span key="t" className={tone(c.test.skill_pct)}>{fmt.n(c.test.skill_pct, 2, " %", true)}</span>,
        <span key="h" className={tone(c.holdout?.skill_pct)}>{fmt.n(c.holdout?.skill_pct, 2, " %", true)}</span>, `${c.folds_won} / ${c.folds}`, fmt.n(c.test.calibration_error * 100, 1, " pts"), c.selected ? "Oui" : ""])} /><p className="soft">Gain : réduction de la perte logarithmique par rapport à un modèle qui répond toujours le taux de base. Un gain positif ne suffit pas à être rentable.</p></Panel>
      <Panel title="Backtest, périodes de test"><MetricFacts m={r.backtest.test} /></Panel><Panel title="Backtest, période finale"><MetricFacts m={r.backtest.holdout} /></Panel>
      <Panel title="Référence : figures seules, période finale"><MetricFacts m={r.backtest.setups_only.holdout} /></Panel>
      <Panel title="Variables les plus utilisées">{Object.entries(r.importance).map(([s, list]) => <div key={s} style={{ marginBottom: 14 }}><p className="soft">{s.toUpperCase()}</p>{list.slice(0, 8).map((x) => <div className="meter" key={x.feature}><code title={x.feature}>{x.feature}</code><i style={{ width: `${(x.share / list[0].share) * 100}%` }} /><span>{fmt.share(x.share, 1)}</span></div>)}</div>)}<p className="soft">Une variable utilisée n'est pas une cause.</p></Panel></>}
    <Panel title="Vérification en direct"><p className="soft">{m.live.count} prédictions dénouées. Jugement à partir de {m.live.minimum}.</p><Table empty="Pas encore de résultat." head={["Version", "#Cas", "#TP annoncé", "#TP observé", "#Gain"]} rows={m.live.by_version.map((v) => [v.version, v.count, fmt.share(v.predicted_tp, 1), fmt.share(v.tp_rate, 1), fmt.n(v.skill_pct, 1, " %", true)])} /></Panel>
    <Panel title="Dérive des données">{m.drift?.suspended && <Notice tone="bad">{m.drift.suspended}</Notice>}<p className="soft">{m.drift?.shifted_pct == null ? "Pas encore mesurée." : `${fmt.pct(m.drift.shifted_pct, 0)} des variables ont une répartition récente nettement différente des 12 mois précédents.`}</p>{m.drift?.features.slice(0, 6).map((x) => <div className="meter" key={x.feature}><code>{x.feature}</code><i style={{ width: `${Math.min(100, x.psi * 100)}%` }} /><span>{fmt.n(x.psi, 2)}</span></div>)}</Panel>
  </>;
}
