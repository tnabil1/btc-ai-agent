"use client";
import { useState } from "react";
import { Curve, Gates, Head, Load, MetricFacts, Panel, Side, Table, Tabs, tone } from "@/components/ui";
import { fmt, useApi } from "@/lib/api";
import type { Decision, Metrics, Point, Signal } from "@/lib/types";

type Row = { id: number; candle_close: string; action: string; blocked_by: string[]; setups: Record<string, string[]>; model_version: string | null };
const OUTCOME: Record<string, string> = { tp: "TP", sl: "SL", timeout: "Délai" };

export default function History() {
  const [view, setView] = useState<"Signaux publiés" | "Prédictions suivies" | "Décisions">("Signaux publiés"), [chosen, setChosen] = useState<number | null>(null);
  const { data: s, error } = useApi<{ signals: Signal[]; summary: (Metrics & { equity: Point[] }) | null }>(view === "Décisions" ? null : `signals?published=${view === "Signaux publiés"}`, 30_000);
  const { data: rows } = useApi<Row[]>(view === "Décisions" ? "decisions?limit=100" : null, 30_000), { data: one } = useApi<Decision & { inputs: Record<string, number | null> }>(chosen ? `decisions/${chosen}` : null);
  return <><Head title="Historique des signaux">Chaque décision est conservée avec les données exactes utilisées. Les prédictions non publiées sont suivies elles aussi, pour vérifier les modèles sans complaisance.</Head>
    <div className="wide"><Tabs label="Vue" values={["Signaux publiés", "Prédictions suivies", "Décisions"] as const} value={view} onChange={(v) => { setView(v); setChosen(null); }} /></div>
    {view === "Signaux publiés" && s?.summary && <><Panel wide title="Bilan simulé"><MetricFacts m={s.summary} /></Panel><Panel wide title="Capital simulé"><Curve points={s.summary.equity} label="Capital simulé, en dollars" /></Panel></>}
    {view !== "Décisions" ? <Panel wide title={view}>{s ? <Table empty="Rien pour l'instant." head={["Date", "Sens", "#Entrée", "#SL", "#TP", "#R/R", "#Probabilité", "#Espérance", "Issue", "#Durée", "#Résultat", "Configuration"]} rows={s.signals.map((x) => [fmt.date(x.opened_at), <Side key="s" value={x.direction} />, fmt.price(x.entry), fmt.price(x.sl), fmt.price(x.tp), fmt.n(x.rr, 2),
      fmt.share(x.p_tp), fmt.r(x.ev), x.status === "open" ? "En cours" : OUTCOME[x.outcome ?? ""] ?? "Inconnue", fmt.span(x.minutes), <span key="r" className={tone(x.net_r)}>{fmt.r(x.net_r)}</span>, x.setups.join(", ")])} /> : <Load error={error} />}</Panel>
      : <Panel wide title="Décisions"><Table head={["Bougie", "Décision", "Configurations", "Conditions générales non remplies", ""]} rows={(rows ?? []).map((r) => [fmt.date(r.candle_close), <Side key="a" value={r.action} />, <span key="c" className="wrap">{Object.values(r.setups).flat().join(", ") || "aucune"}</span>, <span key="b" className="wrap">{r.blocked_by.join(", ") || "aucune"}</span>,
        <button key="o" type="button" onClick={() => setChosen(r.id)}>Détail</button>])} /></Panel>}
    {one && chosen && <Panel wide title={`Décision du ${fmt.date(one.candle_close)}`} side={<button type="button" onClick={() => setChosen(null)}>Fermer</button>}><Gates gates={[...one.gates, ...one.candidates.flatMap((c) => c.gates.map((g) => ({ ...g, name: `${c.side} : ${g.name}` })))]} />
      <details style={{ marginTop: 14 }}><summary>{Object.keys(one.inputs).length} données d'entrée</summary><Table head={["Variable", "#Valeur"]} rows={Object.entries(one.inputs).map(([k, v]) => [k, v == null ? "absente" : fmt.n(v, 4)])} /></details></Panel>}
  </>;
}
