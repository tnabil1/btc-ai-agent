"use client";
import Link from "next/link";
import { Curve, Facts, Gates, Head, Load, Notice, Panel, Side, SignalCard, trendTone } from "@/components/ui";
import { useStatus } from "@/components/shell";
import { fmt, useApi } from "@/lib/api";
import type { Decision, Fundamentals, Metrics, Point, Signal } from "@/lib/types";

export default function Dashboard() {
  const { status } = useStatus();
  const { data: d, error } = useApi<Decision>("decision", 10_000);
  const { data: s } = useApi<{ signals: Signal[]; summary: (Metrics & { equity: Point[] }) | null }>("signals?limit=20", 15_000);
  const { data: f } = useApi<Fundamentals>("fundamentals", 120_000);
  const open = s?.signals.find((x) => x.status === "open");
  return <><Head title="Dashboard" />
    {status && !status.active_version && <Notice tone="warn">{status.latest_version ? "Aucun modèle n'a passé la validation hors échantillon : l'agent observe et enregistre ses prédictions, mais ne publie aucun signal." : "Aucun modèle entraîné."} <Link href="/modeles">Voir les modèles</Link></Notice>}
    {d?.stale && <Notice tone="bad">Analyse suspendue : {d.error}</Notice>}
    {!d ? <Panel title="Décision"><Load error={error} what="première analyse" /></Panel> : <Panel title="Décision actuelle" side={<span className="soft">bougie close le {fmt.date(d.candle_close)}</span>}>
      <p className={`verdict ${d.action === "LONG" ? "up" : d.action === "SHORT" ? "down" : ""}`}>{d.action}</p><p>{d.message}</p>
      {d.outlook && <Facts items={[["Hausse à 4 h", fmt.share(d.outlook.p_up, 1)], ["Baisse à 4 h", fmt.share(d.outlook.p_down, 1)], ["Volatilité attendue, 4 h", fmt.pct(d.outlook.expected_volatility_pct, 2)], ["Volatilité des 4 dernières h", fmt.pct(d.outlook.last_volatility_pct, 2)]]} />}
    </Panel>}
    {d && <Panel title="Conditions générales"><Gates gates={d.gates} /></Panel>}
    {open && <div className="wide"><SignalCard s={open} live={status?.price?.price} /></div>}
    {d && <Panel title="Régime de marché"><Facts items={Object.entries(d.regime).map(([tf, r]) => [tf, r ? <span key={tf} className={trendTone(r.trend)}>{r.trend}<small className="soft"><br />{r.volatility}{r.phase !== "aucune" && `, ${r.phase}`}</small></span> : "n.d."])} /></Panel>}
    <Panel title="Capital simulé" side={<Link href="/historique">Historique</Link>}><Facts items={[["Capital", `${fmt.n(status?.paper_equity, 0)} $`], ["Départ", `${fmt.n(status?.capital, 0)} $`], ["Signaux publiés", status?.signals ?? "n.d."], ["En cours", status?.open_signals ?? "n.d."]]} />
      {s?.summary?.equity && s.summary.equity.length > 1 && <Curve points={s.summary.equity} base={status?.capital} label="Capital simulé, en dollars" />}</Panel>
    <Panel title="Contexte fondamental">{f ? <Facts items={f.values.slice(0, 12).map((v) => [v.title, `${fmt.n(v.value, Math.abs(v.value) < 1000 ? 2 : 0)}${v.unit === "percent" ? " %" : ""}`])} /> : <Load error={null} />}</Panel>
    <Panel title="Actualités" side={f?.news && <span className="soft">ton moyen {fmt.n(f.news.sentiment, 2, "", true)} sur une échelle de -1 à +1</span>}>
      {f?.news?.contradictions.slice(0, 2).map((c) => <Notice key={c.topic} tone="warn">Informations contradictoires, {c.topic} : « {c.positive.title} » et « {c.negative.title} »</Notice>)}
      <ul className="list">{f?.news?.items.slice(0, 6).map((n) => <li key={n.id}><a href={n.url} target="_blank" rel="noreferrer noopener">{n.title}</a><small>{n.source}, {fmt.date(n.published_at ?? n.collected_at)}, sentiment {fmt.n(n.sentiment, 2, "", true)}</small></li>)}</ul></Panel>
    <Panel title="Prochaines annonces">{f?.events.length ? <ul className="list">{f.events.slice(0, 6).map((e) => <li key={e.title + e.scheduled_at}>{e.title}<small>{fmt.date(e.scheduled_at)}</small></li>)}</ul> : <p className="soft">Aucune annonce connue.</p>}</Panel>
    <Panel title="Derniers signaux">{s?.signals.length ? <ul className="list">{s.signals.slice(0, 5).map((x) => <li key={x.id}><Side value={x.direction} /> {fmt.price(x.entry)}<small>{fmt.date(x.opened_at)}, {x.net_r != null ? fmt.r(x.net_r) : "en cours"}</small></li>)}</ul> : <p className="soft">Aucun signal publié pour l'instant.</p>}</Panel>
  </>;
}
