"use client";
import { useState } from "react";
import { Facts, Gates, Head, Load, Notice, NumberField, Panel, Side, Table, tone } from "@/components/ui";
import { call, fmt, useApi } from "@/lib/api";
import type { Declics, Moment, Moments, Zone } from "@/lib/types";

const ZONES: [Zone, string, string][] = [["discovery", "Découverte", ""], ["confirmation", "Vérification", "b"], ["final", "Finale", "c"]];

function Lines({ series, label, x0 }: { series: { cls: string; points: [number, number][] }[]; label: string; x0?: string }) {
  const all = series.flatMap((s) => s.points);
  if (all.length < 4) return <p className="soft">Pas assez de points.</p>;
  const W = 560, H = 210, R = 56, B = 20, xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x1 = Math.min(...xs), x2 = Math.max(...xs), pad = (Math.max(...ys) - Math.min(...ys) || 1) * 0.08, lo = Math.min(...ys) - pad, hi = Math.max(...ys) + pad;
  const x = (v: number) => ((v - x1) / (x2 - x1 || 1)) * (W - R), y = (v: number) => 4 + ((hi - v) / (hi - lo)) * (H - B - 4);
  return <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} style={{ width: "100%", height: "auto" }}>
    {[0.1, 0.5, 0.9].map((f) => { const v = lo + f * (hi - lo); return <g key={f}><line x1={0} x2={W - R} y1={y(v)} y2={y(v)} className="grid" /><text x={W - R + 6} y={y(v) + 4}>{fmt.n(v, 2)}</text></g>; })}
    {x0 && x1 < 0 && <><line x1={x(0)} x2={x(0)} y1={0} y2={H - B} className="base" /><text x={x(0)} y={H - 4} textAnchor="middle">{x0}</text></>}
    {series.map((s) => <path key={s.cls} className={`line ${s.cls}`} d={s.points.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`).join("")} />)}
    {x0 ? <><text x={0} y={H - 4}>{fmt.n(x1, 0)} h</text><text x={W - R} y={H - 4} textAnchor="end">+{fmt.n(x2, 0)} h</text></> : <text x={W - R} y={H - 4} textAnchor="end">tour {x2}</text>}
  </svg>;
}

function Card({ m, searchers }: { m: Moment; searchers: Record<string, string> }) {
  return <Panel wide title={`Moment ${m.id}`} side={<span className="row"><Side value={m.side} /><b className={m.status === "confirmé" ? "up" : "soft"}>{m.status === "confirmé" ? "Confirmé" : "Non confirmé"}</b></span>}>
    <h3>Il se produit quand toutes ces conditions sont réunies, à une heure pleine</h3><ul className="criteria">{m.criteria.map((c) => <li key={c}>{c}</li>)}</ul>
    <Facts items={[["Trouvé par", searchers[m.searcher] ?? m.searcher], ["Objectif", `1:${fmt.n(m.risk_reward, 0)} en ${m.hours} h au plus`], ...ZONES.map(([k, t]): [string, React.ReactNode, string] => [`${t}, ${m.periods[k].count} fois`, fmt.r(m.periods[k].mean_r), tone(m.periods[k].mean_r)])]} />
    <div className="split"><div><h3>Prix moyen autour du moment (%)</h3><Lines label="Trajectoire moyenne du prix avant et après le moment" x0="moment" series={ZONES.map(([k, , cls]) => ({ cls, points: m.paths[k].map((p): [number, number] => [p.hour, p.value]) }))} />
      <p className="legend">{ZONES.map(([k, t, cls]) => <span key={k}><i className={`k ${cls}`} />{t}</span>)}</p></div><div><h3>Vérifications</h3><Gates gates={m.checks} /></div></div>
    <details><summary>Résultat par année et dernières occurrences</summary><div className="split" style={{ marginTop: 12 }}><Table head={["Année", "#Fois", "#Moyenne", "#Total"]} rows={m.years.map((y) => [y.year, y.count, <span key="m" className={tone(y.mean_r)}>{fmt.r(y.mean_r)}</span>, fmt.r(y.total_r)])} />
      <Table head={["Date", "#Prix", "#Résultat"]} rows={m.occurrences.slice(0, 12).map((o) => [fmt.date(o.time), fmt.price(o.price), <span key="r" className={tone(o.net_r)}>{fmt.r(o.net_r)}</span>])} /></div></details>
  </Panel>;
}

function DeclicPanels({ d }: { d: Declics }) {
  const r = d.report;
  if (!r) return <Panel wide title="Déclics"><p className="soft">Aucune recherche de déclic. Elle se lance avec la commande : docker compose run --rm agent btc-ai declic</p></Panel>;
  const detailed = r.triggers.filter((t) => t.path.length).slice(0, 4);
  return <><Panel wide title={`Déclics, recherche ${r.run}`} side={<b className={r.confirmed ? "up" : "soft"}>{r.confirmed ? `${r.confirmed} confirmé(s)` : "Aucun confirmé"}</b>}>
    <p className="soft">Des modèles lisent la courbe brute toutes les 5 minutes et cherchent l&apos;instant suivi d&apos;un mouvement de {r.risk_reward} fois le SL en {r.hours} h, sans que le SL soit touché avant. Chaque période est lue par des modèles qui ne connaissent que le passé.</p>
    <Table head={["Déclic", "Modèle", "Seuil", "Sens", "#Fois", "#Réussis", "#D'habitude", "#Net moyen", "#Hasard", "#p", "#Dernière année"]} rows={r.triggers.map((t) => { const a = t.periods.test, b = t.periods.final; return [t.id, r.models[t.model], t.share, <Side key="s" value={t.side} />, a.count, a.count ? fmt.share(a.moves / a.count) : "n.d.", fmt.share(a.usual_moves), <span key="m" className={tone(a.mean_r)}>{fmt.r(a.mean_r)}</span>, fmt.r(a.baseline_r), fmt.n(t.p, 4), `${b.count} fois, ${fmt.r(b.mean_r)}`]; })} />
    <p className="soft">Pour être confirmé, le meilleur doit avoir p &lt; {fmt.n(r.alpha / r.tried, 5)}, car {r.tried} détecteurs sont essayés.</p></Panel>
    {!!d.watched.length && <Panel wide title="Déclics suivis en direct" side={<span className="soft">{d.present.length ? `Présents : ${d.present.join(", ")}` : "aucun présent"}{d.checked ? `, vérifié ${fmt.date(d.checked)}` : ""}</span>}>
      <Table head={["Déclic", "Sens", "Statut", "#Occurrences", "#En cours", "#Moyenne", "#Gagnants"]} rows={d.watched.map((w) => [w.id, <Side key="s" value={w.side} />, w.status, w.live?.count ?? 0, w.live?.open ?? 0, <span key="r" className={tone(w.live?.mean_r)}>{fmt.r(w.live?.mean_r)}</span>, fmt.share(w.live?.win_rate)])} />
      <p className="soft">Suivi en simulation. Aucun signal n&apos;est publié à partir d&apos;un déclic.</p></Panel>}
    {detailed.map((t) => <Panel wide key={t.id} title={`Déclic ${t.id}`} side={<span className="row"><Side value={t.side} /><b className={t.status === "confirmé" ? "up" : "soft"}>{t.status === "confirmé" ? "Confirmé" : "Non confirmé"}</b></span>}>
      <div className="split"><div><h3>Prix moyen autour du déclic (en SL)</h3><Lines label="Prix moyen avant et après le déclic" x0="déclic" series={[{ cls: "", points: t.path.map((p): [number, number] => [p.hour, p.value]) }]} /></div>
        <div><h3>Ce qui distingue ces instants</h3><ul className="criteria">{t.criteria.map((c) => <li key={c}>{c}</li>)}</ul><Gates gates={t.checks} /></div></div>
      <details><summary>Dernières occurrences</summary><Table head={["Date", "#Prix", "#SL (unités)", "#Résultat"]} rows={t.occurrences.slice(0, 12).map((o) => [fmt.date(o.time), fmt.price(o.price), fmt.n(o.stop, 0), <span key="r" className={tone(o.net_r)}>{fmt.r(o.net_r)}</span>])} /></details></Panel>)}</>;
}

export default function MomentsPage() {
  const { data: d, error, reload } = useApi<Moments>("moments", 5000), [minutes, setMinutes] = useState(30), [failure, setFailure] = useState<string | null>(null);
  async function act(path: string, body: object) { setFailure(null); try { await call(path, { method: "POST", body: JSON.stringify(body) }); await reload(); } catch (e) { setFailure(e instanceof Error ? e.message : String(e)); } }
  if (!d) return <><Head title="Moments qui se répètent" /><Load error={error} what="moments" /></>;
  const running = d.search.state === "running", last = d.reports[0], history = d.search.history ?? last?.history ?? [];
  return <><Head title="Moments qui se répètent">Quatre IA parcourent la courbe en boucle et proposent des moments. Chacun est ensuite vérifié une seule fois sur une partie de la courbe qu'elles n'ont pas vue.</Head>
    <Panel wide title="Recherche">{failure && <Notice tone="bad">{failure}</Notice>}
      <div className="row" style={{ alignItems: "end", marginBottom: 12 }}><NumberField label="Durée de la boucle (minutes)" value={minutes} onChange={setMinutes} min={5} max={720} step={5} />
        {running ? <button type="button" onClick={() => act("moments/stop", {})}>Arrêter et vérifier</button> : <button type="button" className="main" onClick={() => act("moments/search", { minutes })}>Lancer la recherche</button>}</div>
      {running && <progress value={d.search.progress ?? 0} max={1} aria-label="Progression" />}<p className={d.search.state === "failed" ? "down" : "soft"}>{d.search.message ?? "Aucune recherche lancée."}</p>
      <p className="soft">Chaque nouvelle recherche rend la confirmation plus exigeante : à force d'essayer, on finit toujours par trouver une coïncidence.</p></Panel>
    {history.length > 1 && <Panel title="Vrai marché contre hasard"><Lines label="Meilleur score à chaque tour" series={[{ cls: "", points: history.map((h): [number, number] => [h.round, h.real]) }, { cls: "b", points: history.map((h): [number, number] => [h.round, h.chance]) }]} />
      <p className="legend"><span><i className="k" />Meilleur score réel</span><span><i className="k b" />Sur résultats mélangés</span></p><p className="soft">Si les deux courbes se suivent, les moments trouvés ne valent pas mieux que le hasard.</p></Panel>}
    {last && <Panel title={`Recherche ${last.run}`}><Facts items={[["Tours", last.rounds], ["Hypothèses testées", fmt.n(last.hypotheses, 0)], ["Moments vérifiés", last.moments.length], ["Confirmés", last.confirmed, last.confirmed ? "up" : ""], ["Seuil de confirmation", `p < ${fmt.n(last.alpha, 4)}`], ["Durée", fmt.span(last.seconds / 60)]]} />
      <Table head={["Période", "Du", "Au", "#Heures où un SL de 400 suffit"]} rows={ZONES.map(([k, t]) => [t, fmt.day(last.zones[k][0]), fmt.day(last.zones[k][1]), fmt.share(last.tradable?.[k])])} /></Panel>}
    {!!d.watched.length && <Panel wide title="Suivi en direct" side={<span className="soft">{d.present.length ? `Présents maintenant : ${d.present.map((p) => p.id).join(", ")}` : "aucun présent actuellement"}</span>}>
      <Table head={["Moment", "Statut", "#Occurrences", "#En cours", "#Moyenne", "#Gagnants"]} rows={d.watched.map((w) => [w.id, w.status, w.live?.count ?? 0, w.live?.open ?? 0, <span key="r" className={tone(w.live?.mean_r)}>{fmt.r(w.live?.mean_r)}</span>, fmt.share(w.live?.win_rate)])} />
      <p className="soft">Le seul test vraiment neuf. Aucun signal n'est publié à partir d'un moment, même confirmé.</p></Panel>}
    <DeclicPanels d={d.declics} />
    {last && !last.moments.length && <Notice>Aucun moment n'était assez régulier pour mériter une vérification.</Notice>}
    {last?.moments.map((m) => <Card key={m.id} m={m} searchers={d.searchers} />)}
  </>;
}
