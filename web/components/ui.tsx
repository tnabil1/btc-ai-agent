"use client";
import { type ReactNode, useId, useState } from "react";
import { fmt } from "@/lib/api";
import type { Candidate, Gate, Metrics, Point, Signal } from "@/lib/types";

export function Panel({ title, side, children, wide }: { title?: string; side?: ReactNode; children: ReactNode; wide?: boolean }) {
  return <section className={wide ? "panel wide" : "panel"}>{title && <header><h2>{title}</h2>{side}</header>}{children}</section>;
}
export const Head = ({ title, children }: { title: string; children?: ReactNode }) => <div className="head"><h1>{title}</h1>{children && <p>{children}</p>}</div>;
export const Notice = ({ children, tone = "" }: { children: ReactNode; tone?: string }) => <p className={`notice ${tone}`} role={tone === "bad" ? "alert" : undefined}>{children}</p>;
export function Load({ error, what = "les données" }: { error: string | null; what?: string }) {
  return error ? <Notice tone="bad">{error}</Notice> : <p className="soft">Chargement : {what}…</p>;
}
export const tone = (v?: number | null) => (v == null || v === 0 ? "" : v > 0 ? "up" : "down");
export const trendTone = (t: string) => (t === "haussier" ? "up" : t === "baissier" ? "down" : "soft");
export const Side = ({ value }: { value: string }) => <span className={`side ${value === "LONG" ? "long" : value === "SHORT" ? "short" : "none"}`}>{value}</span>;

export function Facts({ items }: { items: [string, ReactNode, string?][] }) {
  return <dl className="facts">{items.map(([k, v, t]) => <div key={k}><dt>{k}</dt><dd className={t}>{v}</dd></div>)}</dl>;
}
export function Table({ head, rows, empty = "Aucune donnée." }: { head: string[]; rows: ReactNode[][]; empty?: string }) {
  if (!rows.length) return <p className="soft">{empty}</p>;
  const numeric = (h: string) => (h.startsWith("#") ? "num" : undefined);
  return <div className="scroll"><table><thead><tr>{head.map((h) => <th key={h} scope="col" className={numeric(h)}>{h.replace("#", "")}</th>)}</tr></thead>
    <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className={numeric(head[j])}>{c}</td>)}</tr>)}</tbody></table></div>;
}
export function Gates({ gates }: { gates: Gate[] }) {
  return <ul className="gates">{gates.map((g) => <li key={g.name} className={g.passed ? "ok" : "ko"}><span aria-label={g.passed ? "validé" : "non validé"}>{g.passed ? "✓" : "✕"}</span><div><b>{g.name}</b><small>{g.detail}</small></div></li>)}</ul>;
}

/** Barre des trois issues possibles d'un plan. */
export function Outcomes({ tp, sl, timeout }: { tp: number; sl: number; timeout: number }) {
  return <div className="outcomes"><div className="bar" aria-hidden><i className="tp" style={{ width: `${tp * 100}%` }} /><i className="to" style={{ width: `${timeout * 100}%` }} /><i className="sl" style={{ width: `${sl * 100}%` }} /></div>
    <p><span className="up">TP {fmt.share(tp)}</span><span className="soft">Ni l'un ni l'autre sous 12 h : {fmt.share(timeout)}</span><span className="down">SL {fmt.share(sl)}</span></p></div>;
}

export function SignalCard({ s, live }: { s: Signal; live?: number | null }) {
  const sign = s.direction === "LONG" ? 1 : -1;
  const running = s.status === "open" && live ? (sign * (live - s.entry)) / s.sl_distance : null;
  const result = s.status === "open" ? "En cours" : s.status === "unknown" ? "Résultat inconnu" : { tp: "TP touché", sl: "SL touché", timeout: "Délai écoulé" }[s.outcome ?? ""] ?? "Clos";
  return <article className="panel signal">
    <header><h2>{s.pair} <Side value={s.direction} /></h2><span className={tone(s.net_r)}>{result}{s.net_r != null && ` ${fmt.r(s.net_r)}`}{running != null && ` ${fmt.r(running)}`}</span></header>
    <Facts items={[["Prix d'entrée", fmt.price(s.entry)], ["Stop Loss", fmt.price(s.sl), "down"], ["Take Profit", fmt.price(s.tp), "up"], ["Distance SL", fmt.n(s.sl_distance, 0)], ["Distance TP", fmt.n(s.tp_distance, 0)],
      ["Risk/Reward", `1:${fmt.n(s.rr, 2)}`], ["Probabilité estimée de réussite", fmt.share(s.p_tp)], ["Taux moyen de référence", fmt.share(s.base_tp)], ["Espérance nette", fmt.r(s.ev), tone(s.ev)],
      ["Timeframes concordants", s.timeframes.join(", ") || "aucun"], ["Durée estimée", fmt.span(s.expected_minutes)], ["Ouvert le", fmt.date(s.opened_at)]]} />
    <p>{s.explanation}</p>
  </article>;
}

export function CandidateCard({ c, titles }: { c: Candidate; titles?: Record<string, string> }) {
  return <Panel title={`Hypothèse ${c.side}`} side={c.published ? <Side value={c.side} /> : <span className="soft">non publiée</span>}>
    {c.valid && c.p_tp != null && <><Outcomes tp={c.p_tp} sl={c.p_sl ?? 0} timeout={c.p_timeout ?? 0} />
      <Table head={["Modèle", "#TP", "#SL", "#Délai"]} rows={Object.entries(c.models).map(([k, m]) => [titles?.[k] ?? k, fmt.share(m.p_tp, 1), fmt.share(m.p_sl, 1), fmt.share(m.p_timeout, 1)])} /></>}
    <Gates gates={c.gates} />
  </Panel>;
}

export function MetricFacts({ m }: { m: Metrics }) {
  if (!m.trades) return <p className="soft">Aucun trade ne remplit ces critères sur la période.</p>;
  return <Facts items={[["Profit net", fmt.cash(m.net_profit), tone(m.net_profit)], ["ROI", fmt.pct(m.roi_pct), tone(m.roi_pct)], ["Win rate", fmt.pct(m.win_rate_pct)], ["Profit factor", fmt.n(m.profit_factor, 2)],
    ["Drawdown maximal", fmt.pct(m.max_drawdown_pct)], ["Sharpe", fmt.n(m.sharpe, 2)], ["Sortino", fmt.n(m.sortino, 2)], ["Trades", `${m.trades} (${m.longs ?? 0} L, ${m.shorts ?? 0} S)`],
    ["Gain moyen", fmt.cash(m.average_win), "up"], ["Perte moyenne", fmt.cash(m.average_loss), "down"], ["Résultat moyen", fmt.r(m.average_r), tone(m.average_r)],
    ["Intervalle à 90 %", m.average_r_low == null ? "trop peu de trades" : `${fmt.r(m.average_r_low)} à ${fmt.r(m.average_r_high)}`]]} />;
}

/** Courbe temporelle avec lecture au survol. */
export function Curve({ points, base, label }: { points: Point[]; base?: number; label: string }) {
  const [at, setAt] = useState<number | null>(null);
  if (points.length < 2) return <p className="soft">Pas assez de points pour tracer une courbe.</p>;
  const W = 900, H = 240, R = 70, B = 22, t = points.map((p) => Date.parse(p.time)), v = points.map((p) => p.value);
  let lo = Math.min(...v, base ?? Infinity), hi = Math.max(...v, base ?? -Infinity);
  const pad = (hi - lo || 1) * 0.06; lo -= pad; hi += pad;
  const x = (i: number) => ((t[i] - t[0]) / (t[t.length - 1] - t[0] || 1)) * (W - R), y = (k: number) => 6 + ((hi - k) / (hi - lo)) * (H - B - 6);
  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect(), px = ((e.clientX - box.left) / box.width) * W;
    let best = 0; for (let i = 1; i < t.length; i++) if (Math.abs(x(i) - px) < Math.abs(x(best) - px)) best = i;
    setAt(best);
  };
  return <figure className="curve"><figcaption>{at == null ? label : `${fmt.day(points[at].time)} : ${fmt.n(v[at], 0)} $`}</figcaption>
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} onPointerMove={move} onPointerLeave={() => setAt(null)}>
      {[0.1, 0.5, 0.9].map((f) => { const k = lo + f * (hi - lo); return <g key={f}><line x1={0} x2={W - R} y1={y(k)} y2={y(k)} className="grid" /><text x={W - R + 8} y={y(k) + 4}>{fmt.n(k, 0)}</text></g>; })}
      {base != null && <line x1={0} x2={W - R} y1={y(base)} y2={y(base)} className="base" />}
      <path d={v.map((k, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(k).toFixed(1)}`).join("")} className="line" />
      {at != null && <circle cx={x(at)} cy={y(v[at])} r={4.5} className="dot" />}
      <text x={0} y={H - 4}>{fmt.day(points[0].time)}</text><text x={W - R} y={H - 4} textAnchor="end">{fmt.day(points[points.length - 1].time)}</text>
    </svg></figure>;
}

/** Calibration : les points doivent suivre la diagonale. */
export function Reliability({ curve }: { curve: { predicted: number; observed: number; count: number }[] }) {
  const max = Math.max(0.1, ...curve.flatMap((p) => [p.predicted, p.observed])) * 1.1, S = 260, k = (v: number) => (v / max) * (S - 36);
  return <figure className="curve small"><figcaption>Probabilité annoncée (horizontal) et fréquence observée (vertical)</figcaption>
    <svg viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Courbe de calibration">
      <line x1={32} y1={S - 24} x2={32 + k(max)} y2={S - 24 - k(max)} className="base" /><line x1={32} x2={S} y1={S - 24} y2={S - 24} className="grid" /><line x1={32} x2={32} y1={0} y2={S - 24} className="grid" />
      {curve.map((p, i) => <circle key={i} cx={32 + k(p.predicted)} cy={S - 24 - k(p.observed)} r={5} className="dot"><title>{`annoncé ${fmt.share(p.predicted, 1)}, observé ${fmt.share(p.observed, 1)}, ${p.count} cas`}</title></circle>)}
      {[0.5, 1].map((f) => <g key={f}><text x={32 + k((max / 1.1) * f)} y={S - 8} textAnchor="middle">{fmt.share((max / 1.1) * f)}</text><text x={28} y={S - 20 - k((max / 1.1) * f)} textAnchor="end">{fmt.share((max / 1.1) * f)}</text></g>)}
    </svg></figure>;
}

export function Months({ data }: { data: { month: string; return_pct: number }[] }) {
  const years = [...new Set(data.map((d) => d.month.slice(0, 4)))], at = Object.fromEntries(data.map((d) => [d.month, d.return_pct]));
  const names = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Aoû", "Sep", "Oct", "Nov", "Déc"];
  return <Table head={["Année", ...names.map((m) => `#${m}`)]} rows={years.map((y) => [y, ...names.map((_, i) => { const v = at[`${y}-${String(i + 1).padStart(2, "0")}`]; return v == null ? "" : <span key={i} className={tone(v)}>{fmt.n(v, 1, "", true)}</span>; })])} />;
}
export function Tabs<T extends string>({ values, value, onChange, label }: { values: readonly T[]; value: T; onChange: (v: T) => void; label: string }) {
  return <div className="tabs" role="group" aria-label={label}>{values.map((v) => <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)}>{v}</button>)}</div>;
}
export function NumberField({ label, hint, value, onChange, min, max, step }: { label: string; hint?: string; value: number; onChange: (v: number) => void; min: number; max: number; step: number }) {
  const id = useId();
  return <div className="field"><label htmlFor={id}>{label}</label><input id={id} type="number" required value={Number.isNaN(value) ? "" : value} min={min} max={max} step={step} onChange={(e) => onChange(e.target.valueAsNumber)} />{hint && <small>{hint}</small>}</div>;
}
export const Check = ({ label, value, onChange }: { label: string; value: boolean; onChange: (v: boolean) => void }) => <label className="check"><input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} /> {label}</label>;
