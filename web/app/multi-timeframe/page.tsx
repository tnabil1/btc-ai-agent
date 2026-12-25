"use client";
import { Head, Load, Panel, Table, trendTone } from "@/components/ui";
import { fmt, useApi } from "@/lib/api";
import type { MultiRow } from "@/lib/types";

export default function Multi() {
  const { data: d, error } = useApi<{ rows: MultiRow[]; divergences: string[] }>("multi-timeframe", 30_000);
  if (!d) return <><Head title="Analyse multi-timeframe" /><Load error={error} what="échelles de temps" /></>;
  const up = d.rows.filter((r) => r.trend_value > 0).length, down = d.rows.filter((r) => r.trend_value < 0).length;
  return <><Head title="Analyse multi-timeframe">Une tendance sur une échelle ne garantit rien sur une autre. Les désaccords sont signalés, pas moyennés.</Head>
    <Panel wide title="Sept échelles de temps" side={<span className="soft">{up} haussières, {down} baissières, {d.rows.length - up - down} latérales</span>}>
      <Table head={["Période", "Tendance", "Volatilité", "Phase", "Structure", "#RSI", "#ADX", "#MACD / ATR", "#Écart EMA 50 (ATR)", "Clôture"]} rows={d.rows.map((r) => [<b key="t">{r.timeframe}</b>, <span key="s" className={trendTone(r.trend)}>{r.trend}</span>,
        r.volatility ?? "n.d.", r.phase ?? "n.d.", r.structure?.join(" ") ?? "n.d.", fmt.n(r.rsi, 1), fmt.n(r.adx, 1), fmt.n(r.macd_hist_atr, 2, "", true), fmt.n(r.distance_ema50_atr, 2, "", true), fmt.date(r.closed_at)])} />
      <p className="legend">HH : sommet plus haut. HL : creux plus haut. LH : sommet plus bas. LL : creux plus bas.</p></Panel>
    <Panel wide title="Divergences entre échelles">{d.divergences.length ? <ul className="list">{d.divergences.map((x) => <li key={x}>{x}</li>)}</ul> : <p className="soft">Aucune divergence marquée actuellement.</p>}</Panel>
  </>;
}
