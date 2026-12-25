"use client";
import { useState } from "react";
import { Candles } from "@/components/candles";
import { Facts, Head, Load, Panel, Side, Table, Tabs } from "@/components/ui";
import { fmt, useApi } from "@/lib/api";
import type { Technical } from "@/lib/types";

const NAMES: Record<string, string> = { rsi_14: "RSI 14", macd_hist: "MACD, histogramme", ema_20: "EMA 20", ema_50: "EMA 50", ema_200: "EMA 200", bb_upper: "Bollinger haute", bb_lower: "Bollinger basse", vwap_20: "VWAP 20",
  vwap_session: "VWAP du jour", atr_14: "ATR 14", adx_14: "ADX 14", stochrsi_k: "Stoch RSI %K", stochrsi_d: "Stoch RSI %D", obv: "OBV" };
const LEVELS: Record<string, string> = { resistance_2: "Résistance 2", resistance: "Résistance 1", support: "Support 1", support_2: "Support 2", down_line: "Ligne de tendance haute", up_line: "Ligne de tendance basse" };

export default function TechnicalPage() {
  const [tf, setTf] = useState<"5m" | "15m" | "1h" | "4h" | "12h" | "1d">("15m");
  const { data: d, error } = useApi<Technical>(`technical?timeframe=${tf}`, 30_000);
  return <><Head title="Analyse technique">Les figures sont confirmées par des bougies closes. Un chandelier isolé ne déclenche jamais d'analyse : il doit apparaître près d'un support ou d'une résistance.</Head>
    <Panel wide title="BTC/USDT" side={<Tabs label="Période" values={["5m", "15m", "1h", "4h", "12h", "1d"] as const} value={tf} onChange={setTf} />}>{d ? <Candles data={d} /> : <Load error={error} what="graphique" />}</Panel>
    {d && <><Panel title="Indicateurs"><Facts items={Object.entries(NAMES).map(([k, label]) => [label, fmt.n(d.indicators[k], k === "obv" ? 0 : 2)])} /></Panel>
      <Panel title="Niveaux et structure"><Facts items={Object.entries(LEVELS).map(([k, label]) => [label, fmt.price(d.levels[k])])} /><p>{d.structure.join(", ") || "Structure indéterminée"}</p>
        <h2 style={{ margin: "14px 0 8px" }}>Fibonacci de la dernière jambe</h2>{d.fibonacci.length ? <Facts items={d.fibonacci.map((x) => [fmt.n(x.ratio * 100, 1, " %"), fmt.price(x.price)])} /> : <p className="soft">Pas de jambe exploitable.</p>}</Panel>
      <Panel wide title="Figures et chandeliers des 60 dernières bougies"><Table empty="Aucune figure récente." head={["Figure", "Sens", "Type", "Bougie du", "#Il y a", "#Prix"]} rows={d.patterns.map((p) => [p.name, <Side key="s" value={p.direction} />, p.kind, fmt.date(p.time), `${p.age} bougies`, fmt.price(p.price)])} /></Panel></>}
  </>;
}
