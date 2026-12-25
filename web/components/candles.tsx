"use client";
import { CandlestickSeries, createChart, createSeriesMarkers, LineSeries, type SeriesMarker, type UTCTimestamp } from "lightweight-charts";
import { useEffect, useRef } from "react";
import type { Technical } from "@/lib/types";

const LINES = [["ema20", "#6ea8fe"], ["ema50", "#d9a441"], ["ema200", "#a58be0"]] as const;

export function Candles({ data }: { data: Technical }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!box.current) return;
    const chart = createChart(box.current, {
      autoSize: true, layout: { background: { color: "transparent" }, textColor: "#93a0ae", fontFamily: "inherit" },
      grid: { vertLines: { visible: false }, horzLines: { color: "#222932" } }, rightPriceScale: { borderVisible: false }, timeScale: { borderVisible: false, timeVisible: data.timeframe !== "1d" },
    });
    const series = chart.addSeries(CandlestickSeries, { upColor: "#3fb68b", downColor: "#e5707a", wickUpColor: "#3fb68b", wickDownColor: "#e5707a", borderVisible: false });
    series.setData(data.candles.map((c) => ({ ...c, time: c.time as UTCTimestamp })));
    for (const [key, color] of LINES) {
      const line = chart.addSeries(LineSeries, { color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false });
      line.setData(data.candles.filter((c) => c[key] != null).map((c) => ({ time: c.time as UTCTimestamp, value: c[key] as number })));
    }
    for (const [key, title, color] of [["support", "Support", "#3fb68b"], ["resistance", "Résistance", "#e5707a"]] as const) {
      const price = data.levels[key];
      if (price != null) series.createPriceLine({ price, color, lineWidth: 1, lineStyle: 2, title, axisLabelVisible: true });
    }
    const seen = new Set<string>();
    const markers = data.patterns.filter((p) => p.direction !== "NEUTRE" && p.kind === "figure" && !seen.has(p.time + p.direction) && seen.add(p.time + p.direction)).map((p): SeriesMarker<UTCTimestamp> => ({
      time: (Date.parse(p.time) / 1000) as UTCTimestamp, position: p.direction === "LONG" ? "belowBar" : "aboveBar", shape: p.direction === "LONG" ? "arrowUp" : "arrowDown", color: p.direction === "LONG" ? "#3fb68b" : "#e5707a",
    }));
    createSeriesMarkers(series, markers.sort((a, b) => a.time - b.time));
    chart.timeScale().setVisibleLogicalRange({ from: data.candles.length - 130, to: data.candles.length + 4 });
    return () => chart.remove();
  }, [data]);
  return <><div ref={box} className="candles" role="img" aria-label={`Bougies ${data.timeframe} avec supports, résistances et figures`} />
    <p className="legend">{LINES.map(([k, c]) => <span key={k}><i style={{ background: c }} />{k.toUpperCase().replace("EMA", "EMA ")}</span>)}<span>Flèches : figures détectées</span></p></>;
}
