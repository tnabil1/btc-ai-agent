"use client";
import { useCallback, useEffect, useRef, useState } from "react";

export async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const answer = await fetch(`/api/${path}`, { ...init, headers: { "content-type": "application/json" } });
  const body = await answer.json().catch(() => ({ detail: `Réponse illisible (HTTP ${answer.status})` }));
  if (!answer.ok) {
    const detail = body.detail;
    throw new Error(Array.isArray(detail) ? detail.map((d: { loc?: string[]; msg: string }) => `${d.loc?.at(-1) ?? ""} : ${d.msg}`).join(" ; ") : String(detail));
  }
  return body as T;
}

export function useApi<T>(path: string | null, every = 0) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const latest = useRef(path);
  const load = useCallback(async () => {
    if (!path) return;
    latest.current = path;
    try {
      const body = await call<T>(path);
      if (latest.current === path) { setData(body); setError(null); }
    } catch (e) {
      if (latest.current === path) setError(e instanceof Error ? e.message : String(e));
    }
  }, [path]);
  useEffect(() => {
    void load();
    if (!every) return;
    const timer = setInterval(() => { if (!document.hidden) void load(); }, every);
    return () => clearInterval(timer);
  }, [load, every]);
  return { data, error, reload: load };
}

const n = (v: number | null | undefined, digits: number, suffix = "", sign = false) =>
  v == null || !Number.isFinite(v) ? "n.d." : (sign && v > 0 ? "+" : "") + v.toLocaleString("fr-FR", { minimumFractionDigits: digits, maximumFractionDigits: digits }) + suffix;
export const fmt = {
  n, price: (v?: number | null) => n(v, 2), pct: (v?: number | null, d = 1) => n(v, d, " %"), share: (v?: number | null, d = 0) => n(v == null ? v : v * 100, d, " %"),
  r: (v?: number | null) => n(v, 2, " R", true), cash: (v?: number | null) => n(v, 0, " $", true),
  date: (v?: string | null) => (v ? new Date(v).toLocaleString("fr-FR", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }) : "n.d."),
  day: (v?: string | null) => (v ? new Date(v).toLocaleDateString("fr-FR", { day: "2-digit", month: "short", year: "numeric" }) : "n.d."),
  span: (m?: number | null) => (m == null ? "n.d." : m < 90 ? `${Math.round(m)} min` : `${n(m / 60, 1)} h`),
};
