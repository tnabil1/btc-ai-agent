"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { createContext, type ReactNode, useContext } from "react";
import { fmt, useApi } from "@/lib/api";
import type { Status } from "@/lib/types";

const PAGES = [["/", "Dashboard"], ["/signaux", "Signaux"], ["/technique", "Analyse technique"], ["/multi-timeframe", "Multi-timeframe"], ["/ia", "Intelligence artificielle"], ["/moments", "Moments qui se répètent"], ["/backtest", "Backtesting"],
  ["/historique", "Historique des signaux"], ["/modeles", "Performance des modèles"], ["/configuration", "Configuration"]] as const;
const Context = createContext<{ status: Status | null; error: string | null }>({ status: null, error: null });
export const useStatus = () => useContext(Context);

export function Shell({ children }: { children: ReactNode }) {
  const path = usePathname(), { data: status, error } = useApi<Status>("status", 5000);
  const link = error ? ["bad", "Agent injoignable"] : !status ? ["", "Connexion"] : !status.engine.reachable ? ["bad", "Data Engine injoignable"] : status.engine.state === "healthy" ? ["good", "Data Engine connecté"] : ["warn", `Data Engine : ${{ warning: "avertissement", degraded: "dégradé", down: "arrêté" }[status.engine.state] ?? status.engine.state}`];
  return <Context.Provider value={{ status, error }}><div className="shell">
    <nav aria-label="Pages"><strong>BTC AI Intelligence</strong>{PAGES.map(([href, title]) => <Link key={href} href={href} aria-current={path === href ? "page" : undefined}>{title}</Link>)}</nav>
    <div className="content"><div className="topbar"><span className="price">{status?.price ? `${fmt.price(status.price.price)} $` : "Prix indisponible"}{status?.price?.stale && <small> périmé</small>}</span>
      <span className={`state ${link[0]}`}>{link[1]}</span><span className="state sim">Mode simulation, aucun ordre réel</span>{status?.training.state === "running" && <span className="state">Entraînement {fmt.share(status.training.progress ?? 0)}</span>}</div>
      <main>{children}</main><footer>Analyse statistique expérimentale. Aucune rentabilité n'est promise et rien ici n'est un conseil financier.</footer></div>
  </div></Context.Provider>;
}
