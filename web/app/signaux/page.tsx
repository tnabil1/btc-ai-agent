"use client";
import { CandidateCard, Gates, Head, Load, Panel, SignalCard } from "@/components/ui";
import { useStatus } from "@/components/shell";
import { useApi } from "@/lib/api";
import type { Decision, Models, Signal } from "@/lib/types";

export default function Signals() {
  const { status } = useStatus(), { data: d, error } = useApi<Decision>("decision", 10_000);
  const { data: s } = useApi<{ signals: Signal[] }>("signals?limit=10", 10_000), { data: m } = useApi<Models>("models");
  const open = s?.signals.filter((x) => x.status === "open") ?? [], closed = s?.signals.filter((x) => x.status !== "open") ?? [];
  if (!d) return <><Head title="Signaux LONG / SHORT" /><Load error={error} what="décision en cours" /></>;
  return <><Head title="Signaux LONG / SHORT">Un signal n'est publié que si toutes les conditions sont remplies. Une analyse a lieu à chaque clôture de bougie de 15 minutes.</Head>
    {open.map((x) => <div className="wide" key={x.id}><SignalCard s={x} live={status?.price?.price} /></div>)}
    {!open.length && <Panel wide><p className="verdict">{d.action}</p><p>{d.message}</p></Panel>}
    {d.candidates.map((c) => <CandidateCard key={c.side} c={c} titles={m?.titles} />)}
    <Panel title="Conditions générales" wide><Gates gates={d.gates} /></Panel>
    {closed.slice(0, 4).map((x) => <SignalCard key={x.id} s={x} />)}
  </>;
}
