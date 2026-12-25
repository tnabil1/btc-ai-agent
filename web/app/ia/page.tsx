"use client";
import Link from "next/link";
import { CandidateCard, Facts, Head, Load, Notice, Panel, trendTone } from "@/components/ui";
import { fmt, useApi } from "@/lib/api";
import type { Decision, Fundamentals, Models, Report } from "@/lib/types";

export default function Intelligence() {
  const { data: d, error } = useApi<Decision>("decision", 10_000), { data: m } = useApi<Models>("models", 60_000), { data: f } = useApi<Fundamentals>("fundamentals", 120_000);
  const { data: r } = useApi<Report>(d?.model_version ? `models/${d.model_version}` : null);
  if (!d) return <><Head title="Intelligence artificielle" /><Load error={error} what="prédictions" /></>;
  const a = r?.auxiliary;
  return <><Head title="Intelligence artificielle">Probabilités calibrées sur des périodes que les modèles n'ont pas vues. Elles restent des estimations.</Head>
    {!d.model_version ? <Notice tone="warn">Aucun modèle entraîné. <Link href="/modeles">Lancer un entraînement</Link></Notice> : !d.model_deployed && <Notice tone="warn">Le modèle {d.model_version} est en observation : il n'a pas passé la validation, ses estimations ne servent à aucun signal.</Notice>}
    {d.outlook && <Panel title="Les 4 prochaines heures"><div className="outcomes"><div className="bar" aria-hidden><i className="tp" style={{ width: `${d.outlook.p_up * 100}%` }} /><i className="sl" style={{ width: `${d.outlook.p_down * 100}%` }} /></div><p><span className="up">Hausse {fmt.share(d.outlook.p_up, 1)}</span><span className="down">Baisse {fmt.share(d.outlook.p_down, 1)}</span></p></div>
      <Facts items={[["Volatilité attendue", fmt.pct(d.outlook.expected_volatility_pct, 2)], ["Volatilité récente", fmt.pct(d.outlook.last_volatility_pct, 2)]]} />
      {a?.direction && <p className="soft">Fiabilité mesurée hors échantillon : direction correcte {fmt.pct(a.direction.accuracy_pct)} du temps{a.direction.brier >= a.direction.base_brier && ", soit pas mieux que le taux de base. À ne pas utiliser seule"}.{a.volatility && ` Erreur sur la volatilité : ${fmt.n((1 - a.volatility.mae_log / a.volatility.naive_mae_log) * 100, 0)} % plus faible qu'une simple reconduction.`}</p>}</Panel>}
    <Panel title="Régime de marché"><Facts items={Object.entries(d.regime).map(([tf, x]) => [tf, x ? <span key={tf} className={trendTone(x.trend)}>{x.trend}<small className="soft"><br />{x.volatility}{x.phase !== "aucune" && `, ${x.phase}`}</small></span> : "n.d."])} /><p className="soft">Classement par règles, sans probabilité associée.</p></Panel>
    {d.candidates.map((c) => <CandidateCard key={c.side} c={c} titles={m?.titles} />)}
    <Panel title="Lecture des actualités" wide>{!f ? <Load error={null} /> : f.news ? <><Facts items={f.news.topics.map((t) => [`${t.title} (${t.count})`, `${fmt.n(t.sentiment, 2, "", true)}${t.contradictory ? ", contradictoire" : ""}`, t.sentiment > 0.1 ? "up" : t.sentiment < -0.1 ? "down" : ""])} />
      <p className="soft">Score de ton entre -1 et +1, pas une probabilité. Il est affiché pour information : l'historique des actualités est trop court pour mesurer son effet, donc il n'influence pas les modèles.</p></> : <p className="soft">Actualités indisponibles.</p>}</Panel>
  </>;
}
