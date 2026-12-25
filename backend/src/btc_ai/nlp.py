"""Analyse des actualités par lexique financier et règles. Locale, gratuite, reproductible et explicable.

Le sentiment est un score de -1 à +1, pas une probabilité, et n'entre pas dans les modèles : l'historique des
actualités n'existe que depuis le démarrage du Data Engine, donc son apport ne peut pas encore être mesuré.
Le texte des articles est une donnée : rien de ce qu'il contient n'est exécuté ni suivi comme consigne.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime

LEXICON = {
    # Effet attendu sur BTC, de -3 à +3
    r"surg\w+|soar\w+|skyrocket\w*": 2.0, r"rall(y|ies|ied)|jump\w*|climb\w*|rebound\w*|recover\w*": 1.5, r"gain\w*|ris(e|es|ing)|rose": 1.0,
    r"record high|all-time high|new high": 2.0, r"bullish|optimis\w+": 1.8, r"approv\w+|greenlight\w*": 1.8, r"inflows?": 1.8,
    r"adopt\w*|accumulat\w+|embrac\w+": 1.4, r"partnership|integrat\w+|launch\w*": 0.6, r"upgrade[ds]?": 0.8, r"buy(s|ing)?|bought|purchas\w+": 0.9,
    r"strategic reserve": 2.0, r"rate cuts?|cuts? (interest )?rates|dovish|easing|stimulus": 2.0, r"pause[ds]? (rate )?hikes?": 1.2,
    r"cool(s|ing|ed)? inflation|inflation (cools|eases|slows|falls)": 1.8, r"ceasefire|peace deal|truce": 1.2,
    r"crash\w*|plung\w+|plummet\w*|collaps\w+|tumbl\w+": -2.2, r"drop\w*|fall(s|ing|en)?|fell|declin\w+|slid(e|es|ing)?|slump\w*|dip(s|ped)?": -1.2,
    r"bearish|pessimis\w+|fears?|panic": -1.6, r"sell-?off|liquidat\w+|capitulat\w+": -1.8, r"outflows?": -1.8, r"loss(es)?|losing": -1.0,
    r"hack(s|ed|er|ers|ing)?|exploit\w*|breach\w*|stolen|theft|drained": -2.2, r"scam\w*|fraud\w*|ponzi|launder\w+": -1.6,
    r"bankrupt\w*|insolven\w+|default(s|ed)?": -2.4, r"ban(s|ned|ning)?|crackdown|prohibit\w*": -2.0, r"lawsuit|sue[ds]?|charg(es|ed)|indict\w+|probe|investigat\w+": -1.4,
    r"reject\w*|den(y|ies|ied)|delay\w*": -1.4, r"sanction\w*": -1.0, r"rate hikes?|rais(es|ed|ing) (interest )?rates|hawkish|tighten\w+": -2.0,
    r"hot(ter)?(-than-expected)? inflation|inflation (jumps|rises|accelerates|surges)": -1.8, r"recession|stagflation|shutdown": -1.4,
    r"war|invasion|missile\w*|air ?strikes?|attack(s|ed)?|escalat\w+": -1.5, r"tariffs?": -0.8, r"warn(s|ed|ing)?|risk(s|y)?": -0.6,
}
NEGATION = re.compile(r"\b(no|not|never|without|fails? to|failed to|unlikely|denies|isn't|won't|didn't|doesn't)\b(\W+\w+){0,3}\W*$")
TOPICS = {
    "cpi_inflation": r"\b(cpi|inflation|consumer prices?|pce)\b", "ppi": r"\b(ppi|producer prices?)\b",
    "fed_taux": r"\b(fomc|fed|federal reserve|interest rates?|rate (cut|hike)s?|powell|warsh|dot plot|treasury yields?)\b",
    "emploi": r"\b(nfp|payrolls?|unemployment|jobless|jobs report)\b", "dollar": r"\b(dxy|dollar index|u\.?s\.? dollar|greenback)\b",
    "pib": r"\b(gdp|recession|economic growth)\b", "regulation": r"\b(sec|cftc|regulat\w+|lawsuit|legislat\w+|congress|senate|mica|bans?|banned)\b",
    "etf": r"\b(etfs?|blackrock|ibit|fidelity|grayscale)\b", "geopolitique": r"\b(war|invasion|sanctions?|missiles?|ceasefire|iran|russia|ukraine|israel|taiwan|china|tariffs?)\b",
    "securite": r"\b(hack\w*|exploit\w*|breach|stolen|theft)\b", "bitcoin": r"\b(bitcoin|btc)\b",
}
TOPIC_TITLES = {"cpi_inflation": "Inflation (CPI, PCE)", "ppi": "PPI", "fed_taux": "Fed et taux", "emploi": "Emploi (NFP)", "dollar": "Dollar", "pib": "PIB",
                "regulation": "Réglementation", "etf": "ETF Bitcoin", "geopolitique": "Géopolitique", "securite": "Sécurité", "bitcoin": "Bitcoin"}
RELEVANCE = {"bitcoin": 0.6, "etf": 0.5, "fed_taux": 0.5, "cpi_inflation": 0.5, "emploi": 0.35, "ppi": 0.3, "dollar": 0.3, "pib": 0.25, "regulation": 0.3,
             "geopolitique": 0.25, "securite": 0.2}
OFFICIAL = {"fed_monetary", "fed_all", "sec"}
_TERMS = [(re.compile(rf"\b({p})\b"), w) for p, w in LEXICON.items()]
_TOPICS = {k: re.compile(p) for k, p in TOPICS.items()}


def sentiment(text: str) -> tuple[float, list[str]]:
    text, total, found = text.lower(), 0.0, []
    for pattern, weight in _TERMS:
        for match in list(pattern.finditer(text))[:3]:
            negated = bool(NEGATION.search(text[max(0, match.start() - 45):match.start()]))
            total += -0.6 * weight if negated else weight
            found.append(("non " if negated else "") + match.group(0))
    return max(-1.0, min(1.0, total / (abs(total) + 3))) if found else 0.0, found


def analyse(item: dict) -> dict:
    title, body = item.get("title") or "", (item.get("body") or "")[:3000]
    head, words = sentiment(title)
    tail, more = sentiment(body)
    # Le titre porte l'essentiel ; un article long accumule des mots sans rapport.
    score = head if not body else (0.7 * head + 0.3 * tail if words else 0.4 * tail)
    topics = [k for k, p in _TOPICS.items() if p.search(title.lower())]
    secondary = [k for k, p in _TOPICS.items() if k not in topics and p.search(body.lower())]
    relevance = min(1.0, sum(RELEVANCE[t] for t in topics) + 0.3 * sum(RELEVANCE[t] for t in secondary))
    importance = min(1.0, relevance * (0.5 + abs(score)) + (0.15 if item.get("source") in OFFICIAL and topics else 0))
    return {"id": item["id"], "title": title, "url": item["url"], "source": item["source"], "published_at": item.get("published_at"),
            "collected_at": item["collected_at"], "sentiment": round(score, 3), "relevance": round(relevance, 3), "importance": round(importance, 3),
            "topics": topics or secondary[:2], "terms": list(dict.fromkeys(words + more))[:8]}


def _similar(a: str, b: str) -> bool:
    x, y = (set(re.findall(r"[a-z0-9]{4,}", t.lower())) for t in (a, b))
    return bool(x and y) and len(x & y) / len(x | y) > 0.6


def digest(items: list[dict], now: datetime, half_life_hours: float = 12) -> dict:
    """Synthèse par sujet, avec les informations contradictoires explicitement signalées."""
    analysed: list[dict] = []
    for item in sorted((analyse(i) for i in items), key=lambda x: x["importance"], reverse=True):
        if not any(_similar(item["title"], other["title"]) for other in analysed[:80]):  # la même dépêche reprise par plusieurs sites
            analysed.append(item)
    groups: dict[str, list[tuple[float, dict]]] = defaultdict(list)
    weight_sum = score_sum = 0.0
    for item in analysed:
        hours = max(0.0, (now - datetime.fromisoformat(item["published_at"] or item["collected_at"])).total_seconds() / 3600)
        weight = item["relevance"] * 0.5 ** (hours / half_life_hours)
        weight_sum, score_sum = weight_sum + weight, score_sum + weight * item["sentiment"]
        for topic in item["topics"]:
            groups[topic].append((weight, item))
    topics, conflicts = [], []
    for name, members in groups.items():
        total = sum(w for w, _ in members)
        if total <= 0:
            continue
        up = [i for _, i in members if i["sentiment"] > 0.25]
        down = [i for _, i in members if i["sentiment"] < -0.25]
        topics.append({"topic": name, "title": TOPIC_TITLES[name], "count": len(members), "sentiment": round(sum(w * i["sentiment"] for w, i in members) / total, 3),
                       "contradictory": bool(up and down)})
        if up and down:
            best = [max(g, key=lambda i: i["importance"]) for g in (up, down)]
            conflicts.append({"topic": TOPIC_TITLES[name], "positive": best[0], "negative": best[1]})
    return {"count": len(analysed), "sentiment": round(score_sum / weight_sum, 3) if weight_sum else 0.0,
            "topics": sorted(topics, key=lambda t: -t["count"]), "contradictions": conflicts, "items": analysed[:60]}
