# BTC AI Intelligence

Agent d'analyse et de prédiction BTC/USDT, **en simulation uniquement**. Il compare huit modèles, vérifie chaque résultat contre le hasard et refuse de publier un signal qu'il ne peut pas justifier.

Ses données de marché viennent exclusivement de l'API de [BTC Data Engine](https://github.com/tnabil1/btc-data-engine).

```mermaid
flowchart LR
  D[BTC Data Engine, port 8000] --> F[Variables multi-timeframe]
  F --> M[8 modèles et calibration]
  M --> P{Contrôles réussis ?}
  P -- non --> N[NO TRADE]
  P -- oui --> S[Signal simulé]
  N --> J[Journal et suivi en direct]
  S --> J
  J --> W[Interface web, port 3000]
```

**Technologies** : Python, PyTorch, XGBoost, LightGBM, CatBoost, scikit-learn, FastAPI, SQLite, Next.js, TypeScript, Docker.

## Résultats sur données réelles

Historique de 2017 à décembre 2026, frais et slippage compris. R = montant risqué par trade.

| Étude | Ampleur | Résultat |
|---|---|---|
| Prédiction TP / SL | 8 modèles, walk-forward, dernière année mise de côté | Meilleurs que le taux de base, mais non rentables après frais : **déploiement refusé** |
| Moments qui se répètent | 1,27 million d'hypothèses, 2 recherches | **0 confirmé** |
| Déclics avant un grand mouvement | 750 219 instants, 16 détecteurs | **0 confirmé** : 13 à 20 % de réussite contre 11 % d'habitude, insuffisant après frais |
| Volatilité à 4 h | LightGBM | Erreur réduite de **29 %** face à une méthode simple |
| Direction à 4 h | LightGBM | 52,4 %, proche du hasard |

**Conclusion** : avec ces données et ces coûts, aucun avantage directionnel exploitable n'est démontré. La volatilité se prédit nettement mieux que la direction.

### Comment les faux résultats sont évités

- Apprentissage toujours antérieur à la période testée, avec une marge pour qu'aucun dénouement ne déborde.
- Comparaison avec des résultats décalés dans le temps, qui montrent ce que le hasard seul produit.
- Correction du nombre d'essais (Holm), et seuil divisé par deux à chaque nouvelle recherche.
- Tests automatiques sur des marchés fictifs : un signal caché doit être retrouvé, un marché aléatoire ne doit rien confirmer.

## Documentation

| Document | Contenu |
|---|---|
| [docs/METHODE.md](docs/METHODE.md) | Données, modèles, validation, décision, limites |
| [docs/EXPLOITATION.md](docs/EXPLOITATION.md) | Installation, commandes, dépannage |

## Démarrage

BTC Data Engine doit être démarré et ses jeux de données générés.

```bash
cp .env.example .env
docker compose run --rm --build tests
docker compose run --rm --build agent btc-ai check
docker compose run --rm agent btc-ai train
docker compose up -d --build
```

Interface : http://127.0.0.1:3000. API : http://127.0.0.1:8100/docs.

## Ce qu'il faut savoir

- **NO TRADE est la réponse normale.** Un signal exige que toutes les conditions soient remplies.
- **Il est possible qu'aucun modèle ne soit déployé.** Sur un marché très concurrentiel, ne pas trouver d'avantage après frais est un résultat courant. L'agent continue alors d'analyser et d'enregistrer ses prédictions, sans publier de signal.
- Aucune ligne de code n'envoie d'ordre à une plateforme.
- Rien ici n'est un conseil financier, et aucune rentabilité n'est promise.
