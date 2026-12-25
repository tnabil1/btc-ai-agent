# Méthode

## Du marché à la décision

1. À chaque clôture de 15 min, l'agent demande au Data Engine les sept timeframes, le prix, le calendrier et les actualités.
2. Il calcule les mêmes variables qu'à l'entraînement, avec le même code.
3. Il cherche une configuration technique et construit un plan (entrée, SL, TP).
4. Les modèles estiment la probabilité de chaque issue de **ce plan précis**.
5. Les filtres s'appliquent. Un seul échec donne NO TRADE.
6. La décision est enregistrée avec toutes ses données d'entrée, puis chaque prédiction est suivie jusqu'à son dénouement.

## Variables

Environ 300 colonnes, toutes relatives (ATR, pourcentages, rangs) pour rester comparables entre 2017 et aujourd'hui.

| Famille | Contenu |
|---|---|
| Techniques, sur 5m, 15m, 1h, 4h, 12h, 1d | RSI, MACD, EMA, Bollinger, VWAP, ATR, ADX, OBV, Stochastic RSI, volumes, position dans le range |
| 1 minute | Volatilité réalisée, déséquilibre acheteurs/vendeurs |
| Structure | Supports, résistances, Fibonacci, lignes de tendance, HH/HL/LH/LL |
| Figures | 9 figures par direction et 8 chandeliers contextualisés, en 15m et 1h |
| Dérivés | Variation de l'open interest, funding, ratios long/short, écart perpétuel/spot |
| Lentes | Fear and Greed, MVRV, dollar, taux à 2 ans |

Les niveaux macroéconomiques (CPI, NFP, PIB) sont affichés mais pas donnés aux modèles. Avec une centaine de publications en neuf ans, un modèle y reconnaîtrait des époques, pas des effets.

## Plan de trade

- **SL** : derrière le dernier creux (LONG) ou sommet (SHORT) confirmé, avec une marge de 0,25 ATR. Au moins 1 ATR et 0,5 % du prix, au plus 3 ATR.
- **Règle absolue** : au-delà de 400 unités, le plan est rejeté. Cette limite est une constante du code, pas un réglage.
- **TP** : juste avant le premier niveau situé entre 2 et 3 fois le risque, sinon 2 fois le risque.
- **Délai** : 12 h.

### Conséquence de la limite de 400 unités
Les frais et le slippage supposés coûtent 0,14 % du prix aller-retour. Plus le BTC monte, plus ils pèsent face à un stop plafonné :

| Prix du BTC | Coût aller-retour | Coût avec un SL de 400 |
|---|---|---|
| 45 000 | 63 | 0,16 R |
| 80 000 | 112 | 0,28 R |
| 120 000 | 168 | 0,42 R |

C'est le premier obstacle à la rentabilité. Des ordres limites moins chers le réduiraient, mais leur exécution n'est jamais garantie : l'agent ne les suppose pas.

## Étiquettes
Chaque occasion passée est rejouée sur les bougies d'une minute : TP, SL ou délai écoulé. Si TP et SL sont touchés dans la même minute, le SL est retenu. Si l'ouverture dépasse le SL, l'exécution se fait au pire prix. En cas de trou de données avant le dénouement, le cas est écarté.

## Modèles

| Famille | Modèles |
|---|---|
| Arbres | XGBoost, LightGBM, CatBoost, Random Forest |
| Réseaux, sur 64 bougies et les variables | LSTM, GRU, TCN, Transformer |
| Complémentaires | Direction à 4 h, volatilité à 4 h, durée probable (LightGBM) |

**Régimes** : haussier, baissier, latéral, haute ou basse volatilité, accumulation, distribution. Ce sont des règles vérifiables, donc sans pourcentage affiché.

**Calibration** : régression logistique sur une période de 6 mois que le modèle n'a pas vue. Un modèle sans information est ramené au taux de base.

## Validation

```
entraînement ............ | calibration 6 mois | test 6 mois |
                      entraînement ............ | calibration | test |      ...      | PÉRIODE FINALE 12 mois
```

- Une occasion n'entre dans l'entraînement que si son **dénouement** précède la frontière, avec un jour de marge.
- Jusqu'à trois modèles par direction sont choisis sur les périodes de test, d'après la qualité des probabilités.
- Le seuil d'espérance est choisi sur ces mêmes périodes.
- La période finale ne sert qu'à accepter ou refuser.

### Porte de déploiement
Toutes les conditions sont exigées :
1. Chaque direction a un modèle meilleur que le taux de base.
2. L'espérance nette en test est positive, borne basse d'un intervalle à 90 % comprise, sur au moins 100 trades.
3. Les probabilités restent meilleures que le taux de base sur la période finale.
4. Le résultat net est positif sur la période finale, avec au moins 20 trades.
5. L'écart moyen de calibration y est inférieur à 5 points.

Une nouvelle version doit aussi ne pas être moins bonne que celle en service, sur les mêmes occasions.

Relancer l'entraînement en modifiant les réglages jusqu'à ce que la porte s'ouvre reviendrait à utiliser la période finale pour choisir. Elle perdrait alors sa valeur.

## Surveillance
- **Performance** : après 100 prédictions dénouées en direct, publiées ou non, les signaux sont suspendus si les probabilités sont moins bonnes que le taux de base de plus de 2 %.
- **Données** : la répartition récente des variables rapides est comparée aux 12 mois précédents. Affichée pour information.

## Moments qui se répètent

Quatre chercheurs parcourent la courbe en boucle, heure par heure :

| Chercheur | Ce qu'il propose |
|---|---|
| Arbres de décision | Combinaisons de seuils sur les variables |
| Évolution génétique | Règles de 2 à 4 conditions qui se croisent et mutent |
| Formes de la courbe | Silhouettes de 24 à 168 h, quels que soient le prix et l'amplitude |
| Réseau de neurones | Situations semblables en prix, volume et flux acheteur sur 16 h |

Chaque hypothèse est jouée en LONG et en SHORT, avec trois objectifs : 1:2 en 12 h, 1:3 en 24 h, 1:5 en 72 h. Le stop vaut 1 ATR horaire, au moins 0,5 % du prix, jamais plus de 400 unités. Frais et slippage sont déduits.

La courbe est coupée en trois :
1. **Découverte, 60 %** : seule partie vue par les chercheurs. Le moment doit y être positif dans chacun des quatre quarts, avec au moins 60 occurrences séparées, réparties sur 40 semaines ou plus.
2. **Vérification, 25 %** : les 12 meilleurs y sont testés une seule fois, avec correction du nombre d'essais (Holm).
3. **Finale, 15 %** : le moment doit rester positif, sur au moins 10 occurrences.

À chaque tour, la même recherche est refaite sur des résultats décalés dans le temps. Son meilleur score montre ce que le hasard seul produit ; un vrai moment doit le dépasser.

Chaque nouvelle recherche divise par deux le seuil de confirmation. Les moments confirmés, ou à défaut les cinq meilleurs, sont suivis en direct sans publier de signal.

La partie finale recoupe des mois déjà consultés lors de l'entraînement des modèles. Le suivi en direct reste donc le seul test entièrement neuf.

## Actualités
Lexique financier et règles, en anglais comme les flux : sentiment, sujets, pertinence, doublons, contradictions. Le score n'entre pas dans les modèles, car l'historique des actualités commence au premier démarrage du Data Engine. Il faudra plusieurs mois pour mesurer son utilité. Les textes sont traités comme des données, jamais comme des consignes.

## Limites
- Les prix de référence sont ceux de Binance spot, alors qu'un SHORT se ferait sur le contrat perpétuel. Leur écart est faible mais varie.
- Le slippage est une hypothèse fixe, trop optimiste lors de mouvements violents.
- La pause autour des annonces n'est pas simulée dans le backtest.
- Le taux de funding appliqué est le dernier connu à l'entrée.
- Des tests répétés sur le même historique finissent par trouver des coïncidences. Seul le suivi en direct tranche.

## Déclics

Un déclic est un instant rare, reconnu par des modèles et non par des règles, après lequel le prix parcourt 5 fois la distance du SL en 24 h au plus, sans toucher le SL avant.

- **Ce que voient les modèles** : la courbe brute (prix, amplitude, volume, flux acheteur) des 60 dernières minutes, des 6 dernières heures et des 4 derniers jours, relue toutes les 5 minutes.
- **SL** : amplitude horaire moyenne, au moins 0,5 % du prix, plafonnée à 400 unités. Aucun instant n'est donc écarté à cause de la limite.
- **Modèles** : réseau à convolutions, réseau récurrent, arbres, et leur vote. Deux seuils : 1 instant sur 1 000 et 1 sur 200, soit 16 détecteurs avec les deux sens.
- **Pas de triche** : chaque semestre est lu par des modèles entraînés sur ce qui précède. Le seuil est fixé sur les 180 jours d'avant, avec 24 h d'écart pour qu'aucun résultat ne déborde.
- **Confirmation** : au moins 40 déclenchements sur 25 semaines, gain net supérieur à zéro et aux mêmes déclenchements déplacés dans le temps, correction pour 16 essais, puis dernière année encore positive. Le numéro de recherche est commun avec les moments : chaque essai durcit le suivant.
- **Limite** : le passé a déjà servi aux recherches précédentes. Seul le suivi en direct est entièrement neuf.

Les caractéristiques affichées décrivent ce que les déclics ont de particulier. Elles ne remplacent pas le modèle.
