# rte-balancing-forecast

Prévision du lendemain, au quart d'heure, des **prix aFRR** France (capacité et activation) avec le modèle de fondation
[**TS-ICL v2**](https://github.com/EDF-Lab/ts-icl) d'[EDF R&D](https://github.com/EDF-Lab)
([papier](https://arxiv.org/abs/2612.13610), [code](https://github.com/EDF-Lab/ts-icl), [poids](https://huggingface.co/taharnbl/TS-ICL)), utilisé sans entraînement, à partir des données publiques RTE.

```mermaid
flowchart TB
    subgraph CAPA["Capacité"]
        direction LR
        C["Cible : prix de capacité aFRR"]
        CC["Covariables<br/>• spot<br/>• éolien, solaire<br/>• conso prévue et réalisée<br/>• besoin RTE<br/>• heure, jour"]
    end
    subgraph ACT["Activation"]
        direction LR
        A["Cible : prix d'activation aFRR"]
        AC["Covariables<br/>• spot<br/>• éolien, solaire<br/>• conso prévue et réalisée<br/>• besoin RTE<br/>• heure, jour<br/>• offres aFRR<br/>• prix de capacité<br/>• prix d'activation de l'autre sens<br/>• écart-type des prix 4 s"]
    end
    CAPA --> M["TS-ICL v2"]
    ACT --> M
    M --> Q["Prévision du jour J, quantiles"]
```

## Vocabulaire

- **aFRR** : réserve d'équilibrage automatique de RTE, activée en quelques minutes pour corriger l'écart entre production et consommation.
- **Prix de capacité** (€/MW/h) : payé pour tenir 1 MW disponible, fixé la veille par enchère. **Prix d'activation** (€/MWh) :
  prix de l'énergie réellement activée, publié toutes les 4 s.
- **Hausse / baisse** : produire plus / moins pour rééquilibrer le réseau ; chaque sens a ses propres prix.
- **PICASSO** : plateforme européenne d'échange d'énergie aFRR, à laquelle RTE est raccordé depuis le 02/04/2025 ; les données
  utilisées commencent là.

## Hypothèse de travail

**J** est le jour prévu, **J-1** la veille où l'on décide. À l'heure de décision, on prévoit le prix de **chaque quart d'heure
de J** (96 valeurs), sans entraîner de modèle : TS-ICL lit l'historique et en déduit la suite. On n'utilise **que ce qui est
publié à cette heure-là** :

```mermaid
timeline
    title Journée J-1 (la veille) : publications et décisions
    matin : conso prévue J-2 déjà publiée (faite l'avant-veille)
          : besoin RTE de J publié
    8 h : DÉCISION CAPACITÉ (prix seul)
    9 h : résultats de l'enchère de capacité de J
    13 h : spot de J
    17 h : prévisions éolien / solaire de J
    18 h : DÉCISION ACTIVATION (prix + covariables)
    minuit : début de J, 96 quarts d'heure prévus et évalués
```

| | Prix de capacité aFRR (€/MW/h) | Prix d'activation aFRR (€/MWh) |
|---|---|---|
| Décision | J-1 à **8 h**, avant l'enchère | J-1 à **18 h**, après spot et éolien/solaire |
| Entrées du modèle | **historique du prix seul** | prix + covariables (tableau ci-dessous) |
| Référence veille | prix du même 1/4 h en J-1 | même 1/4 h en J-2 (J-1 pas fini à 18 h) |

La veille est la référence naïve : demain = le dernier jour connu.
Le volume de capacité n'est pas prévu : il est toujours égal au besoin publié par RTE. Pour la capacité, les covariables
n'apportent rien ([pourquoi](#les-covariables-peuvent-elles-améliorer-le-modèle-)) et l'activation n'est pas utilisée.

## Entrées du modèle

Tout est ramené au pas natif du marché, le quart d'heure (UTC) :

| Source | Pas | Passage au 1/4 h |
|---|---|---|
| prix de capacité, besoin RTE, éolien/solaire J-1, conso réalisée | 15 min | tel quel ; prix de capacité ×4 (publié en €/MW par 1/4 h) |
| prix d'activation | 4 s | moyenne (vide sans activation) et écart-type |
| conso prévue J-2 | 30 min | répétée sur 2 quarts d'heure |
| spot (CSV horaire) | 1 h | répété sur 4 quarts d'heure |

TS-ICL lit au plus 8 192 points, soit 9 h de prix 4 s : d'où la moyenne par 1/4 h.

À la décision $t_0$, le modèle lit l'**historique** ($t_0$ − 21 j → $t_0$, soit $C$ = 2 048 quarts d'heure) et prévoit
l'**horizon** ($t_0$ → fin de J ; la fin de J-1 est prévue mais pas notée).

| | Capacité | Activation |
|---|---|---|
| Cible : historique connu, horizon à prévoir | prix de capacité, hausse ou baisse | prix d'activation, hausse ou baisse |
| Covariables futures : connues sur l'historique et l'horizon | aucune. Essayées, mais la prévision n'est pas meilleure : besoin RTE, conso prévue J-2, heure, jour | besoin RTE, conso prévue J-2, spot, éolien et solaire J-1, prix de capacité, heure, jour |
| Covariables passées : connues sur l'historique, vides sur l'horizon | aucune. Essayées, mais la prévision n'est pas meilleure : spot, éolien, solaire, conso réalisée, prix de capacité de l'autre sens | prix d'activation de l'autre sens, écart-type des prix 4 s, offres aFRR, conso réalisée |

### Ce que rend le modèle

$$\hat q_\tau(t) = Q_\tau\big(y_t \mid y_{\le t_0},\ x^{p}_{\le t_0},\ x^{f}_{\le t}\big)$$

- $t_0$ : heure de décision (J-1 à 8 h capacité, 18 h activation) ; $t$ : quart d'heure de l'horizon, seuls ceux de J sont notés.
- $y_t$ : prix réel (€/MW/h capacité, €/MWh activation) ; $y_{\le t_0}$ : les $C$ = 2 048 derniers prix connus (≈ 21 jours).
- $x^{p}$, $x^{f}$ : covariables passées (connues jusqu'à $t_0$) et futures (connues sur tout l'horizon), tableau ci-dessus ;
  aucune pour la capacité.
- $\tau$ : niveau de quantile. Le modèle en rend sept (0,05, 0,1, 0,25, 0,5, 0,75, 0,9, 0,95) ; mesures et export n'utilisent que 0,1, 0,5 et 0,9, les autres servent aux figures.
- $Q_\tau(\cdot \mid \cdot)$ : quantile d'ordre $\tau$ du prix sachant ce qui est connu ; $\hat q_\tau(t)$ : son estimation par TS-ICL,
  prix sous lequel le réel tombe avec la probabilité $\tau$ ($\hat q_{0,5}$ : médiane).

### Ce qu'on mesure

Sur les $N$ quarts d'heure notés (96 par jour, moins ceux sans prix réel), avec l'erreur $e_{t,\tau} = y_t - \hat q_\tau(t)$ :

$$\mathrm{MAE} = \frac{1}{N}\sum_t \lvert e_{t,0{,}5} \rvert \qquad \mathrm{Pinball} = \frac{1}{3N}\sum_t \sum_{\tau \in \lbrace 0{,}1;\ 0{,}5;\ 0{,}9 \rbrace} \max\big(\tau\, e_{t,\tau},\ (\tau - 1)\, e_{t,\tau}\big) \qquad \mathrm{Couverture} = \frac{1}{N}\sum_t \mathbb 1\big[\hat q_{0,1}(t) \le y_t \le \hat q_{0,9}(t)\big]$$

- **MAE** : écart moyen entre réel et médiane (unité du prix) ; ± 95 % : incertitude, d'après les écarts d'un jour à l'autre.
- **Pinball** : erreur des quantiles 10/50/90, asymétrique selon $\tau$ ; plus bas = mieux.
- **Couverture** : part des prix réels entre Q10 et Q90 ($\mathbb 1$ = 1 si vrai, 0 sinon) ; attendu 80 %.

## Résultats

Backtest sur 30 jours (25/10 → 23/11/2026), erreur moyenne (MAE) sur les quarts d'heure de J :

| Cible | Veille | Meilleur modèle appris | TS-ICL, prix seul | TS-ICL + covariables | Couverture | Couverture des prix 4 s |
|---|---|---|---|---|---|---|
| Capacité hausse (€/MW/h) | 11,4 | 9,2 (forêt) | **8,5** | 8,8 | 76 % | |
| Capacité baisse (€/MW/h) | 9,3 | 7,9 (boosting) | **7,8** | 7,8 | 78 % | |
| Activation hausse (€/MWh) | 86,7 | 56,4 (linéaire) | 60,7 | **53,4** | 80 % | 73 % |
| Activation baisse (€/MWh) | 96,0 | 60,2 (linéaire) | 65,0 | **58,6** | 79 % | 72 % |

En gras, la version de TS-ICL retenue, sur laquelle portent les couvertures. Celle des prix 4 s est plus basse : Q10 et Q90
sont prévus pour le prix moyen du 1/4 h.

Pinball (hausse / baisse) : capacité 2,80 / 2,60 €/MW/h ; activation 17,5 / 19,8 €/MWh.

![Backtest](assets/backtest.png)

Journée moyenne : pour chaque 1/4 h, moyenne sur les 30 jours de test, des prix réels comme des quantiles prévus
(`plot_profile` dans [forecast.py](forecast.py)).

- Sur toute l'année 2026 (23/01 → 11/12, 323 jours), capacité : 15,5 contre 17,4 €/MW/h pour la veille en hausse (−11 %),
  7,9 contre 9,4 en baisse (−16 %) ; l'erreur double l'été, saison des pics.
- TS-ICL bat la veille de 16 à 25 % sur la capacité et d'environ 30 % sur l'activation ; les covariables n'aident que l'activation (encore −10 à −12 %, soit −38 à −39 % au total).
- Le modèle place bien la forme de la journée mais **sous-estime les pics** (prix ≥ 20 €/MW/h, ~20 % des 1/4 h, 55 % de l'erreur).
- TS-ICL a la plus petite erreur sur les quatre cibles, mais l'écart avec le meilleur modèle appris (1 à 7 %) reste plus
  petit que l'incertitude sur 30 jours.
- Ses quantiles sont **bien calibrés** : la part des prix réels sous chaque quantile suit la diagonale.

### Les covariables peuvent-elles améliorer le modèle ?

Une covariable n'aide que si elle explique **l'erreur** du modèle $e_{t,0{,}5}$, pas seulement le prix.
Corrélations de Spearman (corrélation de rang) au 1/4 h :

![Corrélations](assets/correlations.png)

- **Avec le prix** : besoin RTE et solaire ≈ 0,4–0,5, mais ils suivent la forme de la journée, déjà captée par TS-ICL.
- **Avec l'erreur** : ≈ 0 pour besoin RTE, solaire, conso, heure et jour. Seuls l'éolien (+0,2 / +0,3) et le spot (−0,3 en baisse)
  du jour J restent liés, mais ils sont publiés après 8 h. L'erreur suit surtout le prix réel (0,7) : ce sont les pics.

### Modèles appris

TS-ICL n'est pas entraîné sur ces données. Pour savoir ce qu'il vaut, `learned.py` entraîne trois modèles classiques :
régression linéaire, gradient boosting et forêt aléatoire. Ils reçoivent les 21 derniers jours de prix et les covariables,
prévoient des quantiles, comme TS-ICL (`QUANTILES` dans `learned.py`), et sont notés sur les mêmes jours.

| | Capacité | Activation |
|---|---|---|
| Entraînement | 01/01/2026 → 24/10/2026 | 02/04/2025 → 24/10/2026 |
| Test | 25/10 → 23/11/2026 | 25/10 → 23/11/2026 |

| Modèle | Paramètres |
|---|---|
| Régression linéaire | `alpha=0.01` |
| Gradient boosting | `learning_rate=0.03`, `max_leaf_nodes=15`, `max_iter=300` |
| Forêt aléatoire | `n_estimators=200`, `min_samples_leaf=50`, `max_features=0.5` |

Paramètres choisis sur le mois qui précède le test. Résultats : [notebook 04](notebooks/04_modeles_appris.ipynb).

### Gain d'une offre

Gain d'une offre à la hausse au prix K : ce qui dépasse K sur chaque prix 4 s, en moyenne sur le 1/4 h (€/MW/h).
Trois façons de le prévoir avec TS-ICL :

- **déduit du prix** : de combien le prix moyen prévu dépasse K, multiplié par la part de temps activée le mois précédent (56 %) ;
- **gain direct** : TS-ICL prolonge l'historique du gain, avec une prévision par prix d'offre (cibles `gain_50`, `gain_100`, `gain_200`) ;
- **densité des prix 4 s** : TS-ICL prévoit 5 prix par 1/4 h, sous lesquels le prix 4 s passe 10, 30, 50, 70 et 90 % du temps
  (cibles `p4s_10` à `p4s_90`). Le gain s'en déduit pour n'importe quel K, ainsi que le temps passé au-dessus de l'offre.

Gain moyen sur les 30 jours de test, avec la RMSE au 1/4 h entre parenthèses :

| Offre K | Réel | Déduit du prix | Gain direct | Densité |
|---|---|---|---|---|
| 50 €/MWh | 100,2 | 81,0 (92,6) | 92,6 (90,0) | **97,3** (89,4) |
| 100 €/MWh | 74,2 | 56,2 (77,0) | 66,8 (74,4) | **70,0** (74,2) |
| 200 €/MWh | 29,3 | 18,0 (49,9) | 24,0 (47,8) | **26,3** (48,2) |

![Densité](assets/densite.png)

La densité donne le niveau le plus juste (90 à 97 % du gain réel, contre 61 à 81 % en passant par le prix). L'erreur au 1/4 h
baisse peu (3 à 4 %, du même ordre que l'incertitude sur 30 jours). Formules et journée moyenne : [notebook 05](notebooks/05_gain.ipynb).

**Choix des heures** : gain réel des 4 ou 8 heures de la journée au plus grand gain espéré, pour une offre à 100 €/MWh. Le maximum
suppose les prix connus d'avance ; le profil 21 j prend les meilleures heures des 21 derniers jours.

![Choix des heures](assets/heures.png)

Avec 4 heures par jour, TS-ICL gagne 93 ± 43 €/MW/jour de plus que le profil 21 j, à égalité avec la forêt aléatoire.
Avec 8 heures, le profil 21 j suffit.

## Export

`datas/prevision_tsicl_v2.csv`, complété à chaque lancement : pas de **30 min** (moyenne des deux quarts d'heure prévus),
`dateheure` = début de la demi-heure, heure de Paris.

Colonnes `AFRR-<CAP|ACT>-<UP|DOWN>[-Q10|-Q50|-Q90]` : sans suffixe le prix réel (activation : moyenne simple des prix 4 s, non
pondérée par les volumes), avec suffixe le quantile prévu (vide si absent).

| | Unité | Modèle | Période prévue (réel : 23/01 → 11/12/2026) |
|---|---|---|---|
| `CAP` capacité | €/MW/h | prix seul | 23/01 → 12/12/2026 |
| `ACT` activation | €/MWh | + covariables | 25/10 → 23/11/2026 (fin du spot) |

Moyenner deux quantiles élargit un peu l'intervalle Q10–Q90 ; la médiane n'est pas touchée.

## Utilisation

```bash
python -m venv .venv && source .venv/bin/activate    # Windows : .venv\Scripts\activate
pip install -e ".[notebooks]"                        # Python >= 3.12
cp .env.example .env                                 # identifiants de l'application RTE afrr-data
# données incluses dans datas/, sauf les prix 4 s : voir la release ci-dessous
python fetch_rte.py                                  # collecte (seuls les jours manquants)
python forecast.py --predict --target cap_up         # prévision du lendemain : up | down | cap_up | cap_down
```

### Reproduire les résultats

```bash
# tableau, et prévisions pour le notebook 04 : idem pour down, cap_up, cap_down
python forecast.py --target up --days 30 --end 2026-11-23 --save notebooks/tsicl_up.pkl
python forecast.py --target cap_up --days 323 --end 2026-12-11   # capacité sur l'année : idem pour cap_down
jupyter execute --inplace notebooks/04_modeles_appris.ipynb      # modèles appris
jupyter execute --inplace notebooks/05_gain.ipynb                # gain d'une offre, après le 04 ; calcule les prévisions qui manquent
python forecast.py --report                                      # figures, après le notebook 04
```

Pour garder les prévisions : `--save fichier.pkl`, ou `compare("up", save="fichier.pkl")` pour les modèles appris.
Capacité avec covariables : dernière cellule du [notebook 03](notebooks/03_capacite.ipynb).

### Fichiers à télécharger

Prix 4 s (188 Mo, à placer dans `datas/`) : [release `donnees-2026-12-14`](https://github.com/pxsh78/rte-balancing-forecast/releases/tag/donnees-2026-12-14),
fichier [`afrr_marginal_price.parquet`](https://github.com/pxsh78/rte-balancing-forecast/releases/download/donnees-2026-12-14/afrr_marginal_price.parquet).
Les poids de TS-ICL (~350 Mo) se téléchargent depuis Hugging Face au premier lancement.
Données utilisées : API RTE Balancing Energy (depuis 11/2023), Balancing Capacity, Generation Forecast, Consumption (depuis 06/2024), spot en CSV.

## Données (`datas/`)

| Fichier | Contenu | Source |
|---|---|---|
| `capacite_prix.parquet` | prix (et volume) retenus à l'enchère de capacité aFRR | API Balancing Capacity, `result_procured_reserves` |
| `capacite_volume.parquet` | volume de capacité que RTE achète (son besoin), en MW | API Balancing Capacity, `tso_need_for_procured_reserves` |
| `offres_afrr.parquet` | offres d'énergie aFRR : volume (MW) et prix moyen (€/MWh) proposés | API Balancing Capacity, `aggregatedoffers_afrr_energybids` |
| `afrr_marginal_price.parquet` | prix d'activation aFRR, pas de 4 s (release) | API Balancing Energy, `afrr_marginal_price` |
| `prevision_eolien_solaire.parquet` | prévisions éolien et solaire J-1 (MW) | API Generation Forecast, `forecasts` |
| `consommation.parquet` | consommation électrique France, réalisée et prévue J-2 (MW) | API Consumption, `short_term` |
| `spot_france.csv` | prix spot day-ahead, fixé la veille à la bourse EPEX (€/MWh) | CSV fourni |
| `prevision_tsicl_v2.csv` | export : réel et prévisions TS-ICL | `forecast.py` |

## Structure

```
fetch_rte.py     collecte RTE
forecast.py      grille 1/4 h, prévision, backtest, figures
learned.py       modèles appris (scikit-learn) comparés à TS-ICL : compare("up")
parameters.py    paramètres communs : chemins, fuseau, grille, PICASSO
notebooks/       01_donnees, 02_prevision, 03_capacite, 04_modeles_appris, 05_gain
assets/          figures du README
datas/           données (tableau ci-dessus)
models/          poids TS-ICL (non versionnés, téléchargés au premier lancement)
```
