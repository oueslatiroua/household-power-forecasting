# Prévision de la consommation électrique d'un foyer

Projet de Machine Learning classique (scikit-learn) : prédire la consommation électrique active d'un foyer pour **l'heure suivante**, à partir des mesures de l'heure en cours et de l'historique récent.

**Auteures :** Lina Kochkach, Roua Oueslati
**Contexte :** projet universitaire, ISSAT Sousse (décembre 2026)

## Jeu de données

[Individual Household Electric Power Consumption (UCI)](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) : 2 075 259 mesures à la minute, d'une maison près de Paris, du 16 décembre 2006 au 26 novembre 2010.

Le fichier n'est pas inclus dans ce dépôt (trop volumineux). Téléchargez-le depuis le lien ci-dessus et placez `household_power_consumption.txt` dans le dossier `data/`.

## Démarche

1. **Exploration** : valeurs manquantes (1,25 %), statistiques, saisonnalité journalière et annuelle, corrélations.
2. **Prétraitement** : conversion du temps, agrégation horaire, interpolation temporelle des trous.
3. **Feature engineering** : `hour`, `dayofweek`, `month`, `is_weekend`, `lag_1`, `lag_24`, `roll_24`.
4. **Prévention des fuites de données** : cible décalée d'une heure, découpage train/test chronologique (80 % / 20 %), normalisation calculée sur le train uniquement.
5. **Modélisation** : régression linéaire, Random Forest, Gradient Boosting, SVR, comparés avec `TimeSeriesSplit` (5 plis).
6. **Réglage** : `GridSearchCV` (n_estimators, max_depth) avec validation chronologique.

## Résultats

| Modèle | RMSE en validation croisée (kW) |
|---|---|
| Régression linéaire | 0,611 |
| Random Forest | 0,557 |
| **Gradient Boosting** | **0,541** |
| SVR | 0,579 |

Performance finale du Gradient Boosting réglé sur le jeu de test :

| RMSE | MAE | R² |
|---|---|---|
| 0,460 kW | 0,323 kW | 0,600 |

Référence simple (prédire l'heure précédente) : RMSE de 0,790 kW, soit une réduction d'erreur d'environ **42 %**.

Limite principale : les pics de consommation rares et soudains sont sous-estimés.

## Structure du dépôt

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/                      # à remplir (non versionné)
├── notebooks/
│   └── household_power_forecasting.ipynb
└── report/
    └── Rapport_IA.pdf
```

## Installation et exécution

```bash
git clone https://github.com/<votre-utilisateur>/household-power-forecasting.git
cd household-power-forecasting
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/household_power_forecasting.ipynb
```

## Pistes d'amélioration

- Ajouter la météo et un calendrier de jours fériés.
- Tester d'autres retards (`lag_2`, `lag_168`).
- Élargir la grille d'hyperparamètres (taux d'apprentissage).
- Prédire plusieurs heures à l'avance.

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Jupyter.
