# 🌸 Iris Cloud

Application de Machine Learning permettant de prédire l'espèce
d'une fleur Iris à partir de ses caractéristiques physiques.

## 🎯 Objectif du projet

Iris Cloud est un projet de Data Science qui utilise un modèle
de classification pour reconnaître trois espèces de fleurs :

- Iris Setosa
- Iris Versicolor
- Iris Virginica

L'utilisateur renseigne quatre mesures de la fleur et obtient
une prédiction accompagnée des probabilités associées.

## 📊 Dataset

Le projet utilise le célèbre jeu de données Iris de Scikit-learn.

Il contient :
- 150 observations.
- 4 variables explicatives.
- 3 espèces de fleurs.

Les quatre caractéristiques sont :

1. Longueur du sépale.
2. Largeur du sépale.
3. Longueur du pétale.
4. Largeur du pétale.

## 🤖 Modèle utilisé

Le modèle repose sur une régression logistique
(Logistic Regression).

Le pipeline comprend :

- StandardScaler : normalisation des données.
- LogisticRegression : classification des fleurs.

Les données sont séparées en deux parties :

- 80 % pour l'entraînement.
- 20 % pour le test.

La précision obtenue lors du premier entraînement est de 93,3 %.

## 🛠️ Technologies utilisées

- Python 3.13
- Poetry
- Pandas
- Scikit-learn
- Joblib
- Streamlit
- Altair
- Pytest

## 📁 Structure du projet

```text
iris-cloud/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── iris_model.joblib
├── notebooks/
├── reports/
├── src/
│   └── iris_cloud/
│       ├── __init__.py
│       ├── data.py
│       ├── train.py
│       └── predict.py
├── tests/
│   └── test_model.py
├── .streamlit/
│   └── config.toml
├── pyproject.toml
└── README.md