# customer-churn-mlops

Prédiction du désabonnement des clients (*Customer Churn Prediction*) sur le dataset
**Telco Customer Churn**, avec un workflow MLOps collaboratif : **Git/GitHub** pour le code,
**Optuna** pour l'optimisation des hyperparamètres et **MLflow** pour le suivi des expériences
et le registre de modèles.

| Étudiant | Modèle optimisé | Branche | Étude Optuna |
|---|---|---|---|
| A | Random Forest | `feat/optuna-random-forest` | `study_RandomForest` |
| B | Logistic Regression | `feat/optuna-logistic-regression` | `study_LogisticRegression` |

## Structure du dépôt

```
customer-churn-mlops/
├── data/Telco-Customer-Churn.csv        # dataset (7043 clients, 21 colonnes)
├── src/
│   ├── data_prep.py                      # prétraitement + découpage communs aux deux étudiants
│   ├── evaluation.py                     # métriques et graphiques (ROC, matrice de confusion)
│   ├── optimize_random_forest.py         # étudiant A : Optuna + MLflow
│   ├── optimize_logistic_regression.py   # étudiant B : Optuna + MLflow
│   └── train_final_model.py              # comparaison, évaluation finale, MLflow Registry
├── results/                              # CSV des études, comparaison, graphiques finaux
├── requirements.txt
└── README.md
```

## 1. Installation

Avec conda (comme dans l'énoncé) :

```bash
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

ou avec un environnement virtuel standard :

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate sous Linux/macOS)
pip install -r requirements.txt
```

> **Version de scikit-learn** : le TP impose `penalty="l2"` pour la Logistic Regression.
> Ce paramètre a été retiré dans les versions récentes de scikit-learn (refusé par la 1.10 testée),
> d'où la version **1.7.2**.

## 2. Configuration du serveur MLflow

Le serveur utilise une base **SQLite** (nécessaire pour le Model Registry) et un dossier local
pour les artéfacts. À lancer depuis la racine du dépôt, dans un terminal dédié. `--workers 1` évite,
sous Windows, des blocages d'accès concurrents à la base SQLite (requêtes en timeout) :

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000 --workers 1
```

Interface : <http://127.0.0.1:5000>. Les scripts s'y connectent avec :

```python
import mlflow
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")
```

Organisation des runs dans l'expérience `Telco_Customer_Churn_Optuna` :

- un **run parent** par étude Optuna (`study_RandomForest`, `study_LogisticRegression`) ;
  il contient le nombre de trials, les meilleurs hyperparamètres, `best_f1_score` et la métrique
  `trial_f1_score` (un point par trial, pour visualiser l'évolution) ;
- un **run enfant** (`nested=True`) par trial, nommé `trial_<n>`, avec :
  `mlflow.log_params` (hyperparamètres), `mlflow.log_metrics` (accuracy, precision, recall,
  f1_score, roc_auc), `mlflow.sklearn.log_model` (pipeline complet) et `mlflow.log_artifact`
  (courbe ROC et matrice de confusion dans `plots/`) ;
- un run `final_model_<modèle>` pour l'évaluation finale sur le test.

## 3. Préparation des données (commune aux deux étudiants)

`python src/data_prep.py` affiche l'analyse exploratoire. Règles appliquées dans `src/data_prep.py` :

- `TotalCharges` est lu comme texte : **11 valeurs vides**, toutes pour des clients avec
  `tenure = 0` (jamais facturés) → converties en nombre et remplacées par **0** ;
- `customerID` supprimé ; `SeniorCitizen` (0/1) traité comme catégoriel ;
- cible `Churn` encodée **Yes → 1, No → 0** (26,5 % de churn : classes déséquilibrées) ;
- découpage **stratifié 60 / 20 / 20** (`random_state=42`) : Train 4225, Validation 1409, Test 1409 ;
- dans un `Pipeline` scikit-learn : **One-Hot Encoding** des 16 variables catégorielles et
  **StandardScaler** sur `tenure`, `MonthlyCharges`, `TotalCharges`, ajustés sur le train uniquement.

Optuna maximise le **F1-score sur l'ensemble de validation**. Le test n'est utilisé qu'à la fin.

## 4. Lancer les optimisations (30 trials chacune)

```bash
cd src
python optimize_random_forest.py          # étudiant A
python optimize_logistic_regression.py    # étudiant B
```

Espaces de recherche (imposés par le TP) :

| Random Forest | Intervalle | | Logistic Regression | Intervalle |
|---|---|---|---|---|
| n_estimators | 50 – 300 | | C | 0,001 – 100 (échelle log) |
| max_depth | 3 – 20 | | solver | liblinear, lbfgs |
| min_samples_split | 2 – 20 | | penalty | l2 |
| min_samples_leaf | 1 – 10 | | class_weight | None, balanced |
| max_features | sqrt, log2 | | max_iter | 1000 |
| class_weight | None, balanced | | | |

Sampler : `TPESampler(seed=42)`, `direction="maximize"`, `n_jobs=1`.

## 5. Reproduire le meilleur modèle

```bash
cd src
python train_final_model.py
```

Ce script :

1. récupère dans MLflow le meilleur trial (F1 de validation) de chaque étude ;
2. retient le modèle dont le **F1-score de validation** est le plus élevé ;
3. le réentraîne avec ses meilleurs hyperparamètres sur **Train + Validation** ;
4. l'évalue sur le **Test** (jamais vu pendant l'optimisation) ;
5. l'enregistre dans le **MLflow Model Registry** sous le nom `telco-churn-best-model`
   avec `mlflow.register_model(model_uri=..., name="telco-churn-best-model")`.

Charger le modèle enregistré :

```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.sklearn.load_model("models:/telco-churn-best-model/1")
model.predict(df_clients)   # DataFrame brut, même format que le CSV (sans Churn ni customerID)
```

## 6. Résultats

### Meilleurs trials (ensemble de validation, 30 trials par étude)

| Modèle | Meilleur trial | Accuracy | Precision | Recall | **F1** | ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest | `trial_27` | 0.7630 | 0.5372 | 0.7727 | **0.6338** | 0.8355 |
| Logistic Regression | `trial_19` | 0.7509 | 0.5203 | 0.7888 | **0.6270** | 0.8354 |

Meilleurs hyperparamètres :

- **Random Forest** : `n_estimators=95`, `max_depth=8`, `min_samples_split=15`, `min_samples_leaf=2`,
  `max_features="sqrt"`, `class_weight="balanced"`
- **Logistic Regression** : `C≈0.0255`, `solver="liblinear"`, `penalty="l2"`, `class_weight="balanced"`, `max_iter=1000`

Dans les deux études, `class_weight="balanced"` est décisif : il compense le déséquilibre des classes
(26,5 % de churn) et fait nettement monter le recall, donc le F1.

### Évaluation finale (modèles réentraînés sur Train + Validation, évalués sur Test)

| Modèle | Accuracy | Precision | Recall | **F1** | ROC-AUC | Registry |
|---|---|---|---|---|---|---|
| **Random Forest** | 0.7551 | 0.5260 | 0.7834 | **0.6294** | 0.8416 | `telco-churn-best-model` v1 |
| Logistic Regression | 0.7445 | 0.5123 | 0.7807 | 0.6186 | 0.8396 | – |

### Choix du modèle

Le **Random Forest** est retenu et enregistré dans le MLflow Model Registry (`telco-churn-best-model`, version 1) :

- la sélection se fait sur la métrique principale du TP, le **F1-score de validation**, où il devance la
  Logistic Regression (0.6338 contre 0.6270). Le test n'a pas servi au choix ;
- l'évaluation sur le test, faite ensuite, confirme ce classement (F1 0.6294 contre 0.6186, ROC-AUC 0.8416 contre 0.8396) ;
- l'écart reste faible (≈ 0.01 de F1). La Logistic Regression reste une alternative crédible, plus simple et
  plus interprétable. Le Random Forest l'emporte néanmoins sur toutes les métriques sauf le recall de validation.

Les fichiers `results/comparaison_validation.csv`, `results/evaluation_test.csv` et
`results/evolution_f1_trials.png` sont produits par `train_final_model.py`.
