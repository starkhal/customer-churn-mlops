# customer-churn-mlops

TP MLOps – Prédiction du désabonnement des clients (*Customer Churn Prediction*) sur le dataset
**Telco Customer Churn**.

Workflow collaboratif en binôme :

- **Git / GitHub** : une branche par étudiant, Pull Requests et revues de code ;
- **Optuna** : optimisation des hyperparamètres (F1-score à maximiser) ;
- **MLflow** : suivi des expériences (un run parent par étude, un run enfant par trial)
  et registre du meilleur modèle.

| Étudiant | Modèle | Branche |
|---|---|---|
| A | Random Forest | `feat/optuna-random-forest` |
| B | Logistic Regression | `feat/optuna-logistic-regression` |

## Installation

```bash
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```
