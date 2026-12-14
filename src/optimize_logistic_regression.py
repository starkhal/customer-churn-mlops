"""Étudiant B - Optimisation de la Logistic Regression avec Optuna (première version, sans MLflow).
"""
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data_prep import RANDOM_STATE, build_preprocessor, get_datasets
from evaluation import compute_metrics

N_TRIALS = 30
STUDY_NAME = "study_LogisticRegression"
MODEL_NAME = "LogisticRegression"

X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()


def objective(trial):
    # a. Hyperparamètres proposés par Optuna (intervalles imposés par le TP)
    params = {
        # C couvre 5 ordres de grandeur : échelle logarithmique
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "penalty": "l2",          # valeur unique imposée par le TP
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,         # valeur unique imposée par le TP
    }

    # b. Construction du modèle (prétraitement + Logistic Regression)
    model = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", LogisticRegression(**params, random_state=RANDOM_STATE)),
    ])
    # c. Entraînement sur l'ensemble Train
    model.fit(X_train, y_train)
    # d. Prédictions sur l'ensemble de validation
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    # e. Calcul des métriques
    metriques = compute_metrics(y_val, y_pred, y_proba)

    return metriques["f1_score"]


def main():
    study = optuna.create_study(
        study_name=STUDY_NAME, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_TRIALS, n_jobs=1)

    print(f"Meilleur trial : {study.best_trial.number}  F1 = {study.best_value:.4f}")
    print("Meilleurs hyperparamètres :", study.best_params)


if __name__ == "__main__":
    main()
