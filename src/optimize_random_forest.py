"""Étudiant A - Optimisation du Random Forest avec Optuna (première version, sans MLflow).
"""
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from data_prep import RANDOM_STATE, build_preprocessor, get_datasets
from evaluation import compute_metrics

N_TRIALS = 30
STUDY_NAME = "study_RandomForest"
MODEL_NAME = "RandomForest"

X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()


def objective(trial):
    # a. Hyperparamètres proposés par Optuna (intervalles imposés par le TP)
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }

    # b. Construction du modèle (prétraitement + Random Forest)
    model = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            **params, random_state=RANDOM_STATE, n_jobs=-1)),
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
