"""Étudiant B - Optimisation de la Logistic Regression avec Optuna, suivi dans MLflow.

Organisation MLflow :
- un run parent « study_LogisticRegression » pour l'étude Optuna ;
- un run enfant (nested) « trial_<n> » par trial.
"""
from pathlib import Path

import mlflow
import mlflow.sklearn
import optuna
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data_prep import RANDOM_STATE, build_preprocessor, get_datasets
from evaluation import EXPERIMENT_NAME, TRACKING_URI, compute_metrics, save_plots

N_TRIALS = 30
STUDY_NAME = "study_LogisticRegression"
MODEL_NAME = "LogisticRegression"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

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

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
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

        # Enregistrement dans MLflow
        mlflow.set_tags({"model_type": MODEL_NAME, "trial_number": trial.number,
                         "student": "B"})
        mlflow.log_params({**params, "class_weight": str(params["class_weight"])})
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(
            model, name="model",
            signature=infer_signature(X_val, y_pred),
            input_example=X_val.head(3))
        for path in save_plots(y_val, y_pred, y_proba, f"LR trial {trial.number}"):
            mlflow.log_artifact(path, artifact_path="plots")

    # Évolution du F1-score au fil des trials, visible sur le run parent
    mlflow.log_metric("trial_f1_score", metriques["f1_score"], step=trial.number)
    return metriques["f1_score"]


def main():
    mlflow.set_tracking_uri(uri=TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=STUDY_NAME):
        mlflow.set_tags({"model_type": MODEL_NAME, "student": "B",
                         "optuna_study": STUDY_NAME})
        mlflow.log_params({"n_trials": N_TRIALS, "direction": "maximize",
                           "objective_metric": "f1_score", "sampler": "TPESampler(seed=42)"})

        study = optuna.create_study(
            study_name=STUDY_NAME, direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(objective, n_trials=N_TRIALS, n_jobs=1)

        # Résumé du meilleur trial sur le run parent
        mlflow.log_params({f"best_{k}": str(v) for k, v in study.best_params.items()})
        mlflow.log_metrics({"best_f1_score": study.best_value,
                            "best_trial_number": study.best_trial.number})
        RESULTS_DIR.mkdir(exist_ok=True)
        csv_path = RESULTS_DIR / "optuna_trials_logistic_regression.csv"
        study.trials_dataframe().to_csv(csv_path, index=False)
        mlflow.log_artifact(str(csv_path))

    print(f"Meilleur trial : {study.best_trial.number}  F1 = {study.best_value:.4f}")
    print("Meilleurs hyperparamètres :", study.best_params)


if __name__ == "__main__":
    main()
