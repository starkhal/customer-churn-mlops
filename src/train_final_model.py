"""Comparaison des deux études Optuna, évaluation finale du meilleur modèle
et enregistrement dans le MLflow Model Registry.

Règle de sélection : le modèle retenu est celui dont le meilleur trial a le
F1-score de VALIDATION le plus élevé. L'ensemble de test n'intervient pas dans
le choix : il sert uniquement à mesurer la performance finale.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data_prep import RANDOM_STATE, build_preprocessor, get_datasets
from evaluation import EXPERIMENT_NAME, TRACKING_URI, compute_metrics, save_plots

REGISTERED_MODEL_NAME = "telco-churn-best-model"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
STUDIES = {"RandomForest": "study_RandomForest",
           "LogisticRegression": "study_LogisticRegression"}
METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]


def best_trial_of(client, experiment_id, study_run_name):
    """Renvoie (run parent, meilleur run enfant) d'une étude Optuna."""
    parent = client.search_runs(
        [experiment_id], f"attributes.run_name = '{study_run_name}'",
        order_by=["attributes.start_time DESC"], max_results=1)[0]
    best = client.search_runs(
        [experiment_id], f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
        order_by=["metrics.f1_score DESC"], max_results=1)[0]
    return parent, best


def build_model(model_type, params):
    """Reconstruit le pipeline avec les hyperparamètres du meilleur trial."""
    p = {k: v for k, v in params.items()}
    if model_type == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
            min_samples_split=int(p["min_samples_split"]),
            min_samples_leaf=int(p["min_samples_leaf"]), max_features=p["max_features"],
            class_weight=None if p["class_weight"] == "None" else p["class_weight"],
            random_state=RANDOM_STATE, n_jobs=-1)
    else:
        clf = LogisticRegression(
            C=float(p["C"]), solver=p["solver"], penalty=p["penalty"],
            class_weight=None if p["class_weight"] == "None" else p["class_weight"],
            max_iter=int(p["max_iter"]), random_state=RANDOM_STATE)
    return Pipeline([("preprocessing", build_preprocessor()), ("classifier", clf)])


def f1_evolution_plot(client, parents, path):
    """Évolution du F1-score de validation au fil des trials des deux études."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for model_type, parent in parents.items():
        hist = sorted(client.get_metric_history(parent.info.run_id, "trial_f1_score"),
                      key=lambda m: m.step)
        steps = [m.step for m in hist]
        values = [m.value for m in hist]
        best_so_far = pd.Series(values).cummax()
        line, = ax.plot(steps, values, "o", alpha=0.5, label=f"{model_type} (trial)")
        ax.plot(steps, best_so_far, "-", color=line.get_color(),
                label=f"{model_type} (meilleur cumulé)")
    ax.set_xlabel("Numéro du trial")
    ax.set_ylabel("F1-score (validation)")
    ax.set_title("Évolution du F1-score au fil des trials Optuna")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    mlflow.set_tracking_uri(uri=TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()
    exp_id = client.get_experiment_by_name(EXPERIMENT_NAME).experiment_id
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Meilleur trial de chaque étudiant
    rows, parents, bests = [], {}, {}
    for model_type, study in STUDIES.items():
        parent, best = best_trial_of(client, exp_id, study)
        parents[model_type], bests[model_type] = parent, best
        rows.append({"modele": model_type, "etude": study,
                     "meilleur_trial": best.info.run_name,
                     **{m: round(best.data.metrics[m], 4) for m in METRICS},
                     "hyperparametres": json.dumps(best.data.params)})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS_DIR / "comparaison_validation.csv", index=False)
    print("Comparaison des meilleurs trials (ensemble de validation) :")
    print(comparison.drop(columns="hyperparametres").to_string(index=False))
    f1_evolution_plot(client, parents, RESULTS_DIR / "evolution_f1_trials.png")

    # 2. Sélection sur le F1-score de validation
    winner = max(bests, key=lambda k: bests[k].data.metrics["f1_score"])
    best_run = bests[winner]
    print(f"\nModèle retenu : {winner} ({best_run.info.run_name})")

    # 3. Réentraînement sur Train + Validation, évaluation sur Test
    X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])

    final_results = []
    with mlflow.start_run(run_name=f"final_model_{winner}") as run:
        mlflow.set_tags({"model_type": winner, "stage": "final_evaluation",
                         "selected_from_run": best_run.info.run_id})
        model = build_model(winner, best_run.data.params)
        model.fit(X_full, y_full)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, y_pred, y_proba)

        mlflow.log_params(best_run.data.params)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        for path in save_plots(y_test, y_pred, y_proba, f"{winner} final (test)",
                               out_dir=str(RESULTS_DIR)):
            mlflow.log_artifact(path, artifact_path="plots")
        mlflow.log_artifact(str(RESULTS_DIR / "comparaison_validation.csv"))
        mlflow.log_artifact(str(RESULTS_DIR / "evolution_f1_trials.png"))
        model_info = mlflow.sklearn.log_model(
            model, name="model",
            signature=infer_signature(X_test, y_pred), input_example=X_test.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"])

        # 4. Enregistrement dans le MLflow Model Registry
        registered = mlflow.register_model(model_uri=model_info.model_uri,
                                           name=REGISTERED_MODEL_NAME)
        final_results.append({"modele": winner, "run_id": run.info.run_id,
                              "model_uri": model_info.model_uri,
                              "registry": f"{REGISTERED_MODEL_NAME} v{registered.version}",
                              **{f"test_{k}": round(v, 4) for k, v in test_metrics.items()}})

    # Pour la comparaison, on évalue aussi l'autre modèle de la même façon
    # (à titre indicatif seulement : il n'est pas enregistré).
    for model_type, run_ in bests.items():
        if model_type == winner:
            continue
        other = build_model(model_type, run_.data.params).fit(X_full, y_full)
        m = compute_metrics(y_test, other.predict(X_test), other.predict_proba(X_test)[:, 1])
        final_results.append({"modele": model_type, "run_id": "-", "model_uri": "-",
                              "registry": "non enregistré",
                              **{f"test_{k}": round(v, 4) for k, v in m.items()}})

    final = pd.DataFrame(final_results)
    final.to_csv(RESULTS_DIR / "evaluation_test.csv", index=False)
    print("\nÉvaluation sur l'ensemble de test (modèles réentraînés sur Train + Validation) :")
    print(final.drop(columns=["run_id", "model_uri"]).to_string(index=False))
    print(f"\nModèle enregistré : {REGISTERED_MODEL_NAME} version {registered.version}")


if __name__ == "__main__":
    main()
