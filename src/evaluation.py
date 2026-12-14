"""Fonctions communes d'évaluation : métriques et graphiques sauvegardés
comme artéfacts MLflow (courbe ROC et matrice de confusion)."""
import os
import tempfile

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre graphique : on enregistre des PNG
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"


def compute_metrics(y_true, y_pred, y_proba):
    """Les cinq métriques de comparaison demandées."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def save_plots(y_true, y_pred, y_proba, title, out_dir=None):
    """Crée la courbe ROC et la matrice de confusion en PNG.
    Renvoie la liste des chemins des fichiers créés."""
    out_dir = out_dir or tempfile.mkdtemp()
    roc_path = os.path.join(out_dir, "roc_curve.png")
    cm_path = os.path.join(out_dir, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_title(f"Courbe ROC - {title}")
    fig.tight_layout()
    fig.savefig(roc_path, dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["No churn", "Churn"], cmap="Blues", ax=ax)
    ax.set_title(f"Matrice de confusion - {title}")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=100)
    plt.close(fig)

    return [roc_path, cm_path]
