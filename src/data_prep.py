"""Préparation des données commune aux deux membres du binôme.

Toutes les règles de prétraitement et le découpage train / validation / test
sont définis ici, une seule fois, afin que l'optimisation du Random Forest et
celle de la Logistic Regression travaillent exactement sur les mêmes données.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "Churn"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "Telco-Customer-Churn.csv"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def load_data(path=DATA_PATH):
    """Charge le CSV et applique le nettoyage de base."""
    df = pd.read_csv(path)
    # TotalCharges est lu comme texte : 11 valeurs sont des chaînes vides.
    # Ce sont toutes des clients avec tenure = 0 (pas encore facturés) :
    # on remplace donc ces valeurs manquantes par 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    # SeniorCitizen est codé 0/1 mais c'est une variable catégorielle.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    # L'identifiant client n'apporte aucune information prédictive.
    df = df.drop(columns=["customerID"])
    # Encodage de la variable cible : Yes -> 1, No -> 0.
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def explore(df):
    """Petite analyse exploratoire affichée dans la console."""
    print("Dimensions :", df.shape)
    raw = pd.read_csv(DATA_PATH)
    blanks = pd.to_numeric(raw["TotalCharges"], errors="coerce").isna()
    print(f"\nValeurs manquantes dans le fichier brut : {blanks.sum()} (colonne TotalCharges, "
          f"tenure = {sorted(raw.loc[blanks, 'tenure'].unique())}) -> remplacées par 0")
    print("Valeurs manquantes après nettoyage :", int(df.isna().sum().sum()))
    print("\nRépartition de la cible Churn :")
    print(df[TARGET].value_counts(normalize=True).round(3))
    print("\nStatistiques des variables numériques :")
    print(df[NUMERIC_FEATURES].describe().round(2))


def split_data(df):
    """Découpage stratifié 60 % train / 20 % validation / 20 % test.

    - train      : entraînement des modèles pendant l'optimisation Optuna ;
    - validation : calcul du F1-score optimisé par Optuna ;
    - test       : jamais utilisé pendant l'optimisation, seulement pour
                   l'évaluation finale du meilleur modèle.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor():
    """Encodage one-hot des variables catégorielles et normalisation des
    variables numériques. Intégré dans un Pipeline scikit-learn, il est
    ajusté uniquement sur les données d'entraînement (pas de fuite)."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def get_datasets():
    """Point d'entrée utilisé par tous les scripts."""
    return split_data(load_data())


if __name__ == "__main__":
    data = load_data()
    explore(data)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(data)
    print(f"\nTrain : {len(X_train)}  Validation : {len(X_val)}  Test : {len(X_test)}")
