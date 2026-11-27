"""Pipeline ML modulaire : prédiction du churn client (Churn_Modelling.csv)."""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["Surname", "Geography"]  # supprimées dans le notebook
ID_COLUMNS = ["RowNumber", "CustomerId"]  # identifiants, inutiles pour le modèle


def prepare_data(csv_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge le CSV et le prétraite comme dans le notebook.

    Etapes : lecture, encodage de Gender, suppression des colonnes inutiles,
    séparation features / cible, découpage train / test.

    Args:
        csv_path: chemin du fichier CSV.
        test_size: part des données réservée au test.
        random_state: graine pour obtenir toujours le même découpage.

    Returns:
        x_train, x_test, y_train, y_test
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=COLUMNS_TO_DROP)

    x = df.drop(columns=[TARGET]).drop(columns=ID_COLUMNS)
    y = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )
    print(f"Données prêtes : train={x_train.shape}, test={x_test.shape}")
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et retourne le modèle."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    print("Modèle entraîné.")
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle : accuracy, matrice de confusion, rapport de classification.

    Returns:
        dict contenant l'accuracy.
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy score : {accuracy * 100:.2f} %")
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("Rapport de classification :")
    print(classification_report(y_test, y_pred))
    return {"accuracy": accuracy}


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modèle introuvable : {path} (lance d'abord --train)")
    model = joblib.load(path)
    print(f"Modèle chargé : {path}")
    return model
