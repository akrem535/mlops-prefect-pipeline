import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "classifier.joblib")

import os
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "classifier.joblib")

# Même ordre de colonnes qu'à l'entraînement (model.feature_names_in_)
FEATURES = ["CreditScore", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

# Même encodage que LabelEncoder (ordre alphabétique)
GENDER_MAP = {"Female": 0, "Male": 1}

app = FastAPI(title="API Prediction")

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded from", MODEL_PATH)
except Exception as e:
    model = None
    print("Erreur chargement modèle :", repr(e))


class Features(BaseModel):
    CreditScore: int
    Geography: Optional[str] = None  # accepté mais ignoré (non utilisé à l'entraînement)
    Gender: Literal["Female", "Male"]
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.post("/predict")
def predict(features: Features):
    """
    Effectue une prédiction à partir des caractéristiques fournies.
    Args: features (Features): caractéristiques du client.
    Returns: dict avec la prédiction du modèle (1 = client quitte la banque).
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    try:
        data = features.model_dump()
        data["Gender"] = GENDER_MAP[data["Gender"]]
        df = pd.DataFrame([data])[FEATURES]
        prediction = model.predict(df)
        return {"prediction": int(prediction[0])}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
