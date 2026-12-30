import os

import joblib
import pandas as pd

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
SCALER_PATH = os.getenv("SCALER_PATH", "data/processed/scaler.joblib")
CLASS_NAMES = {0: "malignant", 1: "benign"}

_model = None
_scaler = None

def load():
    global _model, _scaler
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    return _model, _scaler

def predict(features):
    model, scaler = load()
    names = list(model.feature_names_in_)
    if len(features) != len(names):
        raise ValueError(f"Expected {len(names)} features, got {len(features)}")
    X = pd.DataFrame([features], columns=names) 
    if scaler is not None:
        X = pd.DataFrame(scaler.transform(X), columns=names)
    label = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][label])
    return {"prediction": label, "class_name": CLASS_NAMES[label], "probability": round(prob, 4)}