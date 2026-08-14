"""
api/predict.py
---------------
Vercel Python serverless function.
    GET  /api/predict  -> health check
    POST /api/predict  -> { "predicted_price_usd": <float> }

Deliberately self-contained (no `from _common import ...`): Vercel's Python
builder does not reliably bundle sibling modules imported by local module
name, which caused a "could not import" cold-start failure in an earlier
version that split this logic into api/_common.py. Duplicating the ~80
lines of shared logic here and in batch_predict.py trades a little code
duplication for a guaranteed-correct deployment.
"""

import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "house_price_model.pkl")
_model = None

DEFAULTS = {
    "YearRemodAdd": None,
    "LotFrontage": 65.0,
    "MasVnrArea": 0.0,
    "WoodDeckSF": 0.0,
    "OpenPorchSF": 0.0,
    "PoolArea": 0.0,
    "ExterCond": "TA",
    "BsmtExposure": "No",
    "GarageType": "Attchd",
    "GarageFinish": "Unf",
    "FireplaceQu": "None",
    "Functional": "Typ",
    "SaleCondition": "Normal",
}

REQUIRED_FIELDS = [
    "Neighborhood", "MSZoning", "HouseStyle", "BldgType", "CentralAir",
    "KitchenQual", "ExterQual", "BsmtQual",
    "GrLivArea", "LotArea", "BedroomAbvGr", "FullBath", "HalfBath",
    "OverallQual", "OverallCond", "YearBuilt", "YrSold", "GarageCars",
    "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "Fireplaces", "TotRmsAbvGrd",
]

NUMERIC_INPUT_FIELDS = [
    "GrLivArea", "LotArea", "BedroomAbvGr", "FullBath", "HalfBath",
    "OverallQual", "OverallCond", "YearBuilt", "YrSold", "GarageCars",
    "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "Fireplaces", "TotRmsAbvGrd",
    "LotFrontage", "MasVnrArea", "WoodDeckSF", "OpenPorchSF", "PoolArea",
    "YearRemodAdd",
]


def load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def add_engineered_fields(record: dict) -> dict:
    r = dict(record)
    for key, default in DEFAULTS.items():
        r.setdefault(key, default)
    if r.get("YearRemodAdd") in (None, ""):
        r["YearRemodAdd"] = r["YearBuilt"]

    r["TotalBath"] = float(r["FullBath"]) + 0.5 * float(r["HalfBath"])
    r["HouseAge"] = max(0.0, float(r["YrSold"]) - float(r["YearBuilt"]))
    r["RemodAge"] = max(0.0, float(r["YrSold"]) - float(r["YearRemodAdd"]))
    r["WasRemodeled"] = int(float(r["YearRemodAdd"]) != float(r["YearBuilt"]))
    r["TotalSF"] = float(r["TotalBsmtSF"]) + float(r["1stFlrSF"]) + float(r["2ndFlrSF"])
    r["TotalPorchSF"] = float(r["WoodDeckSF"]) + float(r["OpenPorchSF"])
    r["LogGrLivArea"] = float(np.log1p(float(r["GrLivArea"])))
    r["HasPool"] = int(float(r["PoolArea"]) > 0)
    r["HasFireplace"] = int(float(r["Fireplaces"]) > 0)
    r["HasGarage"] = int(float(r["GarageCars"]) > 0)
    r["HasBasement"] = int(float(r["TotalBsmtSF"]) > 0)
    r["HasMasVnr"] = int(float(r["MasVnrArea"]) > 0)
    return r


def validate_record(record: dict) -> list:
    return [f for f in REQUIRED_FIELDS if f not in record or record[f] in (None, "")]


def coerce_numeric(record: dict) -> dict:
    r = dict(record)
    for f in NUMERIC_INPUT_FIELDS:
        if f in r and r[f] not in (None, ""):
            r[f] = float(r[f])
    return r


def predict_one(record: dict) -> float:
    model = load_model()
    full_record = add_engineered_fields(coerce_numeric(record))
    df = pd.DataFrame([full_record])
    return float(model.predict(df)[0])


@app.route("/api/predict", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "POST property details to this endpoint to get a price prediction."})


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True, silent=False)
    except Exception:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    if payload is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    missing = validate_record(payload)
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    try:
        price = predict_one(payload)
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    return jsonify({"predicted_price_usd": round(price, 2)})


if __name__ == "__main__":
    app.run(port=5001, debug=True)
