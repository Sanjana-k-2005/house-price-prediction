"""
api/batch_predict.py
---------------------
Vercel Python serverless function for batch predictions (CSV upload).

    POST /api/batch_predict
    Body: { "records": [ {..property fields..}, {...}, ... ] }
    Response: { "predictions": [ {"predicted_price_usd": ..., "row": 0}, ... ],
                "errors": [ {"row": <int>, "error": <str>}, ... ] }

Deliberately self-contained (no `from _common import ...`) -- see the note
in api/predict.py for why. This duplicates that file's model-loading and
feature-engineering helpers rather than importing them from a shared module.
"""

import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "house_price_model.pkl")
_model = None
MAX_BATCH_SIZE = 500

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


@app.route("/api/batch_predict", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "POST {\"records\": [...]} to this endpoint for batch predictions."})


@app.route("/api/batch_predict", methods=["POST"])
def batch_predict():
    try:
        payload = request.get_json(force=True, silent=False)
    except Exception:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    if not payload or "records" not in payload or not isinstance(payload["records"], list):
        return jsonify({"error": "Body must be {\"records\": [ {...}, {...} ]}"}), 400

    records = payload["records"]
    if len(records) == 0:
        return jsonify({"error": "records cannot be empty"}), 400
    if len(records) > MAX_BATCH_SIZE:
        return jsonify({"error": f"Batch too large; max {MAX_BATCH_SIZE} rows per request"}), 400

    predictions = []
    errors = []
    for i, record in enumerate(records):
        missing = validate_record(record)
        if missing:
            errors.append({"row": i, "error": f"Missing required fields: {missing}"})
            continue
        try:
            price = predict_one(record)
            predictions.append({"row": i, "predicted_price_usd": round(price, 2)})
        except Exception as exc:
            errors.append({"row": i, "error": str(exc)})

    return jsonify({"predictions": predictions, "errors": errors})


if __name__ == "__main__":
    app.run(port=5002, debug=True)
