"""
Basic sanity tests for the house price prediction pipeline (Ames Housing data,
extended feature set).

Run with:
    python -m pytest tests/ -v
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from data_loader import load_extended_dataframe, EXTENDED_COLUMNS
from preprocessing import (
    clean_data, engineer_features, get_model_frame, TARGET,
    GRLIVAREA_OUTLIER_THRESHOLD, NONE_MEANS_ABSENT,
)


def test_load_extended_dataframe_shape_and_columns():
    df = load_extended_dataframe()
    assert len(df) == 1460
    assert set(df.columns) == set(EXTENDED_COLUMNS)


def test_clean_data_removes_outliers_and_all_missing():
    df = load_extended_dataframe()
    cleaned = clean_data(df)
    assert (cleaned["GrLivArea"] <= GRLIVAREA_OUTLIER_THRESHOLD).all()
    assert cleaned.duplicated().sum() == 0
    assert cleaned.isna().sum().sum() == 0


def test_clean_data_none_means_absent_columns():
    df = load_extended_dataframe()
    cleaned = clean_data(df)
    for col in NONE_MEANS_ABSENT:
        assert "None" in cleaned[col].unique() or cleaned[col].isna().sum() == 0


def test_engineer_features_adds_expected_columns():
    df = load_extended_dataframe()
    cleaned = clean_data(df)
    feats = engineer_features(cleaned)
    for col in ["TotalBath", "HouseAge", "RemodAge", "WasRemodeled", "TotalSF",
                "TotalPorchSF", "LogGrLivArea", "HasPool", "HasFireplace",
                "HasGarage", "HasBasement", "HasMasVnr", "PricePerSqft", "AgeBucket"]:
        assert col in feats.columns
    assert (feats["HouseAge"] >= 0).all()


def test_model_frame_excludes_leakage_columns():
    df = load_extended_dataframe()
    feats = engineer_features(clean_data(df))
    model_df = get_model_frame(feats)
    assert "PricePerSqft" not in model_df.columns
    assert "AgeBucket" not in model_df.columns
    assert TARGET in model_df.columns


def test_predict_price_returns_positive_float(tmp_path):
    """End-to-end: train a tiny model and check predict.py's contract."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    import joblib
    from preprocessing import MODEL_FEATURES_NUMERIC, MODEL_FEATURES_CATEGORICAL

    df = load_extended_dataframe()
    feats = engineer_features(clean_data(df))
    model_df = get_model_frame(feats)
    X = model_df.drop(columns=[TARGET])
    y = model_df[TARGET]

    prep = ColumnTransformer([
        ("num", StandardScaler(), MODEL_FEATURES_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), MODEL_FEATURES_CATEGORICAL),
    ])
    pipe = Pipeline([("prep", prep), ("model", GradientBoostingRegressor(n_estimators=30, random_state=0))])
    pipe.fit(X, y)

    model_path = tmp_path / "model.pkl"
    joblib.dump(pipe, model_path)

    import predict
    predict._model = None
    predict.MODEL_PATH = str(model_path)

    price = predict.predict_price({
        "Neighborhood": "CollgCr", "MSZoning": "RL", "HouseStyle": "2Story",
        "BldgType": "1Fam", "CentralAir": "Y", "KitchenQual": "Gd",
        "ExterQual": "Gd", "BsmtQual": "Gd",
        "GrLivArea": 1710, "LotArea": 8450, "BedroomAbvGr": 3,
        "FullBath": 2, "HalfBath": 1, "OverallQual": 7, "OverallCond": 5,
        "YearBuilt": 2003, "YrSold": 2008, "GarageCars": 2,
        "TotalBsmtSF": 856, "1stFlrSF": 856, "2ndFlrSF": 854,
        "Fireplaces": 0, "TotRmsAbvGrd": 8,
    })
    assert isinstance(price, float)
    assert price > 0


def test_predict_price_raises_on_missing_required_field():
    import predict
    try:
        predict.predict_price({"Neighborhood": "CollgCr"})
        assert False, "expected ValueError"
    except ValueError as e:
        assert "Missing required fields" in str(e)
