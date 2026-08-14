"""
predict.py
----------
Prediction interface for the trained house price model (Ames Housing data,
extended feature set — see src/preprocessing.py).

Library usage:
    from predict import predict_price
    price = predict_price({
        "Neighborhood": "CollgCr", "MSZoning": "RL", "HouseStyle": "2Story",
        "BldgType": "1Fam", "CentralAir": "Y", "KitchenQual": "Gd",
        "ExterQual": "Gd", "BsmtQual": "Gd",
        "GrLivArea": 1710, "LotArea": 8450, "BedroomAbvGr": 3,
        "FullBath": 2, "HalfBath": 1, "OverallQual": 7, "OverallCond": 5,
        "YearBuilt": 2003, "YrSold": 2008, "GarageCars": 2,
        "TotalBsmtSF": 856, "1stFlrSF": 856, "2ndFlrSF": 854,
        "Fireplaces": 0, "TotRmsAbvGrd": 8,
    })
    # Optional fields (sensible defaults applied if omitted): YearRemodAdd,
    # LotFrontage, MasVnrArea, WoodDeckSF, OpenPorchSF, PoolArea,
    # ExterCond, BsmtExposure, GarageType, GarageFinish, FireplaceQu,
    # Functional, SaleCondition.

CLI usage: see `python src/predict.py --help`
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "models/house_price_model.pkl"

NEIGHBORHOODS = ['Blmngtn', 'Blueste', 'BrDale', 'BrkSide', 'ClearCr', 'CollgCr',
                  'Crawfor', 'Edwards', 'Gilbert', 'IDOTRR', 'MeadowV', 'Mitchel',
                  'NAmes', 'NPkVill', 'NWAmes', 'NoRidge', 'NridgHt', 'OldTown',
                  'SWISU', 'Sawyer', 'SawyerW', 'Somerst', 'StoneBr', 'Timber', 'Veenker']
QUALITY_LEVELS = ["Po", "Fa", "TA", "Gd", "Ex"]  # worst -> best
EXPOSURE_LEVELS = ["No", "Mn", "Av", "Gd"]
GARAGE_TYPES = ["2Types", "Attchd", "Basment", "BuiltIn", "CarPort", "Detchd", "None"]
GARAGE_FINISH = ["Fin", "RFn", "Unf", "None"]
FUNCTIONAL_LEVELS = ["Typ", "Min1", "Min2", "Mod", "Maj1", "Maj2", "Sev"]
SALE_CONDITIONS = ["Normal", "Abnorml", "AdjLand", "Alloca", "Family", "Partial"]

# Fields with a reasonable default -- optional in predict_price()'s input dict.
DEFAULTS = {
    "YearRemodAdd": None,       # defaults to YearBuilt (= "never remodeled") if omitted
    "LotFrontage": 65.0,        # dataset-wide typical frontage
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

_model = None


def _load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def _add_engineered_fields(record: dict) -> dict:
    r = dict(record)

    for key, default in DEFAULTS.items():
        r.setdefault(key, default)
    if r["YearRemodAdd"] is None:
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


def predict_price(record: dict) -> float:
    """Predict SalePrice (USD) for a single property. See module docstring for schema."""
    missing = [f for f in REQUIRED_FIELDS if f not in record]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    model = _load_model()
    full_record = _add_engineered_fields(record)
    df = pd.DataFrame([full_record])
    return float(model.predict(df)[0])


def predict_batch(records: list) -> list:
    model = _load_model()
    full_records = [_add_engineered_fields(r) for r in records]
    df = pd.DataFrame(full_records)
    return [float(p) for p in model.predict(df)]


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Predict an Ames, Iowa residential property sale price.")
    p.add_argument("--neighborhood", required=True, choices=NEIGHBORHOODS)
    p.add_argument("--mszoning", required=True, choices=["C (all)", "FV", "RH", "RL", "RM"])
    p.add_argument("--style", required=True,
                    choices=["1.5Fin", "1.5Unf", "1Story", "2.5Fin", "2.5Unf", "2Story", "SFoyer", "SLvl"])
    p.add_argument("--bldgtype", required=True, choices=["1Fam", "2fmCon", "Duplex", "Twnhs", "TwnhsE"])
    p.add_argument("--centralair", required=True, choices=["Y", "N"])
    p.add_argument("--kitchen-qual", required=True, choices=QUALITY_LEVELS)
    p.add_argument("--exter-qual", required=True, choices=QUALITY_LEVELS)
    p.add_argument("--bsmt-qual", required=True, choices=QUALITY_LEVELS)
    p.add_argument("--living-area", type=float, required=True)
    p.add_argument("--lot-area", type=float, required=True)
    p.add_argument("--bedrooms", type=int, required=True)
    p.add_argument("--fullbath", type=int, required=True)
    p.add_argument("--halfbath", type=int, default=0)
    p.add_argument("--qual", type=int, required=True)
    p.add_argument("--cond", type=int, required=True)
    p.add_argument("--year-built", type=int, required=True)
    p.add_argument("--year-remod", type=int, default=None)
    p.add_argument("--year-sold", type=int, required=True)
    p.add_argument("--garage-cars", type=int, required=True)
    p.add_argument("--bsmt-sf", type=float, required=True)
    p.add_argument("--first-flr-sf", type=float, required=True)
    p.add_argument("--second-flr-sf", type=float, default=0)
    p.add_argument("--fireplaces", type=int, default=0)
    p.add_argument("--total-rooms", type=int, required=True)
    p.add_argument("--lot-frontage", type=float, default=None)
    p.add_argument("--mas-vnr-area", type=float, default=0)
    p.add_argument("--wood-deck-sf", type=float, default=0)
    p.add_argument("--open-porch-sf", type=float, default=0)
    p.add_argument("--pool-area", type=float, default=0)
    return p


def main():
    args = _build_arg_parser().parse_args()
    record = {
        "Neighborhood": args.neighborhood, "MSZoning": args.mszoning, "HouseStyle": args.style,
        "BldgType": args.bldgtype, "CentralAir": args.centralair,
        "KitchenQual": args.kitchen_qual, "ExterQual": args.exter_qual, "BsmtQual": args.bsmt_qual,
        "GrLivArea": args.living_area, "LotArea": args.lot_area, "BedroomAbvGr": args.bedrooms,
        "FullBath": args.fullbath, "HalfBath": args.halfbath,
        "OverallQual": args.qual, "OverallCond": args.cond,
        "YearBuilt": args.year_built, "YearRemodAdd": args.year_remod, "YrSold": args.year_sold,
        "GarageCars": args.garage_cars, "TotalBsmtSF": args.bsmt_sf,
        "1stFlrSF": args.first_flr_sf, "2ndFlrSF": args.second_flr_sf,
        "Fireplaces": args.fireplaces, "TotRmsAbvGrd": args.total_rooms,
        "LotFrontage": args.lot_frontage, "MasVnrArea": args.mas_vnr_area,
        "WoodDeckSF": args.wood_deck_sf, "OpenPorchSF": args.open_porch_sf,
        "PoolArea": args.pool_area,
    }
    record = {k: v for k, v in record.items() if v is not None}
    price = predict_price(record)
    print(json.dumps({"input": record, "predicted_price_usd": round(price, 2)}, indent=2))


if __name__ == "__main__":
    main()
