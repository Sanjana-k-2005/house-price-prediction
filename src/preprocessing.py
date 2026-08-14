"""
preprocessing.py
-----------------
Data cleaning and feature engineering for the (real) Ames Housing dataset,
using the extended feature set (src/data_loader.EXTENDED_COLUMNS).

clean_data():
    - drops exact duplicate rows
    - removes the well-documented GrLivArea > 4000 sqft outliers (De Cock 2011)
    - "NaN means the feature doesn't exist" columns (Bsmt*, FireplaceQu,
      Garage*, MasVnrType) are filled with the literal string "None" rather
      than imputed -- this is the correct, documented semantics for this
      dataset, not a missing-data problem to paper over.
    - LotFrontage (genuinely missing for some lots) is imputed with the
      *median LotFrontage within the same Neighborhood*, since frontage
      varies systematically by area -- a plain global median would blur
      that signal.
    - MasVnrArea missing -> 0 (no masonry veneer, consistent with
      MasVnrType missing -> "None").
    - Electrical has a single missing value -> mode imputation.

engineer_features():
    - TotalBath = FullBath + 0.5*HalfBath + BsmtFullBath-equivalent is not
      available in this subset, so TotalBath covers above-grade baths only.
    - HouseAge = YrSold - YearBuilt (age at time of sale)
    - RemodAge = YrSold - YearRemodAdd (years since last remodel; 0 if
      never remodeled separately from build)
    - WasRemodeled = 1 if YearRemodAdd != YearBuilt
    - TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF
    - TotalPorchSF = WoodDeckSF + OpenPorchSF
    - HasPool, HasFireplace, HasGarage, HasBasement, HasMasVnr flags
    - LogGrLivArea (log1p transform to tame right skew)
    - PricePerSqft (EDA only, excluded from modeling to avoid leakage)
"""

import numpy as np
import pandas as pd

GRLIVAREA_OUTLIER_THRESHOLD = 4000

# Columns where NaN means "this feature is absent from the house", per the
# Ames data dictionary -- filled with the literal category "None".
NONE_MEANS_ABSENT = [
    "MasVnrType", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} duplicate rows")

    before = len(df)
    df = df[df["GrLivArea"] <= GRLIVAREA_OUTLIER_THRESHOLD]
    print(f"Dropped {before - len(df)} documented GrLivArea>{GRLIVAREA_OUTLIER_THRESHOLD} outliers "
          f"(per De Cock 2011)")

    for col in NONE_MEANS_ABSENT:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna("None")

    if "MasVnrArea" in df.columns and df["MasVnrArea"].isna().any():
        df["MasVnrArea"] = df["MasVnrArea"].fillna(0)

    if "LotFrontage" in df.columns and df["LotFrontage"].isna().any():
        df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
            lambda s: s.fillna(s.median())
        )
        # fallback for any neighborhood-level group that was entirely NaN
        df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].median())

    # Generic defensive fallback for anything else numeric/categorical
    numeric_cols = df.select_dtypes(include=[np.number]).columns.drop("SalePrice", errors="ignore")
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    categorical_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in categorical_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TotalBath"] = df["FullBath"] + 0.5 * df["HalfBath"]
    df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
    df["RemodAge"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
    df["WasRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalPorchSF"] = df["WoodDeckSF"] + df["OpenPorchSF"]
    df["LogGrLivArea"] = np.log1p(df["GrLivArea"])

    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["HasGarage"] = (df["GarageCars"] > 0).astype(int)
    df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["HasMasVnr"] = (df["MasVnrArea"] > 0).astype(int)

    df["PricePerSqft"] = df["SalePrice"] / df["GrLivArea"]

    df["AgeBucket"] = pd.cut(
        df["HouseAge"],
        bins=[-0.1, 5, 15, 30, 50, np.inf],
        labels=["0-5", "6-15", "16-30", "31-50", "50+"],
    )

    return df


MODEL_FEATURES_NUMERIC = [
    "GrLivArea", "LogGrLivArea", "LotArea", "LotFrontage", "BedroomAbvGr",
    "TotalBath", "OverallQual", "OverallCond", "HouseAge", "RemodAge",
    "WasRemodeled", "GarageCars", "TotalSF", "TotalPorchSF", "MasVnrArea",
    "Fireplaces", "TotRmsAbvGrd", "HasPool", "HasFireplace", "HasGarage",
    "HasBasement", "HasMasVnr",
]
MODEL_FEATURES_CATEGORICAL = [
    "Neighborhood", "MSZoning", "HouseStyle", "BldgType", "CentralAir",
    "KitchenQual", "ExterQual", "ExterCond", "BsmtQual", "BsmtExposure",
    "GarageType", "GarageFinish", "FireplaceQu", "Functional", "SaleCondition",
]
TARGET = "SalePrice"


def get_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the columns used for modeling (drops PricePerSqft / AgeBucket to avoid leakage)."""
    cols = MODEL_FEATURES_NUMERIC + MODEL_FEATURES_CATEGORICAL + [TARGET]
    return df[cols].copy()
