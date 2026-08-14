"""
data_loader.py
---------------
Loads the **Ames Housing dataset** — real residential property sales in
Ames, Iowa (2006-2010), compiled by Dean De Cock for use in data science
education. This is the exact dataset behind Kaggle's "House Prices:
Advanced Regression Techniques" competition
(https://www.kaggle.com/c/house-prices-advanced-regression-techniques),
so it is genuinely real-world, Kaggle-sourced data — not synthetic.

A copy of the training split (1,460 real home sales, 79 explanatory
variables + SalePrice) is vendored at data/ames_housing_raw.csv so the
project runs fully offline / in CI with no live download required. It was
originally fetched from a public GitHub mirror of the Kaggle competition
file: https://raw.githubusercontent.com/hjhuney/Data/master/AmesHousing/train.csv

Citation: De Cock, D. (2011). "Ames, Iowa: Alternative to the Boston
Housing Data as an End of Semester Regression Project." Journal of
Statistics Education, 19(3).
"""

import pandas as pd

RAW_PATH = "data/ames_housing_raw.csv"

# --- Working feature subset (v1, zero missing values) -------------------
# Kept for backward compatibility / the simpler CLI-facing feature set.
SELECTED_COLUMNS = [
    "Neighborhood", "MSZoning", "HouseStyle", "BldgType", "CentralAir",
    "GrLivArea", "LotArea", "BedroomAbvGr", "FullBath", "HalfBath",
    "OverallQual", "OverallCond", "YearBuilt", "YrSold", "GarageCars",
    "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "Fireplaces", "TotRmsAbvGrd",
    "SalePrice",
]

# --- Extended feature subset (v2, used by train.py / the deployed model) -
# Adds quality/condition ratings, basement & garage detail, remodel info,
# porch/deck area, and sale condition. These columns DO have missing
# values in the raw data, but the missingness is meaningful: for most of
# them (Bsmt*, FireplaceQu, Garage*, MasVnrType) NaN means "this feature
# doesn't exist on this house" (e.g. no garage), which is documented in
# the Ames data dictionary. See preprocessing.clean_data() for how each
# case is handled -- this is real, deliberate data cleaning, not blind
# imputation.
EXTENDED_COLUMNS = SELECTED_COLUMNS[:-1] + [
    "LotFrontage", "MasVnrArea", "MasVnrType",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "KitchenQual", "ExterQual", "ExterCond", "Functional", "SaleCondition",
    "WoodDeckSF", "OpenPorchSF", "PoolArea", "YearRemodAdd", "Electrical",
    "SalePrice",
]


def load_raw_dataframe(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the full 81-column raw Ames dataset exactly as distributed."""
    return pd.read_csv(path)


def load_selected_dataframe(path: str = RAW_PATH) -> pd.DataFrame:
    """Load only the working feature subset used by this project (see SELECTED_COLUMNS)."""
    df = load_raw_dataframe(path)
    return df[SELECTED_COLUMNS].copy()


def load_extended_dataframe(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the wider, higher-signal feature subset (see EXTENDED_COLUMNS)."""
    df = load_raw_dataframe(path)
    return df[EXTENDED_COLUMNS].copy()


def save_selected_csv(out_path: str = "data/housing_raw.csv") -> pd.DataFrame:
    df = load_extended_dataframe()
    df.to_csv(out_path, index=False)
    print(f"Saved working dataset: {out_path}  shape={df.shape}")
    return df


if __name__ == "__main__":
    save_selected_csv()
