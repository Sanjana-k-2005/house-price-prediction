"""
app.py
------
A minimal Streamlit web interface for the house price prediction model
(trained on the real Ames, Iowa housing dataset, extended feature set).

Run with:
    streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from predict import NEIGHBORHOODS, QUALITY_LEVELS, predict_price  # noqa: E402

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Prediction (Ames, Iowa)")
st.caption("Trained on the real Ames Housing dataset (Kaggle's House Prices competition data). "
           "For the full-featured deployed version (batch upload, history, charts), see `public/index.html`.")

col1, col2 = st.columns(2)
with col1:
    neighborhood = st.selectbox("Neighborhood", NEIGHBORHOODS)
    mszoning = st.selectbox("Zoning", ["RL", "RM", "FV", "RH", "C (all)"])
    style = st.selectbox("House style", ["1Story", "2Story", "1.5Fin", "1.5Unf",
                                          "2.5Fin", "2.5Unf", "SFoyer", "SLvl"])
    bldgtype = st.selectbox("Building type", ["1Fam", "2fmCon", "Duplex", "Twnhs", "TwnhsE"])
    central_air = st.selectbox("Central air", ["Y", "N"])
    kitchen_qual = st.selectbox("Kitchen quality", QUALITY_LEVELS[::-1], index=1)
    exter_qual = st.selectbox("Exterior quality", QUALITY_LEVELS[::-1], index=1)
    bsmt_qual = st.selectbox("Basement quality", QUALITY_LEVELS[::-1], index=1)
    living_area = st.number_input("Above-ground living area (sqft)", min_value=300, max_value=6000, value=1500)
    lot_area = st.number_input("Lot area (sqft)", min_value=1000, max_value=50000, value=9000)
    bsmt_sf = st.number_input("Total basement sqft", min_value=0, max_value=4000, value=800)

with col2:
    first_flr = st.number_input("1st floor sqft", min_value=200, max_value=4000, value=900)
    second_flr = st.number_input("2nd floor sqft", min_value=0, max_value=3000, value=600)
    bedrooms = st.slider("Bedrooms (above grade)", 0, 8, 3)
    fullbath = st.slider("Full bathrooms", 0, 4, 2)
    halfbath = st.slider("Half bathrooms", 0, 2, 1)
    qual = st.slider("Overall quality (1=poor, 10=excellent)", 1, 10, 6)
    cond = st.slider("Overall condition (1=poor, 10=excellent)", 1, 10, 5)
    garage_cars = st.slider("Garage capacity (cars)", 0, 4, 2)
    fireplaces = st.slider("Fireplaces", 0, 3, 0)
    total_rooms = st.slider("Total rooms above grade", 2, 14, 7)
    year_built = st.number_input("Year built", min_value=1870, max_value=2010, value=1995)
    year_sold = st.number_input("Year sold", min_value=2006, max_value=2010, value=2008)

if st.button("Predict price", type="primary"):
    record = {
        "Neighborhood": neighborhood, "MSZoning": mszoning, "HouseStyle": style,
        "BldgType": bldgtype, "CentralAir": central_air,
        "KitchenQual": kitchen_qual, "ExterQual": exter_qual, "BsmtQual": bsmt_qual,
        "GrLivArea": living_area, "LotArea": lot_area, "BedroomAbvGr": bedrooms,
        "FullBath": fullbath, "HalfBath": halfbath, "OverallQual": qual, "OverallCond": cond,
        "YearBuilt": year_built, "YrSold": year_sold, "GarageCars": garage_cars,
        "TotalBsmtSF": bsmt_sf, "1stFlrSF": first_flr, "2ndFlrSF": second_flr,
        "Fireplaces": fireplaces, "TotRmsAbvGrd": total_rooms,
    }
    price = predict_price(record)
    st.success(f"Estimated sale price: **${price:,.0f}**")
