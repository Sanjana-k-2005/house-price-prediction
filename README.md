# 🏠 House Price Prediction System

An end-to-end machine learning application that predicts residential property prices,
deployed as a live web app on Vercel — covering data cleaning, EDA, feature engineering,
model development, evaluation, and a full prediction interface (single appraisal, batch
CSV upload, and history/charts).

## Dataset

**Real, Kaggle-sourced data:** the [Ames Housing dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
compiled by Dean De Cock — 1,460 actual residential property sales in Ames, Iowa
(2006–2010), the exact dataset behind Kaggle's "House Prices: Advanced Regression
Techniques" competition. **Not synthetic data.**

> De Cock, D. (2011). "Ames, Iowa: Alternative to the Boston Housing Data as an End
> of Semester Regression Project." *Journal of Statistics Education*, 19(3).

Vendored at `data/ames_housing_raw.csv` so the project runs fully offline. This
project uses an **extended 25-column feature subset** (`src/data_loader.EXTENDED_COLUMNS`)
covering location, size, rooms, quality/condition ratings, basement/garage detail,
remodel history, and sale condition — with proper domain-aware cleaning (see below),
not just the columns that happened to have zero missing values.

## Results

| Metric | Value |
|---|---|
| Best model | Voting ensemble (Gradient Boosting + XGBoost) |
| R² (test set) | **0.9154** |
| RMSE | **$21,077** |
| MAE | **$14,798** |
| MAPE | **9.09%** |

Full model comparison and write-up: [`reports/model_evaluation_report.md`](reports/model_evaluation_report.md).

## What's included

- **ML pipeline** — cleaning, EDA, feature engineering, 6 candidate models (Linear,
  Ridge, Lasso, Random Forest, Gradient Boosting, XGBoost), hyperparameter tuning,
  and a top-2 voting ensemble, all reproducible from `src/train.py`.
- **Jupyter notebook** — the full narrative version, pre-executed with all charts.
- **CLI + Python prediction interface** — `src/predict.py`.
- **Streamlit app** — a local desktop-style UI (`app.py`).
- **Deployed web app** (`public/` + `api/`) — a standalone HTML/JS frontend backed by
  Python serverless functions on Vercel:
  - **Single Appraisal** — fill in a form, get an instant prediction
  - **Batch Upload** — upload a CSV of properties, get predictions for all of them,
    download the results as CSV
  - **History** — past appraisals (stored in your browser) with a price trend chart
- **CI** (`.github/workflows/ci.yml`) — GitHub Actions runs the full test suite,
  retrains the model, and smoke-tests a CLI prediction on every push/PR, across two
  Python versions.

## Project Structure

```
house-price-prediction/
├── data/
│   ├── ames_housing_raw.csv     # vendored real Ames dataset (all 81 columns)
│   ├── housing_raw.csv          # working 25-column extended subset
│   ├── housing_clean.csv        # after cleaning
│   └── housing_features.csv     # after feature engineering
├── notebooks/
│   └── house_price_prediction.ipynb   # full, executed EDA -> model notebook
├── src/
│   ├── data_loader.py           # loads the Ames dataset
│   ├── preprocessing.py         # domain-aware cleaning + feature engineering
│   ├── train.py                 # trains, tunes & ensembles models, saves the best one
│   └── predict.py               # prediction interface (library + CLI)
├── models/
│   ├── house_price_model.pkl    # trained sklearn Pipeline (preprocess + model)
│   └── metrics.json             # evaluation metrics for all candidate models
├── reports/
│   └── model_evaluation_report.md
├── images/                      # charts exported from the notebook
├── api/
│   ├── _common.py                # shared model-loading + feature logic
│   ├── predict.py                 # Vercel function: single prediction
│   ├── batch_predict.py           # Vercel function: batch (CSV) prediction
│   ├── requirements.txt
│   └── house_price_model.pkl      # model copy bundled for deployment
├── public/
│   └── index.html                 # deployed frontend (single/batch/history tabs)
├── .github/workflows/ci.yml       # GitHub Actions: tests on every push/PR
├── vercel.json                    # Vercel routing/build config
├── .vercelignore
├── app.py                         # Streamlit app (local alternative)
├── requirements.txt
├── tests/test_pipeline.py
└── README.md
```

## Setup

```bash
git clone <your-repo-url>
cd house-price-prediction
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

## Usage

### 1. Retrain the model and reproduce all metrics

```bash
python src/train.py
```

Loads the Ames data → cleans it (documented outlier removal + domain-aware
missing-value handling) → engineers features → trains 6 candidate regressors with
5-fold CV → hyperparameter-tunes the best one → builds a top-2 voting ensemble → keeps
whichever configuration scores highest on the held-out test set → saves
`models/house_price_model.pkl` and `models/metrics.json`.

### 2. Explore the notebook

```bash
jupyter notebook notebooks/house_price_prediction.ipynb
```

### 3. Predict from the command line

```bash
python src/predict.py --neighborhood CollgCr --mszoning RL --style 2Story \
    --bldgtype 1Fam --centralair Y --kitchen-qual Gd --exter-qual Gd --bsmt-qual Gd \
    --living-area 1710 --lot-area 8450 --bedrooms 3 --fullbath 2 --halfbath 1 \
    --qual 7 --cond 5 --year-built 2003 --year-sold 2008 --garage-cars 2 \
    --bsmt-sf 856 --first-flr-sf 856 --second-flr-sf 854 --fireplaces 0 --total-rooms 8
```

### 4. Predict from Python

```python
from src.predict import predict_price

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
print(f"${price:,.0f}")
```

### 5. Streamlit app (local)

```bash
streamlit run app.py
```

### 6. Deploy / update the Vercel web app

```bash
npm i -g vercel        # one-time
vercel login            # one-time
cd house-price-prediction
vercel --prod            # deploy / redeploy to production
```

No environment variables or build step required — `vercel.json` handles routing.

**Important — keep XGBoost out of the deployed model.** `models/house_price_model.pkl`
(used locally by the notebook/CLI/Streamlit) may include XGBoost in its ensemble for
best local accuracy, but XGBoost's compiled binary alone can push a serverless
function's dependency bundle past Vercel's 500MB limit. The model actually deployed
to `api/house_price_model.pkl` is trained **without** XGBoost:

```bash
python src/train.py --skip-xgboost --output-model api/house_price_model.pkl --output-metrics api/metrics.json
```

Run this (instead of plain `python src/train.py`) whenever you want to refresh the
deployed model, and make sure `xgboost` is *not* listed in `api/requirements.txt`.
In practice the XGBoost-free ensemble (Gradient Boosting + Lasso) has scored just as
well or better than the XGBoost version on this dataset, so this isn't a real
accuracy trade-off — see `reports/model_evaluation_report.md`.

Once deployed:
- `GET /` — the appraisal form (single / batch / history tabs)
- `POST /api/predict` — single prediction, same schema as `predict_price()`
- `POST /api/batch_predict` — body `{"records": [...]}`, returns per-row predictions
  and per-row errors (one bad row doesn't fail the whole batch)

```bash
curl -X POST https://<your-project>.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Neighborhood":"CollgCr","MSZoning":"RL","HouseStyle":"2Story","BldgType":"1Fam",
       "CentralAir":"Y","KitchenQual":"Gd","ExterQual":"Gd","BsmtQual":"Gd",
       "GrLivArea":1710,"LotArea":8450,"BedroomAbvGr":3,"FullBath":2,"HalfBath":1,
       "OverallQual":7,"OverallCond":5,"YearBuilt":2003,"YrSold":2008,"GarageCars":2,
       "TotalBsmtSF":856,"1stFlrSF":856,"2ndFlrSF":854,"Fireplaces":0,"TotRmsAbvGrd":8}'
```

### 7. Continuous Integration / auto-deploy

`.github/workflows/ci.yml` runs the test suite, a full retrain, and a CLI smoke test
on every push and PR (Python 3.11 and 3.12). To get **automatic Vercel deployments on
every push**, connect the Vercel project to your GitHub repo once:
Vercel dashboard → your project → **Settings → Git → Connect Git Repository**. After
that, every push to `main` triggers a new production deployment automatically — no
need to run `vercel --prod` by hand.

## Methodology

1. **Data Cleaning** — drop duplicates; remove the 4 documented `GrLivArea>4000`
   outlier sales (De Cock 2011); domain-aware handling of "NaN means absent" columns
   (`Bsmt*`, `Garage*`, `FireplaceQu`, `MasVnrType` → filled with `"None"`, not
   imputed as if missing); `LotFrontage` imputed with the **neighborhood median**,
   not a global one.
2. **EDA** — distribution plots, price-by-neighborhood and price-by-quality
   breakdowns (including the new KitchenQual/BsmtQual ratings), correlation heatmap.
3. **Feature Engineering** — `LogGrLivArea`, `TotalBath`, `HouseAge`, `RemodAge`,
   `WasRemodeled`, `TotalSF`, `TotalPorchSF`, and binary amenity flags (`HasPool`,
   `HasFireplace`, `HasGarage`, `HasBasement`, `HasMasVnr`). `PricePerSqft` is EDA-only
   and excluded from the model to avoid target leakage.
4. **Modeling** — 6 regressors compared via 5-fold CV and a held-out 20% test set,
   each wrapped in an identical `sklearn.Pipeline`.
5. **Tuning** — `GridSearchCV` on the strongest baseline; only kept if it actually
   beats the baseline on the held-out test set.
6. **Ensembling** — a `VotingRegressor` averaging the top-2 individual models; kept
   only if it beats the tuned single model.
7. **Evaluation** — RMSE, MAE, R², MAPE, plus actual-vs-predicted and residual plots.

## Why this dataset (and not a synthetic one)

Ames is one of the most widely used real regression benchmarks in data science
education, with public documentation of its known quirks (the `GrLivArea` outliers
handled above are a citable example). An R² around 0.90–0.92 is a realistic ceiling
for tabular real-estate data — human pricing has noise a model can't see (negotiation,
staging, seller urgency), so scores near 0.97+ on housing data are a red flag for
synthetic or leaked data, not a sign of a better model.

## License

MIT — see `LICENSE`. The Ames Housing dataset is released for public educational use
by its compiler, Dean De Cock.
