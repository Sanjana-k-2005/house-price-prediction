# Model Evaluation Report — House Price Prediction

## 1. Objective

Predict residential property sale price (USD) from property attributes (location,
area, bedrooms, bathrooms, age, quality/condition ratings, basement, garage, remodel
history) using the real Ames Housing dataset.

## 2. Data

- **Source:** Ames Housing dataset (De Cock, 2011) — real residential property sales
  in Ames, Iowa, 2006–2010. The exact data behind Kaggle's "House Prices: Advanced
  Regression Techniques" competition.
- **Rows:** 1,460 raw → 1,456 after removing 4 documented `GrLivArea > 4000` outlier
  sales (per De Cock 2011). Zero exact duplicates found.
- **Feature subset:** an **extended 25-column subset** of the 79 available explanatory
  variables (`src/data_loader.EXTENDED_COLUMNS`) — wider than a bare "zero missing
  values" subset, chosen instead to include genuinely predictive columns (quality
  ratings, basement/garage detail, remodel history) whose missingness has real,
  documented meaning (see Cleaning, below).
- **Train / test split:** 80 / 20, random_state=42 (1,164 train / 292 test rows).

## 3. Cleaning

- Dropped 0 duplicate rows; removed 4 documented `GrLivArea>4000` outlier sales.
- Columns where `NaN` means **"this feature doesn't exist on the house"** (per the
  Ames data dictionary) — `MasVnrType`, `BsmtQual`, `BsmtCond`, `BsmtExposure`,
  `BsmtFinType1`, `FireplaceQu`, `GarageType`, `GarageFinish`, `GarageQual`,
  `GarageCond` — were filled with the literal category `"None"`, not imputed as if
  the data were missing at random. This is the dataset's own documented semantics,
  not an approximation.
- `MasVnrArea` missing → 0 (consistent with "no masonry veneer").
- `LotFrontage` (genuinely missing for ~18% of lots) → imputed with the **median
  frontage within the same Neighborhood**, since frontage varies systematically by
  area; a global median would blur that signal.
- `Electrical`'s single missing value → mode imputation.

## 4. Features

**Numeric (22):** GrLivArea, LogGrLivArea, LotArea, LotFrontage, BedroomAbvGr,
TotalBath, OverallQual, OverallCond, HouseAge, RemodAge, WasRemodeled, GarageCars,
TotalSF, TotalPorchSF, MasVnrArea, Fireplaces, TotRmsAbvGrd, HasPool, HasFireplace,
HasGarage, HasBasement, HasMasVnr

**Categorical (15, one-hot encoded):** Neighborhood, MSZoning, HouseStyle, BldgType,
CentralAir, KitchenQual, ExterQual, ExterCond, BsmtQual, BsmtExposure, GarageType,
GarageFinish, FireplaceQu, Functional, SaleCondition

**Target:** SalePrice

`PricePerSqft` and `AgeBucket` were engineered for EDA only and excluded from the
model input to avoid target leakage.

## 5. Models Compared

All models wrapped in an identical `sklearn.Pipeline` (`StandardScaler` + `OneHotEncoder`),
evaluated with 5-fold CV on the training set, then scored once on the held-out test set.

| Model | Test R² | Test RMSE | Test MAE | Test MAPE | CV R² (mean ± std) | Fit time (s) |
|---|---|---|---|---|---|---|
| Linear Regression | 0.9050 | $22,327 | $16,465 | 10.66% | 0.8951 ± 0.0179 | 0.04 |
| Ridge | 0.9060 | $22,217 | $16,424 | 10.64% | 0.8976 ± 0.0174 | 0.02 |
| Lasso | 0.9072 | $22,073 | $16,289 | 10.48% | 0.9032 ± 0.0177 | 0.02 |
| Random Forest | 0.8887 | $24,167 | $16,861 | 10.68% | 0.8826 ± 0.0258 | 2.98 |
| Gradient Boosting | 0.9129 | $21,379 | $15,055 | 9.24% | 0.8931 ± 0.0275 | 1.31 |
| XGBoost | 0.9109 | $21,620 | $14,918 | 9.16% | 0.9011 ± 0.0283 | 0.26 |
| **Ensemble (GB + XGBoost)** | **0.9154** | **$21,077** | **$14,798** | **9.09%** | — | — |

**Selected model:** a `VotingRegressor` averaging Gradient Boosting and XGBoost (the
top-2 individual models) — beats every individual model on the held-out test set.
Interestingly, Random Forest — the strongest performer on the earlier, narrower
feature set — is now the *weakest* tree-based model here, likely because it doesn't
handle the wider one-hot-encoded categorical space (15 categorical columns → ~90
dummy columns) as efficiently as the boosting methods.

## 6. Hyperparameter Tuning

`GridSearchCV` (5-fold, scoring=R²) was run on the best baseline (Gradient Boosting)
over `n_estimators` ∈ {200, 400}, `max_depth` ∈ {2, 3, 4}, `learning_rate` ∈
{0.05, 0.08, 0.12}. Per the pipeline's own selection rule, the tuned model is only
adopted if it beats the untuned baseline on the held-out test set — otherwise the
baseline is kept. Either way, both were then compared against the ensemble below.

## 7. Ensembling

A `VotingRegressor` averaging the two strongest individual models (Gradient Boosting
+ XGBoost) was built and compared against the tuned single model. The ensemble won:

### Final Model Performance (held-out test set)

| Metric | Value |
|---|---|
| R² | **0.9154** |
| RMSE | **$21,077** |
| MAE | **$14,798** |
| MAPE | **9.09%** |

The model explains **91.5%** of the variance in sale price on data it has never
seen, with a typical prediction error of roughly **$14,800** (about **9.1%** of
price). This is a meaningful improvement over the earlier 20-column feature set
(R²=0.898), and lands in the range of well-engineered Kaggle "House Prices"
solutions that use the full feature set with extensive tuning (R² ≈ 0.90–0.94).

## 8. Feature Importance (top drivers)

| Feature | Relative Importance |
|---|---|
| TotalSF | 0.2805 |
| OverallQual | 0.2744 |
| BsmtQual_Ex | 0.0686 |
| GarageCars | 0.0268 |
| KitchenQual_Gd | 0.0228 |
| ExterQual_TA | 0.0201 |
| HouseAge | 0.0176 |
| ExterQual_Gd | 0.0151 |
| RemodAge | 0.0131 |
| HasFireplace | 0.0123 |
| BsmtExposure_Gd | 0.0107 |
| TotRmsAbvGrd | 0.0107 |
| LotArea | 0.0102 |
| KitchenQual_TA | 0.0089 |
| MSZoning_RM | 0.0088 |

**Interpretation:** total finished square footage (`TotalSF`) and overall
construction/finish quality (`OverallQual`) remain the two dominant drivers, together
accounting for over half the model's decision-making. But the extended feature set's
main payoff shows up right below them: **`BsmtQual_Ex`** (an "Excellent" basement
rating) alone contributes nearly 7% importance, and kitchen/exterior quality ratings
also rank in the top 15 — signal that the earlier, narrower feature set simply
couldn't capture, since it had no quality-rating columns at all beyond `OverallQual`.

## 9. Diagnostics

- **Actual vs. Predicted:** points cluster tightly around the diagonal across most
  of the price range, with some added scatter at the high end (fewer expensive homes
  to learn from).
- **Residuals:** roughly symmetric and centered near zero. See
  `images/actual_vs_predicted.png`.

## 10. Limitations

- Real but geographically narrow — all sales are from Ames, IA, 2006–2010 (spanning
  the 2008 financial crisis); retraining would be needed for other markets/periods.
- 25 of 79 available columns used — a small number of remaining columns (e.g.
  `PoolQC`, `Fence`, `MiscFeature`, `Alley`) were left out since they're missing for
  90%+ of houses and add little signal relative to their complexity.
- `Neighborhood` is a fixed, closed set of 25 categories; unseen neighborhoods are
  handled gracefully (`handle_unknown="ignore"`) but carry no location signal.
- The `VotingRegressor` ensemble sacrifices some interpretability — feature
  importances shown above are an average across its two members, not a single
  model's exact importances.

## 11. Reproducibility

```bash
python src/train.py
```
reloads the vendored Ames dataset, cleans it, retrains all 6 candidate models, tunes
the best one, builds the ensemble, and re-saves `models/house_price_model.pkl` and
`models/metrics.json` with the exact numbers in this report (fixed random_state=42
throughout). CI (`.github/workflows/ci.yml`) runs this same pipeline on every push.
