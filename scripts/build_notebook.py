import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""\
# House Price Prediction System

An end-to-end machine learning application that predicts residential property prices
from features such as **location, area, number of bedrooms**, and other property
attributes.

**Dataset:** the real **Ames Housing dataset** (De Cock, 2011) — the exact data behind
Kaggle's ["House Prices: Advanced Regression Techniques"](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
competition. 1,460 real residential property sales in Ames, Iowa (2006-2010).

**Pipeline covered in this notebook:**
1. Data Loading (extended, 25-column feature set)
2. Data Cleaning & Preprocessing (including domain-aware "NaN means absent" handling)
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Regression Model Development (5-6 candidate models, incl. XGBoost if available)
6. Hyperparameter Tuning
7. Ensembling (voting average of the top 2 models)
8. Model Performance Evaluation
9. Prediction Interface (demo)
""")

code("""\
import sys
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', 60)
sns.set_theme(style='whitegrid', palette='viridis')
plt.rcParams['figure.figsize'] = (9, 5)

RANDOM_STATE = 42
""")

md("""\
## 1. Load Data

We use an **extended 25-column subset** of the 79 raw explanatory variables, covering
location, size, room counts, and — new in this version — quality/condition ratings
(KitchenQual, ExterQual, BsmtQual...), basement and garage detail, remodel history, and
sale condition. Unlike the simpler v1 subset, several of these columns *do* have missing
values in the raw data — but the missingness is meaningful (e.g. `NaN` in `BsmtQual`
means "no basement"), not a data quality problem. See `preprocessing.clean_data()`.
""")

code("""\
from data_loader import load_raw_dataframe, save_selected_csv, EXTENDED_COLUMNS

full_raw = load_raw_dataframe()
print(f"Full raw Ames dataset: {full_raw.shape[0]} rows x {full_raw.shape[1]} columns")
print(f"\\nExtended working column subset ({len(EXTENDED_COLUMNS)} columns):\\n{EXTENDED_COLUMNS}")

raw_df = save_selected_csv('data/housing_raw.csv')
raw_df.head()
""")

code("""\
raw_df.info()
""")

md("""\
## 2. Data Cleaning & Preprocessing

Steps applied:
- Drop exact duplicate rows
- Remove the well-documented `GrLivArea > 4000` sqft outliers (De Cock 2011)
- For columns where `NaN` means "this feature doesn't exist on the house"
  (`MasVnrType`, `Bsmt*`, `FireplaceQu`, `Garage*`) — fill with the literal
  category `"None"`, per the Ames data dictionary
- `LotFrontage` (genuinely missing for some lots) — impute with the median
  frontage *within the same Neighborhood*, since frontage varies systematically by area
- `MasVnrArea` missing -> 0 (consistent with "no masonry veneer")
- `Electrical`'s single missing value -> mode imputation
""")

code("""\
print("Missing values before cleaning (extended subset):")
print(raw_df.isna().sum()[raw_df.isna().sum() > 0].sort_values(ascending=False))
print(f"\\nDuplicate rows: {raw_df.duplicated().sum()}")
""")

code("""\
fig, ax = plt.subplots(figsize=(8,5))
sns.scatterplot(data=raw_df, x='GrLivArea', y='SalePrice', ax=ax, alpha=0.5)
outliers = raw_df[raw_df['GrLivArea'] > 4000]
ax.scatter(outliers['GrLivArea'], outliers['SalePrice'], color='red', s=80,
           label='Documented outliers (GrLivArea > 4000)', zorder=5)
ax.set_title('GrLivArea vs. SalePrice -- outliers highlighted')
ax.legend()
plt.tight_layout()
plt.savefig('images/outliers_grlivarea.png', dpi=110)
plt.show()
""")

code("""\
from preprocessing import clean_data

clean_df = clean_data(raw_df)
clean_df.to_csv('data/housing_clean.csv', index=False)

print(f"\\nShape after cleaning: {clean_df.shape}")
print(f"Missing values remaining: {clean_df.isna().sum().sum()}")
clean_df.head()
""")

md("## 3. Exploratory Data Analysis (EDA)")

code("""\
fig, ax = plt.subplots()
sns.histplot(clean_df['SalePrice'], bins=50, kde=True, color='#55A868', ax=ax)
ax.set_title('Distribution of Sale Price (USD)')
ax.set_xlabel('Sale Price (USD)')
plt.tight_layout()
plt.savefig('images/price_distribution.png', dpi=110)
plt.show()
""")

code("""\
fig, ax = plt.subplots(figsize=(11,6))
order = clean_df.groupby('Neighborhood')['SalePrice'].median().sort_values(ascending=False).index
sns.boxplot(data=clean_df, x='Neighborhood', y='SalePrice', order=order, ax=ax, palette='viridis')
ax.set_title('Price Distribution by Neighborhood (location)')
ax.tick_params(axis='x', rotation=75)
plt.tight_layout()
plt.savefig('images/price_by_neighborhood.png', dpi=110)
plt.show()
""")

code("""\
fig, axes = plt.subplots(1, 2, figsize=(13,5))
sns.boxplot(data=clean_df, x='KitchenQual', y='SalePrice', order=['Fa','TA','Gd','Ex'], ax=axes[0], palette='flare')
axes[0].set_title('Price by Kitchen Quality')
sns.boxplot(data=clean_df, x='BsmtQual', y='SalePrice', order=['Fa','TA','Gd','Ex'], ax=axes[1], palette='flare')
axes[1].set_title('Price by Basement Quality')
plt.tight_layout()
plt.savefig('images/price_by_quality_ratings.png', dpi=110)
plt.show()
""")

code("""\
fig, ax = plt.subplots()
sns.scatterplot(data=clean_df, x='GrLivArea', y='SalePrice', hue='OverallQual',
                 palette='viridis', alpha=0.6, s=25, ax=ax)
ax.set_title('Price vs. Living Area, colored by Overall Quality')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8, title='OverallQual')
plt.tight_layout()
plt.savefig('images/price_vs_area.png', dpi=110)
plt.show()
""")

code("""\
numeric_cols = ['SalePrice', 'GrLivArea', 'LotArea', 'BedroomAbvGr', 'FullBath',
                 'OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd', 'GarageCars',
                 'TotalBsmtSF', 'MasVnrArea', 'Fireplaces', 'TotRmsAbvGrd']
corr = clean_df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(9,7))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
ax.set_title('Correlation Matrix (numeric features)')
plt.tight_layout()
plt.savefig('images/correlation_heatmap.png', dpi=110)
plt.show()
""")

md("""\
**EDA takeaways:**
- Price is right-skewed, as is typical for real-estate prices.
- `Neighborhood` (location) drives large price differences.
- `KitchenQual` and `BsmtQual` (both new in this extended feature set) show a clear,
  monotonic relationship with price -- quality ratings carry real signal beyond raw size.
- `OverallQual` and `GrLivArea` remain the strongest single numeric correlates of price.
""")

md("""\
## 4. Feature Engineering

New/expanded engineered features:
- `TotalBath` = FullBath + 0.5 x HalfBath
- `HouseAge` = YrSold - YearBuilt
- `RemodAge` = YrSold - YearRemodAdd (years since last remodel)
- `WasRemodeled` = 1 if YearRemodAdd != YearBuilt
- `TotalSF` = TotalBsmtSF + 1stFlrSF + 2ndFlrSF
- `TotalPorchSF` = WoodDeckSF + OpenPorchSF
- `LogGrLivArea` -- log1p transform of living area
- `HasPool`, `HasFireplace`, `HasGarage`, `HasBasement`, `HasMasVnr` -- binary amenity flags
- `PricePerSqft` -- EDA only, excluded from modeling to avoid target leakage
""")

code("""\
from preprocessing import engineer_features, get_model_frame, MODEL_FEATURES_NUMERIC, MODEL_FEATURES_CATEGORICAL, TARGET

feat_df = engineer_features(clean_df)
feat_df.to_csv('data/housing_features.csv', index=False)
feat_df[['TotalBath','HouseAge','RemodAge','WasRemodeled','TotalSF','TotalPorchSF','HasPool','HasBasement']].head()
""")

code("""\
model_df = get_model_frame(feat_df)
print("Final modeling feature set:")
print(f"Numeric ({len(MODEL_FEATURES_NUMERIC)}):", MODEL_FEATURES_NUMERIC)
print(f"\\nCategorical ({len(MODEL_FEATURES_CATEGORICAL)}):", MODEL_FEATURES_CATEGORICAL)
print("\\nTarget:", TARGET)
model_df.head()
""")

md("""\
## 5. Regression Model Development

Candidates: Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting, and
XGBoost (if installed). Each is wrapped in an identical `sklearn.Pipeline`
(scaling + one-hot encoding) and compared via 5-fold CV plus a held-out 20% test set.
""")

code("""\
from sklearn.model_selection import train_test_split

X = model_df.drop(columns=[TARGET])
y = model_df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
print(f"Train: {X_train.shape}   Test: {X_test.shape}")
""")

code("""\
from train import build_preprocessor, evaluate, HAS_XGBOOST
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import time

if HAS_XGBOOST:
    from xgboost import XGBRegressor

candidates = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0, random_state=RANDOM_STATE),
    'Lasso': Lasso(alpha=100.0, random_state=RANDOM_STATE, max_iter=5000),
    'RandomForest': RandomForestRegressor(n_estimators=300, max_depth=14, min_samples_leaf=2,
                                           random_state=RANDOM_STATE, n_jobs=-1),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                    learning_rate=0.08, random_state=RANDOM_STATE),
}
if HAS_XGBOOST:
    candidates['XGBoost'] = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.8,
                                          random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)

print(f"XGBoost available: {HAS_XGBOOST}")

results = {}
fitted_pipelines = {}

for name, model in candidates.items():
    pipe = Pipeline([('prep', build_preprocessor()), ('model', model)])
    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_time = time.time() - t0

    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='r2', n_jobs=-1)
    y_pred = pipe.predict(X_test)
    metrics = evaluate(y_test.to_numpy(), y_pred)
    metrics['CV_R2_mean'] = float(cv_scores.mean())
    metrics['CV_R2_std'] = float(cv_scores.std())
    metrics['fit_time_sec'] = round(fit_time, 2)

    results[name] = metrics
    fitted_pipelines[name] = pipe
    print(f"{name:18s} | Test R2={metrics['R2']:.4f}  RMSE=\\${metrics['RMSE']:,.0f}  "
          f"MAE=\\${metrics['MAE']:,.0f}  CV R2={metrics['CV_R2_mean']:.4f}")
""")

code("""\
results_df = pd.DataFrame(results).T.sort_values('R2', ascending=False)
results_df
""")

code("""\
fig, ax = plt.subplots()
results_df['R2'].sort_values().plot(kind='barh', ax=ax, color='#4C72B0')
ax.set_title('Test R\u00b2 by Model')
ax.set_xlabel('R\u00b2')
plt.tight_layout()
plt.savefig('images/model_comparison_r2.png', dpi=110)
plt.show()
""")

md("## 6. Hyperparameter Tuning")

code("""\
best_name = results_df.index[0]
print(f"Best baseline model: {best_name}")

if best_name == 'RandomForest':
    param_grid = {'model__n_estimators': [200, 400], 'model__max_depth': [10, 16, None],
                  'model__min_samples_leaf': [1, 2, 4]}
    base_model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
elif best_name == 'GradientBoosting':
    param_grid = {'model__n_estimators': [200, 400], 'model__max_depth': [2, 3, 4],
                  'model__learning_rate': [0.05, 0.08, 0.12]}
    base_model = GradientBoostingRegressor(random_state=RANDOM_STATE)
elif best_name == 'XGBoost' and HAS_XGBOOST:
    param_grid = {'model__n_estimators': [300, 500], 'model__max_depth': [3, 4, 5],
                  'model__learning_rate': [0.03, 0.05, 0.08]}
    base_model = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
else:
    param_grid, base_model = None, None

if param_grid:
    from sklearn.model_selection import GridSearchCV
    tuned_pipe = Pipeline([('prep', build_preprocessor()), ('model', base_model)])
    grid = GridSearchCV(tuned_pipe, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid.fit(X_train, y_train)
    grid_best = grid.best_estimator_
    print('Best params:', grid.best_params_)
    y_pred_grid = grid_best.predict(X_test)
    grid_metrics = evaluate(y_test.to_numpy(), y_pred_grid)
    if grid_metrics['R2'] > results[best_name]['R2']:
        best_pipeline = grid_best
        best_name_final = best_name
        print(f"Tuned model improved test R2: {results[best_name]['R2']:.4f} -> {grid_metrics['R2']:.4f}")
    else:
        best_pipeline = fitted_pipelines[best_name]
        best_name_final = best_name
        print(f"Tuned model did not beat baseline; keeping {best_name}")
else:
    best_pipeline = fitted_pipelines[best_name]
    best_name_final = best_name
""")

md("""\
## 7. Ensembling

Average the top-2 individual models with a `VotingRegressor` -- often a free, small
accuracy gain, since different model families (e.g. boosting vs. bagging) make
partially uncorrelated errors.
""")

code("""\
top2_names = sorted(results, key=lambda k: results[k]['R2'], reverse=True)[:2]
top2_names = [n for n in top2_names if n in candidates]
print(f"Ensembling: {top2_names}")

ensemble_estimators = [(n, candidates[n]) for n in top2_names]
ensemble_pipe = Pipeline([('prep', build_preprocessor()),
                           ('model', VotingRegressor(estimators=ensemble_estimators, n_jobs=-1))])
ensemble_pipe.fit(X_train, y_train)
y_pred_ens = ensemble_pipe.predict(X_test)
ensemble_metrics = evaluate(y_test.to_numpy(), y_pred_ens)
print(f"Ensemble Test R2={ensemble_metrics['R2']:.4f}  RMSE=\\${ensemble_metrics['RMSE']:,.0f}")

if ensemble_metrics['R2'] > results[best_name_final]['R2']:
    best_pipeline = ensemble_pipe
    best_name_final = 'Ensemble_' + '+'.join(top2_names)
    print(f"Ensemble wins -> final model: {best_name_final}")
else:
    print(f"Ensemble did not beat {best_name_final}; keeping it as the final model")

print(f"\\n>>> FINAL MODEL: {best_name_final} <<<")
""")

md("## 8. Model Performance Evaluation")

code("""\
y_pred_final = best_pipeline.predict(X_test)
final_metrics = evaluate(y_test.to_numpy(), y_pred_final)
print("=== FINAL MODEL PERFORMANCE ===")
for k, v in final_metrics.items():
    print(f"{k:10s}: {v:,.4f}" if isinstance(v, float) else f"{k:10s}: {v}")
""")

code("""\
fig, axes = plt.subplots(1, 2, figsize=(13,5))
axes[0].scatter(y_test, y_pred_final, alpha=0.4, s=20, color='#4C72B0')
lims = [min(y_test.min(), y_pred_final.min()), max(y_test.max(), y_pred_final.max())]
axes[0].plot(lims, lims, 'r--', lw=2, label='Perfect prediction')
axes[0].set_xlabel('Actual Sale Price (USD)')
axes[0].set_ylabel('Predicted Sale Price (USD)')
axes[0].set_title('Actual vs. Predicted Price')
axes[0].legend()

residuals = y_test.to_numpy() - y_pred_final
sns.histplot(residuals, bins=40, kde=True, ax=axes[1], color='#DD8452')
axes[1].axvline(0, color='r', linestyle='--')
axes[1].set_title('Residual Distribution')
axes[1].set_xlabel('Residual (Actual - Predicted) USD')
plt.tight_layout()
plt.savefig('images/actual_vs_predicted.png', dpi=110)
plt.show()
""")

code("""\
try:
    ohe = best_pipeline.named_steps['prep'].named_transformers_['cat']
    cat_names = list(ohe.get_feature_names_out(MODEL_FEATURES_CATEGORICAL))
    all_names = MODEL_FEATURES_NUMERIC + cat_names
    model_step = best_pipeline.named_steps['model']

    if hasattr(model_step, 'feature_importances_'):
        importances = model_step.feature_importances_
    elif hasattr(model_step, 'named_estimators_'):
        member_importances = [est.feature_importances_ for est in model_step.named_estimators_.values()
                               if hasattr(est, 'feature_importances_')]
        importances = np.mean(member_importances, axis=0)
    else:
        raise AttributeError

    fi_df = pd.DataFrame({'feature': all_names, 'importance': importances}) \\
              .sort_values('importance', ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(8,7))
    sns.barplot(data=fi_df, x='importance', y='feature', ax=ax, palette='viridis')
    ax.set_title(f'Top Feature Importances ({best_name_final})')
    plt.tight_layout()
    plt.savefig('images/feature_importance.png', dpi=110)
    plt.show()
    fi_df
except AttributeError:
    print('Selected model has no feature_importances_ attribute.')
""")

md("## 9. Save the Trained Model")

code("""\
import joblib, json

joblib.dump(best_pipeline, 'models/house_price_model.pkl')

metadata = {
    'best_model': best_name_final,
    'all_results': results,
    'final_metrics': final_metrics,
    'n_train': len(X_train),
    'n_test': len(X_test),
}
with open('models/metrics.json', 'w') as f:
    json.dump(metadata, f, indent=2, default=float)

print('Saved models/house_price_model.pkl and models/metrics.json')
""")

md("""\
## 10. Prediction Interface -- Demo
""")

code("""\
from predict import predict_price

sample_properties = [
    {
        'Neighborhood': 'NridgHt', 'MSZoning': 'RL', 'HouseStyle': '2Story', 'BldgType': '1Fam',
        'CentralAir': 'Y', 'KitchenQual': 'Ex', 'ExterQual': 'Ex', 'BsmtQual': 'Ex',
        'GrLivArea': 2200, 'LotArea': 10000, 'BedroomAbvGr': 4,
        'FullBath': 2, 'HalfBath': 1, 'OverallQual': 9, 'OverallCond': 5,
        'YearBuilt': 2005, 'YrSold': 2009, 'GarageCars': 3,
        'TotalBsmtSF': 1100, '1stFlrSF': 1100, '2ndFlrSF': 1100,
        'Fireplaces': 1, 'TotRmsAbvGrd': 9,
    },
    {
        'Neighborhood': 'OldTown', 'MSZoning': 'RM', 'HouseStyle': '1Story', 'BldgType': '1Fam',
        'CentralAir': 'N', 'KitchenQual': 'Fa', 'ExterQual': 'Fa', 'BsmtQual': 'Fa',
        'GrLivArea': 900, 'LotArea': 5000, 'BedroomAbvGr': 2,
        'FullBath': 1, 'HalfBath': 0, 'OverallQual': 4, 'OverallCond': 5,
        'YearBuilt': 1930, 'YrSold': 2007, 'GarageCars': 0,
        'TotalBsmtSF': 700, '1stFlrSF': 900, '2ndFlrSF': 0,
        'Fireplaces': 0, 'TotRmsAbvGrd': 5,
    },
    {
        'Neighborhood': 'CollgCr', 'MSZoning': 'RL', 'HouseStyle': '2Story', 'BldgType': '1Fam',
        'CentralAir': 'Y', 'KitchenQual': 'Gd', 'ExterQual': 'Gd', 'BsmtQual': 'Gd',
        'GrLivArea': 1710, 'LotArea': 8450, 'BedroomAbvGr': 3,
        'FullBath': 2, 'HalfBath': 1, 'OverallQual': 7, 'OverallCond': 5,
        'YearBuilt': 2003, 'YrSold': 2008, 'GarageCars': 2,
        'TotalBsmtSF': 856, '1stFlrSF': 856, '2ndFlrSF': 854,
        'Fireplaces': 0, 'TotRmsAbvGrd': 8,
    },
]

for prop in sample_properties:
    price = predict_price(prop)
    print(f"{prop['Neighborhood']:10s} | {prop['GrLivArea']}sqft, {prop['BedroomAbvGr']}bd, "
          f"qual={prop['OverallQual']} -> Predicted price: \\${price:,.0f}")
""")

md("""\
## Summary

| Step | Outcome |
|---|---|
| Data source | Real Ames, Iowa home sales (Kaggle "House Prices" competition data), extended 25-column feature set |
| Data cleaning | Documented outliers removed; domain-aware "NaN means absent" handling for Bsmt/Garage/MasVnr/Fireplace columns; neighborhood-median LotFrontage imputation |
| EDA | Neighborhood, living area, overall quality, kitchen/basement quality are the strongest price drivers |
| Feature engineering | Log-area, total bathrooms, house age, remodel age, total sqft, porch sqft, amenity flags |
| Model selection | Compared up to 6 regressors via 5-fold CV, plus a top-2 voting ensemble |
| Best model | See `final_metrics` above |
| Deliverable | `models/house_price_model.pkl` -- a ready-to-use sklearn Pipeline, also deployed via `api/` to Vercel |

See `reports/model_evaluation_report.md` and `README.md` for the full write-up, and
`public/index.html` for the deployed prediction app (single appraisal, batch CSV
upload, and appraisal history with charts).
""")

nb['cells'] = cells
nb['metadata'] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

with open('notebooks/house_price_prediction.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook written.")
