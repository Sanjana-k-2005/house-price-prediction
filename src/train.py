"""
train.py
--------
Trains and evaluates several regression models for house price prediction,
selects the best performer, and persists the winning pipeline (preprocessing
+ model bundled together via sklearn Pipeline) to models/house_price_model.pkl.

Usage:
    python src/train.py
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from data_loader import save_selected_csv  # loads the EXTENDED feature set now
from preprocessing import (
    MODEL_FEATURES_CATEGORICAL,
    MODEL_FEATURES_NUMERIC,
    TARGET,
    clean_data,
    engineer_features,
    get_model_frame,
)

RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), MODEL_FEATURES_NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), MODEL_FEATURES_CATEGORICAL),
        ]
    )


def evaluate(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE_%": mape}


def main():
    parser = argparse.ArgumentParser(description="Train the house price model.")
    parser.add_argument("--skip-xgboost", action="store_true",
                         help="Exclude XGBoost from candidates (used for the Vercel deployment "
                              "build, since XGBoost's compiled binary pushes the serverless "
                              "function bundle over Vercel's 500MB limit).")
    parser.add_argument("--output-model", default="models/house_price_model.pkl")
    parser.add_argument("--output-metrics", default="models/metrics.json")
    args = parser.parse_args()

    print("=== 1. Load data ===")
    raw_df = save_selected_csv("data/housing_raw.csv")

    print("\n=== 2. Clean ===")
    clean_df = clean_data(raw_df)
    clean_df.to_csv("data/housing_clean.csv", index=False)

    print("\n=== 3. Feature engineering ===")
    feat_df = engineer_features(clean_df)
    feat_df.to_csv("data/housing_features.csv", index=False)
    model_df = get_model_frame(feat_df)

    X = model_df.drop(columns=[TARGET])
    y = model_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    use_xgboost = HAS_XGBOOST and not args.skip_xgboost
    if args.skip_xgboost:
        print("--skip-xgboost set: excluding XGBoost from candidates (lean/deployment build)")

    candidates = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso": Lasso(alpha=100.0, random_state=RANDOM_STATE, max_iter=5000),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=14, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.08, random_state=RANDOM_STATE
        ),
    }
    if use_xgboost:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE,
            n_jobs=-1, verbosity=0,
        )

    print("\n=== 4. Train & cross-validate candidate models ===")
    results = {}
    fitted_pipelines = {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        t0 = time.time()
        pipe.fit(X_train, y_train)
        fit_time = time.time() - t0

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5,
                                     scoring="r2", n_jobs=-1)
        y_pred = pipe.predict(X_test)
        metrics = evaluate(y_test.to_numpy(), y_pred)
        metrics["CV_R2_mean"] = float(cv_scores.mean())
        metrics["CV_R2_std"] = float(cv_scores.std())
        metrics["fit_time_sec"] = round(fit_time, 2)

        results[name] = metrics
        fitted_pipelines[name] = pipe
        print(f"{name:18s} | Test R2={metrics['R2']:.4f}  RMSE=${metrics['RMSE']:,.0f}  "
              f"MAE=${metrics['MAE']:,.0f}  CV R2={metrics['CV_R2_mean']:.4f}")

    best_name = max(results, key=lambda k: results[k]["R2"])
    print(f"\nBest model by test R2: {best_name}")

    print("\n=== 5. Hyperparameter tuning best model ===")
    if best_name == "RandomForest":
        param_grid = {
            "model__n_estimators": [200, 400],
            "model__max_depth": [10, 16, None],
            "model__min_samples_leaf": [1, 2, 4],
        }
        base_model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    elif best_name == "GradientBoosting":
        param_grid = {
            "model__n_estimators": [200, 400],
            "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.05, 0.08, 0.12],
        }
        base_model = GradientBoostingRegressor(random_state=RANDOM_STATE)
    elif best_name == "XGBoost" and use_xgboost:
        param_grid = {
            "model__n_estimators": [300, 500],
            "model__max_depth": [3, 4, 5],
            "model__learning_rate": [0.03, 0.05, 0.08],
        }
        base_model = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    else:
        param_grid = None
        base_model = None

    if param_grid:
        tuned_pipe = Pipeline([("prep", build_preprocessor()), ("model", base_model)])
        grid = GridSearchCV(tuned_pipe, param_grid, cv=5, scoring="r2", n_jobs=-1)
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        print(f"Best params: {grid.best_params_}")
        y_pred = best_pipe.predict(X_test)
        tuned_metrics = evaluate(y_test.to_numpy(), y_pred)
        print(f"Tuned {best_name} Test R2={tuned_metrics['R2']:.4f}  RMSE=${tuned_metrics['RMSE']:,.0f}")
        if tuned_metrics["R2"] > results[best_name]["R2"]:
            fitted_pipelines[best_name] = best_pipe
            results[f"{best_name}_tuned"] = tuned_metrics
            best_name_final = best_name
        else:
            best_name_final = best_name
    else:
        best_name_final = best_name

    best_pipeline = fitted_pipelines[best_name_final]

    print("\n=== 5b. Ensemble: average the top-2 tree models ===")
    top2_names = sorted(results, key=lambda k: results[k]["R2"], reverse=True)[:2]
    top2_names = [n for n in top2_names if n in candidates]  # exclude "_tuned" pseudo-entries
    if len(top2_names) < 2:
        top2_names = list(candidates.keys())[:2]
    print(f"Ensembling: {top2_names}")
    ensemble_estimators = [(n, candidates[n]) for n in top2_names]
    ensemble_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", VotingRegressor(estimators=ensemble_estimators, n_jobs=-1)),
    ])
    ensemble_pipe.fit(X_train, y_train)
    y_pred_ens = ensemble_pipe.predict(X_test)
    ensemble_metrics = evaluate(y_test.to_numpy(), y_pred_ens)
    results["Ensemble_" + "+".join(top2_names)] = ensemble_metrics
    print(f"Ensemble Test R2={ensemble_metrics['R2']:.4f}  RMSE=${ensemble_metrics['RMSE']:,.0f}")

    if ensemble_metrics["R2"] > results[best_name_final]["R2"]:
        print(f"Ensemble improves on {best_name_final}; using it as the final model")
        best_pipeline = ensemble_pipe
        best_name_final = "Ensemble_" + "+".join(top2_names)
    else:
        print(f"Ensemble did not beat {best_name_final}; keeping {best_name_final}")

    print(f"\n>>> FINAL MODEL SELECTED: {best_name_final} <<<")

    print("\n=== 6. Feature importance (best model, if supported) ===")
    try:
        ohe = best_pipeline.named_steps["prep"].named_transformers_["cat"]
        cat_names = list(ohe.get_feature_names_out(MODEL_FEATURES_CATEGORICAL))
        all_feature_names = MODEL_FEATURES_NUMERIC + cat_names
        model_step = best_pipeline.named_steps["model"]

        if hasattr(model_step, "feature_importances_"):
            importances = model_step.feature_importances_
        elif hasattr(model_step, "named_estimators_"):
            # VotingRegressor: average feature_importances_ across members that have it
            member_importances = [
                est.feature_importances_ for est in model_step.named_estimators_.values()
                if hasattr(est, "feature_importances_")
            ]
            if not member_importances:
                raise AttributeError("no ensemble member exposes feature_importances_")
            importances = np.mean(member_importances, axis=0)
        else:
            raise AttributeError("model has no feature_importances_")

        fi = sorted(zip(all_feature_names, importances), key=lambda t: -t[1])
        for feat, imp in fi[:12]:
            print(f"  {feat:25s} {imp:.4f}")
        feature_importance = [{"feature": f, "importance": float(i)} for f, i in fi]
    except AttributeError:
        feature_importance = None
        print("  (selected model has no feature_importances_)")

    print("\n=== 7. Persist model & metrics ===")
    joblib.dump(best_pipeline, args.output_model)
    metadata = {
        "best_model": best_name_final,
        "all_results": results,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features_numeric": MODEL_FEATURES_NUMERIC,
        "features_categorical": MODEL_FEATURES_CATEGORICAL,
        "feature_importance": feature_importance,
        "used_xgboost": use_xgboost,
    }
    with open(args.output_metrics, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved {args.output_model} and {args.output_metrics}")

    return metadata


if __name__ == "__main__":
    main()
