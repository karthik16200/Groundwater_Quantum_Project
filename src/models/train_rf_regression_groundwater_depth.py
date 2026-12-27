"""
train_rf_regression_groundwater_depth.py
--------------------------------------------
A genuinely new capability: regression on REAL measured groundwater
depth-to-water (CGWB monitoring stations, 1996-2017), now that real
level/depth data has been obtained (see DATA_INVENTORY.csv,
TARGET_METHODOLOGY.md). This supersedes nothing - the original
Perennial/Dry well-status classification (Steps 6, 10, 11) remains
fully intact and unchanged; this is an ADDITIONAL, better-grounded
target made possible by the newly acquired data.

Target: latest_depth_to_water_m (meters below ground level; smaller
= shallower/wetter, larger = deeper/drier) - a real, continuously
measured physical quantity, not a proxy.

Sample size caveat (stated up front, not discovered after training):
only 201 real monitoring stations exist in this district. This is
small for a spatial regression model - reported metrics should be
read with that in mind, exactly as the classification models' 4-example
minority test set required caution in Steps 10-11.

Run: python3 src/models/train_rf_regression_groundwater_depth.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_CSV = PROJECT_ROOT / "data/processed/groundwater_depth_regression_dataset_split.csv"
MODEL_DIR = PROJECT_ROOT / "models/random_forest"
RESULTS_DIR = PROJECT_ROOT / "results/metrics"
PRED_DIR = PROJECT_ROOT / "results/predictions"
FIG_DIR = PROJECT_ROOT / "figures/models"

TARGET_COL = "latest_depth_to_water_m"
NUMERIC_FEATURES = [
    "elevation_m", "slope_deg", "profile_curvature", "twi",
    "drainage_density_km_per_km2", "dist_to_drainage_m", "dist_to_waterbody_m",
    "aspect_sin", "aspect_cos",
]
RANDOM_STATE = 42


def build_pipeline():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())])
    return Pipeline([("preprocessor", ColumnTransformer([("numeric", numeric, NUMERIC_FEATURES)]))])


def main():
    for d in [MODEL_DIR, RESULTS_DIR, PRED_DIR, FIG_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(IN_CSV)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Train={len(train_df)}, Validation={len(val_df)}, Test={len(test_df)} (n=201 total real CGWB stations)")

    preproc = build_pipeline()
    X_train = preproc.fit_transform(train_df[NUMERIC_FEATURES])
    X_val = preproc.transform(val_df[NUMERIC_FEATURES])
    X_test = preproc.transform(test_df[NUMERIC_FEATURES])
    y_train = train_df[TARGET_COL].values
    y_val = val_df[TARGET_COL].values
    y_test = test_df[TARGET_COL].values
    joblib.dump(preproc, MODEL_DIR / "rf_regression_preprocessing_pipeline.joblib")

    # Small hyperparameter grid, selected by validation R^2 (test untouched)
    from itertools import product
    grid = {"n_estimators": [200, 500], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 3, 5]}
    best_r2 = -np.inf
    best_model = None
    best_params = None
    log = []
    for n_est, depth, leaf in product(grid["n_estimators"], grid["max_depth"], grid["min_samples_leaf"]):
        m = RandomForestRegressor(n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf, random_state=RANDOM_STATE, n_jobs=-1)
        m.fit(X_train, y_train)
        val_pred = m.predict(X_val)
        r2 = r2_score(y_val, val_pred)
        log.append({"n_estimators": n_est, "max_depth": depth, "min_samples_leaf": leaf, "val_r2": r2})
        if r2 > best_r2:
            best_r2, best_model, best_params = r2, m, {"n_estimators": n_est, "max_depth": depth, "min_samples_leaf": leaf}
    print(f"Best params (by validation R2={best_r2:.4f}): {best_params}")
    pd.DataFrame(log).to_csv(RESULTS_DIR / "rf_regression_hyperparameter_search_log.csv", index=False)

    def metrics(y_true, y_pred, split_name):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        print(f"[{split_name}] n={len(y_true)} MAE={mae:.3f}m RMSE={rmse:.3f}m R2={r2:.4f}")
        return {"split": split_name, "n": len(y_true), "mae_m": mae, "rmse_m": rmse, "r2": r2}

    val_pred = best_model.predict(X_val)
    test_pred = best_model.predict(X_test)
    rows = [metrics(y_val, val_pred, "validation"), metrics(y_test, test_pred, "test")]

    # Naive baseline: always predict the TRAIN mean (sanity check, like the majority-class baseline)
    baseline_pred_val = np.full_like(y_val, y_train.mean())
    baseline_pred_test = np.full_like(y_test, y_train.mean())
    rows.append({**metrics(y_val, baseline_pred_val, "validation_MEAN_BASELINE"), "model": "mean_baseline"})
    rows.append({**metrics(y_test, baseline_pred_test, "test_MEAN_BASELINE"), "model": "mean_baseline"})

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "rf_regression_metrics.csv", index=False)

    val_out = val_df[["sample_id", "latitude", "longitude", TARGET_COL]].copy()
    val_out["predicted_depth_m"] = val_pred
    val_out["split"] = "validation"
    test_out = test_df[["sample_id", "latitude", "longitude", TARGET_COL]].copy()
    test_out["predicted_depth_m"] = test_pred
    test_out["split"] = "test"
    pd.concat([val_out, test_out], ignore_index=True).to_csv(PRED_DIR / "rf_regression_predictions.csv", index=False)

    joblib.dump(best_model, MODEL_DIR / "rf_regression_groundwater_depth.joblib")

    importances = pd.DataFrame({"feature": NUMERIC_FEATURES, "importance": best_model.feature_importances_}).sort_values("importance", ascending=False)
    importances.to_csv(RESULTS_DIR / "rf_regression_feature_importance.csv", index=False)
    print(f"\nFeature importances:\n{importances.to_string(index=False)}")

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].scatter(y_test, test_pred, alpha=0.7)
    lims = [min(y_test.min(), test_pred.min()), max(y_test.max(), test_pred.max())]
    axes[0].plot(lims, lims, 'r--', label='Perfect prediction')
    axes[0].set_xlabel("Actual depth to water (m)"); axes[0].set_ylabel("Predicted depth to water (m)")
    axes[0].set_title(f"Test set: Predicted vs Actual (n={len(y_test)})"); axes[0].legend()

    residuals = test_pred - y_test
    axes[1].scatter(test_pred, residuals, alpha=0.7)
    axes[1].axhline(0, color='r', linestyle='--')
    axes[1].set_xlabel("Predicted depth (m)"); axes[1].set_ylabel("Residual (predicted - actual, m)")
    axes[1].set_title("Residual plot (test)")

    imp_sorted = importances.sort_values("importance")
    axes[2].barh(imp_sorted["feature"], imp_sorted["importance"], color='teal')
    axes[2].set_title("Feature importance"); axes[2].set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "rf_regression_groundwater_depth_evaluation.png", dpi=160)
    print(f"Saved figure: {FIG_DIR / 'rf_regression_groundwater_depth_evaluation.png'}")


if __name__ == "__main__":
    main()
