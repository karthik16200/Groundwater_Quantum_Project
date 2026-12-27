"""
build_potential_preprocessing_pipeline.py
---------------------------------------------
Step 8: builds, fits, and tests a reproducible sklearn preprocessing
pipeline for groundwater_potential_dataset_split.csv.

Design decisions (all documented in reports/preprocessing_report.md):
- latitude, longitude, sample_id (and block/split bookkeeping columns)
  are kept OUT of the feature matrix entirely - preserved as separate
  metadata arrays.
- Numeric features: SimpleImputer(median) -> RobustScaler. Median/IQR
  based scaling was chosen (over StandardScaler) BECAUSE Step 7 found
  real outliers (up to ~1.8% of rows per feature) that are genuine
  terrain values, not errors, and must not be removed (per earlier
  instructions) - RobustScaler reduces their influence on the scale
  of other features without deleting them.
- No categorical features exist in the real feature set (no soil/
  geology/LULC data obtained yet - see MISSING_DATA.md). The
  ColumnTransformer is still built with an (empty) categorical branch
  so it is ready to extend once such data exists, rather than
  requiring a rewrite.
- raw aspect_deg is dropped from the feature matrix in favor of
  aspect_sin/aspect_cos (already engineered in Step 7) to avoid
  feeding the same circular information twice in incompatible forms.
- Class imbalance (242:1 across the full dataset) is NOT corrected by
  resampling (e.g. SMOTE). Synthesizing interpolated feature vectors
  for the 25 real Dry wells would create fictitious groundwater
  observations, which conflicts with this project's explicit rule
  against fabricating groundwater data. class_weight='balanced' is
  documented as the recommended handling at the future model-training
  stage (not yet started) instead.
- The pipeline is fit ONLY on the train split; the test split is only
  ever .transform()-ed, never seen during fitting.

Run: python3 src/preprocessing/build_potential_preprocessing_pipeline.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_CSV = PROJECT_ROOT / "data/processed/groundwater_potential_dataset_split.csv"
PIPELINE_OUT = PROJECT_ROOT / "models/preprocessing/potential_preprocessing_pipeline.joblib"
TRANSFORMED_TRAIN_OUT = PROJECT_ROOT / "data/processed/groundwater_potential_train_transformed.csv"
TRANSFORMED_TEST_OUT = PROJECT_ROOT / "data/processed/groundwater_potential_test_transformed.csv"

METADATA_COLS = ["sample_id", "latitude", "longitude", "source_well_type",
                  "block_lat", "block_lon", "block_id", "split"]
TARGET_COL = "target_well_status"

NUMERIC_FEATURES = [
    "elevation_m", "slope_deg", "profile_curvature", "twi",
    "drainage_density_km_per_km2", "dist_to_drainage_m", "dist_to_waterbody_m",
    "aspect_sin", "aspect_cos",
]
CATEGORICAL_FEATURES: list = []  # none exist yet - see docstring


def build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return Pipeline(steps=[("preprocessor", preprocessor)])


def main() -> None:
    df = pd.read_csv(IN_CSV)

    n_dup = int(df.duplicated(subset=["latitude", "longitude"]).sum())
    n_missing_before = int(df[NUMERIC_FEATURES].isna().sum().sum())
    print(f"Safety re-check: {n_dup} duplicate coordinate rows, {n_missing_before} missing feature values found.")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Train rows: {len(train_df)}, Test rows: {len(test_df)}")

    pipeline = build_pipeline()

    X_train_raw = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    X_test_raw = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    pipeline.fit(X_train_raw)

    X_train = pipeline.transform(X_train_raw)
    X_test = pipeline.transform(X_test_raw)
    print(f"Transformed shapes - train: {X_train.shape}, test: {X_test.shape}")

    feature_names = NUMERIC_FEATURES

    train_out = pd.DataFrame(X_train, columns=feature_names)
    train_out.insert(0, "sample_id", train_df["sample_id"].values)
    train_out.insert(1, "latitude", train_df["latitude"].values)
    train_out.insert(2, "longitude", train_df["longitude"].values)
    train_out[TARGET_COL] = train_df[TARGET_COL].values

    test_out = pd.DataFrame(X_test, columns=feature_names)
    test_out.insert(0, "sample_id", test_df["sample_id"].values)
    test_out.insert(1, "latitude", test_df["latitude"].values)
    test_out.insert(2, "longitude", test_df["longitude"].values)
    test_out[TARGET_COL] = test_df[TARGET_COL].values

    TRANSFORMED_TRAIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(TRANSFORMED_TRAIN_OUT, index=False)
    test_out.to_csv(TRANSFORMED_TEST_OUT, index=False)
    print(f"Saved {TRANSFORMED_TRAIN_OUT}")
    print(f"Saved {TRANSFORMED_TEST_OUT}")

    PIPELINE_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_OUT)
    print(f"Saved fitted pipeline: {PIPELINE_OUT}")

    reloaded = joblib.load(PIPELINE_OUT)
    X_test_reloaded = reloaded.transform(X_test_raw)
    identical = np.allclose(X_test, X_test_reloaded)
    print(f"\nReproducibility test - reloaded pipeline produces identical transform: {identical}")
    assert identical, "Reloaded pipeline output does not match original - reproducibility FAILED"

    print("\nPost-scaling train medians (should be near 0, RobustScaler centers on median):")
    print(pd.DataFrame(X_train, columns=feature_names).median().round(3))


if __name__ == "__main__":
    main()
