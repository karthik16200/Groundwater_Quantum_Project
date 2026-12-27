"""
train_random_forest_potential.py
------------------------------------
Step 10: first actual model training in this project - a baseline
Random Forest classifier for the groundwater potential target
(Perennial vs Dry, from Step 6/7/9).

Design, following every guarantee stated in Steps 8-9:
- Preprocessing (median imputation + RobustScaler) is fit ONLY on
  results/data/train_samples.csv, never on validation or test.
- class_weight="balanced" is used instead of any resampling (SMOTE),
  per Step 8's documented decision against fabricating groundwater
  observations.
- results/data/test_samples.csv is NOT loaded or touched anywhere in
  this script - it is reserved for a final, one-time evaluation after
  model selection is complete (not yet - this is a baseline, not the
  final model).
- Evaluated on results/data/validation_samples.csv only.
- Given only 4 real Dry examples in validation, single-run metrics on
  the minority class are treated as illustrative, not definitive -
  stated explicitly in the printed output and the report.

Run: python3 src/models/train_random_forest_potential.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CSV = PROJECT_ROOT / "results/data/train_samples.csv"
VAL_CSV = PROJECT_ROOT / "results/data/validation_samples.csv"
MODEL_OUT = PROJECT_ROOT / "models/random_forest/potential_rf_baseline.joblib"
PREDICTIONS_OUT = PROJECT_ROOT / "results/predictions/potential_rf_baseline_validation_predictions.csv"
METRICS_OUT = PROJECT_ROOT / "results/metrics/potential_rf_baseline_metrics.csv"

NUMERIC_FEATURES = [
    "elevation_m", "slope_deg", "profile_curvature", "twi",
    "drainage_density_km_per_km2", "dist_to_drainage_m", "dist_to_waterbody_m",
    "aspect_sin", "aspect_cos",
]
TARGET_COL = "target_well_status"
RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]), NUMERIC_FEATURES),
    ])
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def main() -> None:
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    print(f"Train: {len(train_df)} rows ({(train_df[TARGET_COL]==0).sum()} Dry, {(train_df[TARGET_COL]==1).sum()} Perennial)")
    print(f"Validation: {len(val_df)} rows ({(val_df[TARGET_COL]==0).sum()} Dry, {(val_df[TARGET_COL]==1).sum()} Perennial)")
    print("NOTE: test_samples.csv is NOT loaded in this script - reserved for final evaluation only.\n")

    X_train = train_df[NUMERIC_FEATURES]
    y_train = train_df[TARGET_COL]
    X_val = val_df[NUMERIC_FEATURES]
    y_val = val_df[TARGET_COL]

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)  # preprocessing + RF both fit on train only
    print("Model fit complete (RandomForestClassifier, n_estimators=300, class_weight='balanced').")

    y_val_pred = pipeline.predict(X_val)
    y_val_proba = pipeline.predict_proba(X_val)[:, 1]

    acc = accuracy_score(y_val, y_val_pred)
    prec = precision_score(y_val, y_val_pred, pos_label=0, zero_division=0)  # precision for Dry (minority)
    rec = recall_score(y_val, y_val_pred, pos_label=0, zero_division=0)      # recall for Dry (minority)
    f1 = f1_score(y_val, y_val_pred, pos_label=0, zero_division=0)
    try:
        auc = roc_auc_score(y_val, y_val_proba)
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y_val, y_val_pred, labels=[0, 1])

    print(f"\n=== Validation metrics (n={len(y_val)}, only {(y_val==0).sum()} real Dry examples) ===")
    print(f"Overall accuracy: {acc:.4f}  (WARNING: dominated by the 775-Perennial majority - not the informative number here)")
    print(f"Dry-class precision: {prec:.4f}, recall: {rec:.4f}, F1: {f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Confusion matrix [rows=true, cols=pred] labels=[Dry=0, Perennial=1]:\n{cm}")
    print("\nFull classification report:")
    print(classification_report(y_val, y_val_pred, target_names=["Dry", "Perennial"], zero_division=0))

    # Feature importances (real, from the fitted model - not asserted)
    feat_importances = pipeline.named_steps["classifier"].feature_importances_
    importance_df = pd.DataFrame({"feature": NUMERIC_FEATURES, "importance": feat_importances}).sort_values(
        "importance", ascending=False
    )
    print("Feature importances:")
    print(importance_df.to_string(index=False))

    # Save predictions (with sample_id/lat/lon preserved outside the feature matrix)
    pred_out = val_df[["sample_id", "latitude", "longitude", TARGET_COL]].copy()
    pred_out["predicted_label"] = y_val_pred
    pred_out["predicted_probability_perennial"] = y_val_proba
    PREDICTIONS_OUT.parent.mkdir(parents=True, exist_ok=True)
    pred_out.to_csv(PREDICTIONS_OUT, index=False)
    print(f"\nSaved validation predictions: {PREDICTIONS_OUT}")

    metrics_row = pd.DataFrame([{
        "model": "RandomForest_baseline", "split": "validation",
        "n_samples": len(y_val), "n_dry": int((y_val == 0).sum()), "n_perennial": int((y_val == 1).sum()),
        "accuracy": acc, "dry_precision": prec, "dry_recall": rec, "dry_f1": f1, "roc_auc": auc,
        "cm_dry_as_dry": int(cm[0, 0]), "cm_dry_as_perennial": int(cm[0, 1]),
        "cm_perennial_as_dry": int(cm[1, 0]), "cm_perennial_as_perennial": int(cm[1, 1]),
    }])
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    metrics_row.to_csv(METRICS_OUT, index=False)
    importance_df.to_csv(str(METRICS_OUT).replace(".csv", "_feature_importance.csv"), index=False)
    print(f"Saved metrics: {METRICS_OUT}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_OUT)
    print(f"Saved fitted model pipeline: {MODEL_OUT}")


if __name__ == "__main__":
    main()
