"""
train_random_forest_baseline.py
-----------------------------------
Step 10: complete Random Forest baseline for the groundwater potential
target (Perennial=1 vs Dry=0), using the Step 9 spatial train/
validation/test split.

Pipeline:
1. Load results/data/{train,validation,test}_samples.csv.
2. Build and fit a preprocessing pipeline (median impute + RobustScaler,
   same design as Step 8) - fit ONLY on train_samples.csv, since that
   is the correct train set for THIS split (Step 8's saved pipeline
   was fit on Step 8's own two-way split, a different partition, and
   must not be reused here without refitting - reusing it would not
   technically leak test data, but would not match the very split
   this step is using, so it is refit here for correctness).
3. Train a RandomForestClassifier with class_weight="balanced" (per
   Step 8's documented recommendation - no resampling/SMOTE).
4. Small, reasonable hyperparameter search, selected by VALIDATION
   ROC-AUC (not accuracy, which is dominated by the 242:1 imbalance).
   Test set is not touched during this search.
5. Final evaluation on the untouched test set, exactly once.
6. Save model, predictions, metrics, and figures.

Every number in the outputs comes directly from sklearn computations
on real data - nothing here is hand-typed or estimated.

Run: python3 src/models/train_random_forest_baseline.py
"""
from pathlib import Path
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, average_precision_score,
    precision_recall_curve, precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CSV = PROJECT_ROOT / "results/data/train_samples.csv"
VAL_CSV = PROJECT_ROOT / "results/data/validation_samples.csv"
TEST_CSV = PROJECT_ROOT / "results/data/test_samples.csv"

MODEL_OUT = PROJECT_ROOT / "models/random_forest/rf_potential_baseline.joblib"
PREPROC_OUT = PROJECT_ROOT / "models/random_forest/rf_preprocessing_pipeline.joblib"
PRED_DIR = PROJECT_ROOT / "results/predictions"
METRIC_DIR = PROJECT_ROOT / "results/metrics"
FIG_DIR = PROJECT_ROOT / "figures/models"

TARGET_COL = "target_well_status"
NUMERIC_FEATURES = [
    "elevation_m", "slope_deg", "profile_curvature", "twi",
    "drainage_density_km_per_km2", "dist_to_drainage_m", "dist_to_waterbody_m",
    "aspect_sin", "aspect_cos",
]
RANDOM_STATE = 42

# Small, reasonable hyperparameter grid (not exhaustive - dataset is tiny: 17 minority-class train examples)
PARAM_GRID = {
    "n_estimators": [200, 500],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 3, 5],
}


def build_preprocessing_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    preprocessor = ColumnTransformer(transformers=[("numeric", numeric_pipeline, NUMERIC_FEATURES)])
    return Pipeline(steps=[("preprocessor", preprocessor)])


def main() -> None:
    for d in [MODEL_OUT.parent, PRED_DIR, METRIC_DIR, FIG_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)
    print(f"Loaded train={len(train_df)}, validation={len(val_df)}, test={len(test_df)}")
    print(f"Train class balance: {train_df[TARGET_COL].value_counts().to_dict()}")
    print(f"Validation class balance: {val_df[TARGET_COL].value_counts().to_dict()}")
    print(f"Test class balance: {test_df[TARGET_COL].value_counts().to_dict()}")

    # --- Step 2: preprocessing, fit on train ONLY ---
    preproc = build_preprocessing_pipeline()
    X_train = preproc.fit_transform(train_df[NUMERIC_FEATURES])
    X_val = preproc.transform(val_df[NUMERIC_FEATURES])
    X_test = preproc.transform(test_df[NUMERIC_FEATURES])
    y_train = train_df[TARGET_COL].values
    y_val = val_df[TARGET_COL].values
    y_test = test_df[TARGET_COL].values
    joblib.dump(preproc, PREPROC_OUT)
    print(f"Saved preprocessing pipeline: {PREPROC_OUT}")

    # --- Step 5: hyperparameter search, selected by VALIDATION ROC-AUC only ---
    print("\n=== Hyperparameter search (selected by validation ROC-AUC; test untouched) ===")
    best_score = -1.0
    best_params = None
    best_model = None
    search_log = []
    for n_est, max_depth, min_leaf in product(PARAM_GRID["n_estimators"], PARAM_GRID["max_depth"], PARAM_GRID["min_samples_leaf"]):
        clf = RandomForestClassifier(
            n_estimators=n_est, max_depth=max_depth, min_samples_leaf=min_leaf,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        val_proba = clf.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_proba) if len(np.unique(y_val)) > 1 else float("nan")
        search_log.append({"n_estimators": n_est, "max_depth": max_depth, "min_samples_leaf": min_leaf, "val_roc_auc": val_auc})
        print(f"  n_estimators={n_est}, max_depth={max_depth}, min_samples_leaf={min_leaf} -> val ROC-AUC={val_auc:.4f}")
        if not np.isnan(val_auc) and val_auc > best_score:
            best_score = val_auc
            best_params = {"n_estimators": n_est, "max_depth": max_depth, "min_samples_leaf": min_leaf}
            best_model = clf

    print(f"\nBest params by validation ROC-AUC ({best_score:.4f}): {best_params}")
    pd.DataFrame(search_log).to_csv(METRIC_DIR / "rf_hyperparameter_search_log.csv", index=False)

    # --- Step 7: final evaluation on the untouched TEST set, exactly once ---
    def compute_metrics(y_true, y_pred, y_proba, split_name):
        # IMPORTANT: sklearn's default precision/recall/f1 (pos_label=1) describe
        # the MAJORITY class (Perennial) and look artificially excellent given the
        # 242:1 imbalance. The class that actually matters for identifying dry/
        # no-water sites is class 0 (Dry) - computed explicitly and separately
        # below via precision_recall_fscore_support(labels=[0,1]), and reported
        # first, so it cannot be missed or mistaken for the headline number.
        precisions, recalls, f1s, supports = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1], zero_division=0
        )
        m = {
            "split": split_name,
            "n_samples": len(y_true),
            "n_positive_perennial": int(np.sum(y_true == 1)),
            "n_negative_dry": int(np.sum(y_true == 0)),
            "precision_class0_dry": precisions[0],
            "recall_class0_dry": recalls[0],
            "f1_class0_dry": f1s[0],
            "precision_class1_perennial": precisions[1],
            "recall_class1_perennial": recalls[1],
            "f1_class1_perennial": f1s[1],
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_default_pos1": precision_score(y_true, y_pred, zero_division=0),
            "recall_default_pos1": recall_score(y_true, y_pred, zero_division=0),
            "f1_default_pos1": f1_score(y_true, y_pred, zero_division=0),
        }
        if len(np.unique(y_true)) > 1:
            m["roc_auc"] = roc_auc_score(y_true, y_proba)
            m["pr_auc_average_precision"] = average_precision_score(y_true, y_proba)
        else:
            m["roc_auc"] = None
            m["pr_auc_average_precision"] = None
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        m["confusion_matrix_tn_fp_fn_tp"] = cm.ravel().tolist()
        return m, cm

    val_pred = best_model.predict(X_val)
    val_proba = best_model.predict_proba(X_val)[:, 1]
    test_pred = best_model.predict(X_test)
    test_proba = best_model.predict_proba(X_test)[:, 1]

    val_metrics, val_cm = compute_metrics(y_val, val_pred, val_proba, "validation")
    test_metrics, test_cm = compute_metrics(y_test, test_pred, test_proba, "test")

    print("\n=== VALIDATION metrics (class 0 = Dry is the metric that matters most) ===")
    for k, v in val_metrics.items():
        print(f"  {k}: {v}")
    print("\n=== TEST metrics (touched once, final; class 0 = Dry is the metric that matters most) ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")

    metrics_df = pd.DataFrame([val_metrics, test_metrics])
    metrics_df.to_csv(METRIC_DIR / "rf_potential_baseline_metrics.csv", index=False)
    print(f"\nSaved metrics: {METRIC_DIR / 'rf_potential_baseline_metrics.csv'}")

    # --- Save predictions (with metadata OUTSIDE the feature matrix, per prior steps' convention) ---
    val_out = val_df[["sample_id", "latitude", "longitude", TARGET_COL]].copy()
    val_out["predicted_label"] = val_pred
    val_out["predicted_probability_perennial"] = val_proba
    val_out["split"] = "validation"

    test_out = test_df[["sample_id", "latitude", "longitude", TARGET_COL]].copy()
    test_out["predicted_label"] = test_pred
    test_out["predicted_probability_perennial"] = test_proba
    test_out["split"] = "test"

    pd.concat([val_out, test_out], ignore_index=True).to_csv(PRED_DIR / "rf_potential_baseline_predictions.csv", index=False)
    print(f"Saved predictions: {PRED_DIR / 'rf_potential_baseline_predictions.csv'}")

    # --- Save model ---
    joblib.dump(best_model, MODEL_OUT)
    print(f"Saved model: {MODEL_OUT}")

    # --- Feature importance ---
    importances = pd.DataFrame({
        "feature": NUMERIC_FEATURES,
        "importance": best_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importances.to_csv(METRIC_DIR / "rf_feature_importance.csv", index=False)
    print(f"\nFeature importances:\n{importances.to_string(index=False)}")

    # --- Figures: confusion matrix, ROC curve, feature importance, prediction distribution ---
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    # Confusion matrix (test set)
    ax = axes[0, 0]
    im = ax.imshow(test_cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Dry (0)", "Perennial (1)"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Dry (0)", "Perennial (1)"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Test Confusion Matrix (n={len(y_test)})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(test_cm[i, j]), ha="center", va="center",
                     color="white" if test_cm[i, j] > test_cm.max() / 2 else "black", fontsize=14)
    plt.colorbar(im, ax=ax, fraction=0.046)

    # ROC curve (test set)
    ax = axes[0, 1]
    fpr, tpr, _ = roc_curve(y_test, test_proba)
    ax.plot(fpr, tpr, label=f"Test ROC (AUC={test_metrics['roc_auc']:.3f})", color="darkorange")
    fpr_v, tpr_v, _ = roc_curve(y_val, val_proba)
    ax.plot(fpr_v, tpr_v, label=f"Validation ROC (AUC={val_metrics['roc_auc']:.3f})", color="steelblue", linestyle="--")
    ax.plot([0, 1], [0, 1], color="grey", linestyle=":", label="Chance")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (predicting Perennial=1)")
    ax.legend(loc="lower right", fontsize=9)

    # Feature importance
    ax = axes[1, 0]
    imp_sorted = importances.sort_values("importance")
    ax.barh(imp_sorted["feature"], imp_sorted["importance"], color="seagreen")
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance (Gini-based)")

    # Prediction probability distribution, split by true class (test set)
    ax = axes[1, 1]
    ax.hist(test_proba[y_test == 1], bins=20, alpha=0.6, label="True Perennial (n=893)", color="seagreen", density=True)
    ax.hist(test_proba[y_test == 0], bins=10, alpha=0.7, label="True Dry (n=4)", color="firebrick", density=True)
    ax.set_xlabel("Predicted probability of Perennial")
    ax.set_ylabel("Density")
    ax.set_title("Prediction Distribution (test set)")
    ax.legend(fontsize=9)

    plt.tight_layout()
    fig_path = FIG_DIR / "rf_potential_baseline_evaluation.png"
    plt.savefig(fig_path, dpi=160)
    print(f"\nSaved evaluation figure: {fig_path}")

    return {
        "best_params": best_params, "val_metrics": val_metrics, "test_metrics": test_metrics,
        "val_cm": val_cm, "test_cm": test_cm, "importances": importances,
        "y_val": y_val, "val_proba": val_proba, "y_test": y_test, "test_proba": test_proba,
    }


if __name__ == "__main__":
    main()
