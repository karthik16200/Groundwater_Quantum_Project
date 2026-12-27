"""
train_dnn_baseline.py
------------------------
Step 11: DNN for the groundwater potential target (Perennial=1 vs
Dry=0), sized deliberately for this dataset's real constraints - not
a default "deep learning" architecture.

ARCHITECTURE DECISION (documented here and in reports/dnn_report.md):
- Sample count: 4,400 train rows, but only 17 minority (Dry) examples.
  Deep learning conventionally wants thousands of examples PER CLASS;
  we have two orders of magnitude fewer minority examples than that.
- Feature count: 9 real numeric features - a small input dimension
  that does not require large hidden layers to represent.
- Target type: binary classification.
- Class balance: 242:1 - severe.
Consequence: a SMALL, shallow network (2 hidden layers, 16 and 8
units) with dropout is used deliberately, to match capacity to the
real amount of information available (17 minority examples cannot
support a large/deep network without memorizing them). A bigger
network was not tried "to see if it's better" - that would risk
exactly the overfitting the instructions warn against, on a minority
class too small to detect overfitting reliably via validation alone.

Run: python3 src/models/train_dnn_baseline.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_fscore_support, accuracy_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CSV = PROJECT_ROOT / "results/data/train_samples.csv"
VAL_CSV = PROJECT_ROOT / "results/data/validation_samples.csv"
TEST_CSV = PROJECT_ROOT / "results/data/test_samples.csv"

MODEL_DIR = PROJECT_ROOT / "models/dnn"
RESULTS_DIR = PROJECT_ROOT / "results/dnn"
FIG_DIR = PROJECT_ROOT / "figures/models/dnn"

TARGET_COL = "target_well_status"
NUMERIC_FEATURES = [
    "elevation_m", "slope_deg", "profile_curvature", "twi",
    "drainage_density_km_per_km2", "dist_to_drainage_m", "dist_to_waterbody_m",
    "aspect_sin", "aspect_cos",
]
RANDOM_STATE = 42

EXPERIMENTS = [
    {"name": "exp1_baseline",     "hidden": [16, 8],  "dropout": 0.2, "lr": 1e-3},
    {"name": "exp2_more_dropout", "hidden": [16, 8],  "dropout": 0.4, "lr": 1e-3},
    {"name": "exp3_smaller_net",  "hidden": [8],      "dropout": 0.2, "lr": 1e-3},
    {"name": "exp4_lower_lr",     "hidden": [16, 8],  "dropout": 0.2, "lr": 3e-4},
    {"name": "exp5_wider",        "hidden": [32, 16], "dropout": 0.3, "lr": 1e-3},
]


def build_preprocessing_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    return Pipeline(steps=[("preprocessor", ColumnTransformer([("numeric", numeric_pipeline, NUMERIC_FEATURES)]))])


def build_model(n_features, hidden, dropout, lr):
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    inputs = tf.keras.Input(shape=(n_features,), name="features")
    x = inputs
    for i, units in enumerate(hidden):
        x = tf.keras.layers.Dense(units, activation="relu", name=f"hidden_{i+1}")(x)
        if dropout > 0:
            x = tf.keras.layers.Dropout(dropout, name=f"dropout_{i+1}")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc"), "accuracy"],
    )
    return model


def main():
    for d in [MODEL_DIR, RESULTS_DIR, FIG_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)
    print(f"Loaded train={len(train_df)}, validation={len(val_df)}, test={len(test_df)}")
    print(f"Train class balance: {train_df[TARGET_COL].value_counts().to_dict()}")

    preproc = build_preprocessing_pipeline()
    X_train = preproc.fit_transform(train_df[NUMERIC_FEATURES]).astype("float32")
    X_val = preproc.transform(val_df[NUMERIC_FEATURES]).astype("float32")
    X_test = preproc.transform(test_df[NUMERIC_FEATURES]).astype("float32")
    y_train = train_df[TARGET_COL].values.astype("float32")
    y_val = val_df[TARGET_COL].values.astype("float32")
    y_test = test_df[TARGET_COL].values.astype("float32")

    joblib.dump(preproc, MODEL_DIR / "dnn_preprocessing_pipeline.joblib")

    class_weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    print(f"Class weights (balanced): {class_weight_dict}")

    experiment_log = []
    histories = {}
    best_val_auc = -1.0
    best_exp = None
    best_model = None
    best_history = None

    for exp in EXPERIMENTS:
        print(f"\n=== {exp['name']}: hidden={exp['hidden']}, dropout={exp['dropout']}, lr={exp['lr']} ===")
        model = build_model(X_train.shape[1], exp["hidden"], exp["dropout"], exp["lr"])

        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=20, restore_best_weights=True, verbose=0
        )
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=200,
            batch_size=64,
            class_weight=class_weight_dict,
            callbacks=[early_stop],
            verbose=0,
        )
        n_epochs_run = len(history.history["loss"])

        val_proba = model.predict(X_val, verbose=0).ravel()
        val_auc = roc_auc_score(y_val, val_proba)
        val_pred = (val_proba >= 0.5).astype(int)
        _, recalls, _, _ = precision_recall_fscore_support(y_val, val_pred, labels=[0, 1], zero_division=0)

        print(f"  Stopped after {n_epochs_run} epochs. Validation ROC-AUC={val_auc:.4f}, Dry-class recall={recalls[0]:.3f}")

        experiment_log.append({
            "experiment": exp["name"], "hidden_layers": str(exp["hidden"]),
            "dropout": exp["dropout"], "learning_rate": exp["lr"],
            "epochs_run_before_early_stop": n_epochs_run,
            "val_roc_auc": val_auc, "val_recall_class0_dry": recalls[0],
            "final_train_loss": history.history["loss"][-1],
            "final_val_loss": history.history["val_loss"][-1],
        })
        histories[exp["name"]] = history.history

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_exp = exp
            best_model = model
            best_history = history.history

    print(f"\nBest experiment by validation ROC-AUC: {best_exp['name']} (val AUC={best_val_auc:.4f})")
    exp_log_df = pd.DataFrame(experiment_log)
    exp_log_df.to_csv(RESULTS_DIR / "dnn_experiment_log.csv", index=False)
    print(f"Saved experiment log: {RESULTS_DIR / 'dnn_experiment_log.csv'}")

    def compute_metrics(y_true, proba, split_name):
        pred = (proba >= 0.5).astype(int)
        precisions, recalls, f1s, _ = precision_recall_fscore_support(y_true, pred, labels=[0, 1], zero_division=0)
        m = {
            "split": split_name, "n_samples": len(y_true),
            "n_negative_dry": int(np.sum(y_true == 0)), "n_positive_perennial": int(np.sum(y_true == 1)),
            "precision_class0_dry": precisions[0], "recall_class0_dry": recalls[0], "f1_class0_dry": f1s[0],
            "precision_class1_perennial": precisions[1], "recall_class1_perennial": recalls[1], "f1_class1_perennial": f1s[1],
            "accuracy": accuracy_score(y_true, pred),
        }
        if len(np.unique(y_true)) > 1:
            m["roc_auc"] = roc_auc_score(y_true, proba)
            m["pr_auc_average_precision"] = average_precision_score(y_true, proba)
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        m["confusion_matrix_tn_fp_fn_tp"] = cm.ravel().tolist()
        return m, cm, pred

    val_proba_best = best_model.predict(X_val, verbose=0).ravel()
    test_proba_best = best_model.predict(X_test, verbose=0).ravel()
    val_metrics, val_cm, val_pred = compute_metrics(y_val, val_proba_best, "validation")
    test_metrics, test_cm, test_pred = compute_metrics(y_test, test_proba_best, "test")

    print("\n=== VALIDATION metrics (best model) ===")
    for k, v in val_metrics.items():
        print(f"  {k}: {v}")
    print("\n=== TEST metrics (best model, touched once) ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")

    pd.DataFrame([val_metrics, test_metrics]).to_csv(RESULTS_DIR / "dnn_best_model_metrics.csv", index=False)

    val_out = val_df[["sample_id", "latitude", "longitude", TARGET_COL]].copy()
    val_out["predicted_label"] = val_pred
    val_out["predicted_probability_perennial"] = val_proba_best
    val_out["split"] = "validation"
    test_out = test_df[["sample_id", "latitude", "longitude", TARGET_COL]].copy()
    test_out["predicted_label"] = test_pred
    test_out["predicted_probability_perennial"] = test_proba_best
    test_out["split"] = "test"
    pd.concat([val_out, test_out], ignore_index=True).to_csv(RESULTS_DIR / "dnn_predictions.csv", index=False)

    best_model.save(MODEL_DIR / "dnn_potential_best_model.keras")
    print(f"\nSaved best model: {MODEL_DIR / 'dnn_potential_best_model.keras'}")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    ax = axes[0, 0]
    ax.plot(best_history["loss"], label="Train loss")
    ax.plot(best_history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Binary cross-entropy loss")
    ax.set_title(f"Loss curves - {best_exp['name']} ({len(best_history['loss'])} epochs)")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(best_history["auc"], label="Train ROC-AUC")
    ax.plot(best_history["val_auc"], label="Validation ROC-AUC")
    ax.set_xlabel("Epoch"); ax.set_ylabel("ROC-AUC")
    ax.set_title("Training / Validation ROC-AUC")
    ax.legend()

    ax = axes[1, 0]
    im = ax.imshow(test_cm, cmap="Purples")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Dry (0)", "Perennial (1)"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Dry (0)", "Perennial (1)"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Test Confusion Matrix (n={len(y_test)})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(test_cm[i, j]), ha="center", va="center",
                     color="white" if test_cm[i, j] > test_cm.max() / 2 else "black", fontsize=14)
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1, 1]
    ax.hist(test_proba_best[y_test == 1], bins=20, alpha=0.6, label=f"True Perennial (n={int((y_test==1).sum())})", color="mediumpurple", density=True)
    ax.hist(test_proba_best[y_test == 0], bins=10, alpha=0.7, label=f"True Dry (n={int((y_test==0).sum())})", color="firebrick", density=True)
    ax.set_xlabel("Predicted probability of Perennial"); ax.set_ylabel("Density")
    ax.set_title("Prediction Distribution (test set)")
    ax.legend(fontsize=9)

    plt.tight_layout()
    fig_path = FIG_DIR / "dnn_best_model_evaluation.png"
    plt.savefig(fig_path, dpi=160)
    print(f"Saved evaluation figure: {fig_path}")

    fig2, ax2 = plt.subplots(1, 2, figsize=(13, 5))
    for name, h in histories.items():
        ax2[0].plot(h["val_loss"], label=name)
        ax2[1].plot(h["val_auc"], label=name)
    ax2[0].set_title("Validation loss, all experiments"); ax2[0].set_xlabel("Epoch"); ax2[0].legend(fontsize=8)
    ax2[1].set_title("Validation ROC-AUC, all experiments"); ax2[1].set_xlabel("Epoch"); ax2[1].legend(fontsize=8)
    plt.tight_layout()
    fig2_path = FIG_DIR / "dnn_all_experiments_comparison.png"
    plt.savefig(fig2_path, dpi=160)
    print(f"Saved experiment comparison figure: {fig2_path}")


if __name__ == "__main__":
    main()
