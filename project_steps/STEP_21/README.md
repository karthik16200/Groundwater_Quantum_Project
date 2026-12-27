# Step 21 — Explainability, uncertainty and sensitivity

## Purpose and implementation

Analyzed saved model explanations, spatial variation, model disagreement, and feature-group sensitivity.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/validation/step21_explainability.py`](../../src/validation/step21_explainability.py)
- [`src/validation/step21_sensitivity.py`](../../src/validation/step21_sensitivity.py)
- [`src/validation/step21_uncertainty.py`](../../src/validation/step21_uncertainty.py)

## Verified state and interpretation

Distance to waterbody can dominate; architecture differences and location confounding prevent causal interpretation.

## Main evidence

- [`outputs/metrics/step21_cnn_channel_importance.csv`](../../outputs/metrics/step21_cnn_channel_importance.csv)
- [`outputs/metrics/step21_feature_group_sensitivity.csv`](../../outputs/metrics/step21_feature_group_sensitivity.csv)
- [`outputs/metrics/step21_fold_variation.csv`](../../outputs/metrics/step21_fold_variation.csv)
- [`outputs/metrics/step21_model_prediction_correlation.csv`](../../outputs/metrics/step21_model_prediction_correlation.csv)
- [`outputs/metrics/step21_rf_importance_consolidated.csv`](../../outputs/metrics/step21_rf_importance_consolidated.csv)
- [`outputs/metrics/step21_rf_tree_sd.csv`](../../outputs/metrics/step21_rf_tree_sd.csv)
- [`outputs/metrics/step21_sensitivity_unavailable_groups.json`](../../outputs/metrics/step21_sensitivity_unavailable_groups.json)
- [`outputs/metrics/step21_shap_mean_abs_rf.csv`](../../outputs/metrics/step21_shap_mean_abs_rf.csv)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
