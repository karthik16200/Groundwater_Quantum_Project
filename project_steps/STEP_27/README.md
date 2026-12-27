# Step 27 — Extended model benchmarking

## Purpose and implementation

Compared RF, DNN, CNN, classical QI-CNN and added HistGradientBoosting under spatial evaluation.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/analysis/step27_extended_model_benchmark.py`](../../src/analysis/step27_extended_model_benchmark.py)

## Verified state and interpretation

HGB had the highest ROC-AUC but weak DRY average precision and recall; no model winner or new final map was established.

## Main evidence

- [`outputs/metrics/step27_classification_confusion_matrices.csv`](../../outputs/metrics/step27_classification_confusion_matrices.csv)
- [`outputs/metrics/step27_classification_fold_metrics.csv`](../../outputs/metrics/step27_classification_fold_metrics.csv)
- [`outputs/metrics/step27_depth_regression_repeat_metrics.csv`](../../outputs/metrics/step27_depth_regression_repeat_metrics.csv)
- [`outputs/metrics/step27_extended_model_comparison.csv`](../../outputs/metrics/step27_extended_model_comparison.csv)
- [`outputs/metrics/step27_hgb_classification_inner_tuning.csv`](../../outputs/metrics/step27_hgb_classification_inner_tuning.csv)
- [`outputs/metrics/step27_hgb_regression_inner_tuning.csv`](../../outputs/metrics/step27_hgb_regression_inner_tuning.csv)
- [`outputs/predictions/step27_classification_oof_predictions.csv`](../../outputs/predictions/step27_classification_oof_predictions.csv)
- [`outputs/predictions/step27_depth_regression_oof.csv`](../../outputs/predictions/step27_depth_regression_oof.csv)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
