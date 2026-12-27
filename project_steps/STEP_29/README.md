# Step 29 — Advanced spatial generalization experiments

## Purpose and implementation

Tests how PERENNIAL/DRY proxy classification changes across five block/buffer designs shared by RF, DNN, CNN and the existing classical QI-CNN. The legacy final test split was excluded from design, fitting, and scoring.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/analysis/step29_spatial_generalization.py`](../../src/analysis/step29_spatial_generalization.py)
- [`src/analysis/step29_finalize_outputs.py`](../../src/analysis/step29_finalize_outputs.py)

## Verified state and interpretation

Performance varies with geographic separation and positive support. The geographic DRY-cluster holdout is infeasible because the training set contains zero DRY labels; no districtwide transfer claim is supported.

## Main evidence

- [`STEP29_SPATIAL_GENERALIZATION_REPORT.md`](../../STEP29_SPATIAL_GENERALIZATION_REPORT.md)
- [`outputs/metrics/step29_training_autocorrelation.csv`](../../outputs/metrics/step29_training_autocorrelation.csv)
- [`outputs/metrics/step29_fold_design_audit.csv`](../../outputs/metrics/step29_fold_design_audit.csv)
- [`outputs/metrics/step29_cluster_holdout_audit.csv`](../../outputs/metrics/step29_cluster_holdout_audit.csv)
- [`outputs/metrics/step29_qiea_search_trace.csv`](../../outputs/metrics/step29_qiea_search_trace.csv)
- [`outputs/predictions/step29_outer_predictions.csv`](../../outputs/predictions/step29_outer_predictions.csv)
- [`PROJECT_STATUS.md`](../../PROJECT_STATUS.md)
- [`CHANGELOG.md`](../../CHANGELOG.md)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
