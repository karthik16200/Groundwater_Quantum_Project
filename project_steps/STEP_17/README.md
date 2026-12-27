# Step 17 — Spatial model comparison and optimization control

## Purpose and implementation

Established the RF, DNN, CNN and classical QI-CNN baseline with shared buffered spatial folds and a budget-matched random-search control.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/models/step17_cnn_final.py`](../../src/models/step17_cnn_final.py)
- [`src/models/step17_common.py`](../../src/models/step17_common.py)
- [`src/models/step17_run_cv.py`](../../src/models/step17_run_cv.py)
- [`src/models/step17_run_qi_cnn.py`](../../src/models/step17_run_qi_cnn.py)
- [`src/validation/step17_evaluate.py`](../../src/validation/step17_evaluate.py)
- [`src/visualization/step17_final_map.py`](../../src/visualization/step17_final_map.py)
- [`src/visualization/step17_map_resume.py`](../../src/visualization/step17_map_resume.py)
- [`src/visualization/step17_uncertainty_fix.py`](../../src/visualization/step17_uncertainty_fix.py)

## Verified state and interpretation

The saved out-of-fold metric table is the Review 2 baseline. The outcome is still a PERENNIAL/DRY proxy and does not independently validate the map.

## Main evidence

- [`outputs/metrics/step17_cgwb_depth_audit.json`](../../outputs/metrics/step17_cgwb_depth_audit.json)
- [`outputs/metrics/step17_cgwb_depth_cv_results.csv`](../../outputs/metrics/step17_cgwb_depth_cv_results.csv)
- [`outputs/metrics/step17_cgwb_depth_feature_spearman.csv`](../../outputs/metrics/step17_cgwb_depth_feature_spearman.csv)
- [`outputs/metrics/step17_cgwb_depth_target_counts.csv`](../../outputs/metrics/step17_cgwb_depth_target_counts.csv)
- [`outputs/metrics/step17_cv_fold_audit.csv`](../../outputs/metrics/step17_cv_fold_audit.csv)
- [`outputs/metrics/step17_dnn_training_history.csv`](../../outputs/metrics/step17_dnn_training_history.csv)
- [`outputs/metrics/step17_dry_spatial_segregation.json`](../../outputs/metrics/step17_dry_spatial_segregation.json)
- [`outputs/metrics/step17_final_map_info.json`](../../outputs/metrics/step17_final_map_info.json)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
