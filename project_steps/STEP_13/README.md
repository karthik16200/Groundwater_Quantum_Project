# Step 13 — CGWB groundwater-depth regression

## Purpose and implementation

Added a separate regression experiment using measured CGWB depth-to-water observations.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/models/cgwb_depth_experiment.py`](../../src/models/cgwb_depth_experiment.py)
- [`src/models/train_rf_regression_groundwater_depth.py`](../../src/models/train_rf_regression_groundwater_depth.py)

## Verified state and interpretation

Depth is a distinct target from PERENNIAL/DRY. Early negative R-squared results are retained and not presented as potential-map validation.

## Main evidence

- [`data/groundwater/Anantapur_CGWB_WaterLevel_long.csv`](../../data/groundwater/Anantapur_CGWB_WaterLevel_long.csv)
- [`data/processed/groundwater_depth_regression_dataset.csv`](../../data/processed/groundwater_depth_regression_dataset.csv)
- [`TARGET_METHODOLOGY.md`](../../TARGET_METHODOLOGY.md)
- [`TARGET_AUDIT.md`](../../TARGET_AUDIT.md)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
