# Step 09 — Spatial validation design

## Purpose and implementation

Measured spatial autocorrelation and created spatially aware development partitions.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/preprocessing/check_spatial_autocorrelation.py`](../../src/preprocessing/check_spatial_autocorrelation.py)
- [`src/preprocessing/build_train_val_test_split.py`](../../src/preprocessing/build_train_val_test_split.py)
- [`src/preprocessing/spatial_split.py`](../../src/preprocessing/spatial_split.py)
- [`src/validation/spatial_cv.py`](../../src/validation/spatial_cv.py)

## Verified state and interpretation

Review 2 uses five spatial blocks with a 2 km buffer; Step 29 tests additional scales while excluding the legacy final test from design and tuning.

## Main evidence

- [`STEP_1_TO_11_FINAL_AUDIT.md`](../../STEP_1_TO_11_FINAL_AUDIT.md)
- [`SPATIAL_VALIDATION_FINAL.md`](../../SPATIAL_VALIDATION_FINAL.md)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
