# Step 03 — Automated dataset validation

## Purpose and implementation

Validated groundwater records, raster properties and vector geometry using the saved checks and logs.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/validation/data_quality.py`](../../src/validation/data_quality.py)
- [`src/validation/validate_groundwater.py`](../../src/validation/validate_groundwater.py)
- [`src/validation/validate_rasters.py`](../../src/validation/validate_rasters.py)
- [`src/validation/validate_vectors.py`](../../src/validation/validate_vectors.py)

## Verified state and interpretation

The recorded QA outputs are the evidence for the original dataset gate; later audits add more complete cross-layer checks.

## Main evidence

- [`STEP_1_TO_11_FINAL_AUDIT.md`](../../STEP_1_TO_11_FINAL_AUDIT.md)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
