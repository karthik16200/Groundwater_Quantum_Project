# Step 04 — GIS preprocessing and alignment

## Purpose and implementation

Prepared and projected source GIS layers onto a common Anantapur analysis grid.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/validation/validate_rasters.py`](../../src/validation/validate_rasters.py)
- [`src/validation/validate_vectors.py`](../../src/validation/validate_vectors.py)

## Verified state and interpretation

Current alignment decisions and the final stack geometry are recorded in the GIS integration and Review 3 reports.

## Main evidence

- [`STEP_1_TO_11_FINAL_AUDIT.md`](../../STEP_1_TO_11_FINAL_AUDIT.md)
- [`STEP15_FINAL_GIS_INTEGRATION_REPORT.md`](../../STEP15_FINAL_GIS_INTEGRATION_REPORT.md)
- [`gis/derived/common_grid_spec.json`](../../gis/derived/common_grid_spec.json)
- [`gis/derived/Anantapur_DEM_90m_UTM43N.tif`](../../gis/derived/Anantapur_DEM_90m_UTM43N.tif)
- [`gis/derived/Anantapur_FeatureStack_UTM43N.tif`](../../gis/derived/Anantapur_FeatureStack_UTM43N.tif)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
