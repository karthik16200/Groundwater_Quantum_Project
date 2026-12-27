# Step 15 — Final GIS integration

## Purpose and implementation

Integrated the verified vectors and raster predictors, with CRS, geometry and coverage checks.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/validation/validate_rasters.py`](../../src/validation/validate_rasters.py)
- [`src/validation/validate_vectors.py`](../../src/validation/validate_vectors.py)
- [`src/validation/verify_cnn_stack.py`](../../src/validation/verify_cnn_stack.py)

## Verified state and interpretation

The accepted potential stack and final prediction rasters are aligned to EPSG:32643 at 90 m; the map still lacks independent potential validation.

## Main evidence

- [`STEP15_FINAL_GIS_INTEGRATION_REPORT.md`](../../STEP15_FINAL_GIS_INTEGRATION_REPORT.md)
- [`gis/derived/common_grid_spec.json`](../../gis/derived/common_grid_spec.json)
- [`gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif`](../../gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif)
- [`gis/derived/Anantapur_Boundary_UTM43N.gpkg`](../../gis/derived/Anantapur_Boundary_UTM43N.gpkg)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
