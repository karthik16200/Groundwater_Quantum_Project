# Step 05 — Terrain and hydrology feature derivation

## Purpose and implementation

Derived terrain and hydrology predictors from the verified elevation and hydrography inputs.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/features/generate_terrain_and_hydrology_features.py`](../../src/features/generate_terrain_and_hydrology_features.py)

## Verified state and interpretation

Derived rasters are preserved; the accepted potential model stack is enumerated in the feature audit and Step 16 report.

## Main evidence

- [`STEP_1_TO_11_FINAL_AUDIT.md`](../../STEP_1_TO_11_FINAL_AUDIT.md)
- [`gis/derived/Anantapur_Slope_degrees_UTM43N.tif`](../../gis/derived/Anantapur_Slope_degrees_UTM43N.tif)
- [`gis/derived/Anantapur_ProfileCurvature_UTM43N.tif`](../../gis/derived/Anantapur_ProfileCurvature_UTM43N.tif)
- [`gis/derived/Anantapur_TWI_UTM43N.tif`](../../gis/derived/Anantapur_TWI_UTM43N.tif)
- [`gis/derived/Anantapur_DrainageDensity_UTM43N.tif`](../../gis/derived/Anantapur_DrainageDensity_UTM43N.tif)
- [`gis/derived/Anantapur_DistanceToDrainage_UTM43N.tif`](../../gis/derived/Anantapur_DistanceToDrainage_UTM43N.tif)
- [`gis/derived/Anantapur_DistanceToWaterbody_UTM43N.tif`](../../gis/derived/Anantapur_DistanceToWaterbody_UTM43N.tif)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
