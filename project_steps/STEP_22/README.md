# Step 22 — Groundwater-potential map deliverables

## Purpose and implementation

Generated continuous and classified district maps and associated GIS delivery files.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/visualization/step22_final_map_outputs.py`](../../src/visualization/step22_final_map_outputs.py)

## Verified state and interpretation

The DNN map is a relative score 1-P(DRY) classified into equal-area quintiles; independent groundwater-potential validation is absent.

## Main evidence

- [`STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md`](../../STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md)
- [`gis/outputs/Anantapur_Groundwater_Potential_Final.tif`](../../gis/outputs/Anantapur_Groundwater_Potential_Final.tif)
- [`gis/outputs/Anantapur_Groundwater_Potential_Classes.tif`](../../gis/outputs/Anantapur_Groundwater_Potential_Classes.tif)
- [`gis/outputs/Anantapur_Groundwater_Potential_Uncertainty.tif`](../../gis/outputs/Anantapur_Groundwater_Potential_Uncertainty.tif)
- [`gis/outputs/Anantapur_Extrapolation_Distance_to_Nearest_Well.tif`](../../gis/outputs/Anantapur_Extrapolation_Distance_to_Nearest_Well.tif)
- [`gis/outputs/Anantapur_Groundwater_Potential_Classes.gpkg`](../../gis/outputs/Anantapur_Groundwater_Potential_Classes.gpkg)
- [`gis/outputs/Anantapur_Groundwater_Potential_Metadata.json`](../../gis/outputs/Anantapur_Groundwater_Potential_Metadata.json)
- [`results/predictions/Anantapur_Validation_Points.gpkg`](../../results/predictions/Anantapur_Validation_Points.gpkg)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
