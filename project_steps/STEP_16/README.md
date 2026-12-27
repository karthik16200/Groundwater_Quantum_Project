# Step 16 — Final feature dataset

## Purpose and implementation

Built and audited the versioned feature table and CNN raster stack.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/features/build_final_feature_dataset.py`](../../src/features/build_final_feature_dataset.py)
- [`src/features/build_cnn_8band_stack.py`](../../src/features/build_cnn_8band_stack.py)

## Verified state and interpretation

The accepted table has 6,076 well-status proxy records and 201 separate CGWB depth records; well density is not used by the potential models.

## Main evidence

- [`STEP16_FINAL_FEATURE_DATASET_REPORT.md`](../../STEP16_FINAL_FEATURE_DATASET_REPORT.md)
- [`data/processed/final_groundwater_features_v2.csv`](../../data/processed/final_groundwater_features_v2.csv)
- [`gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif`](../../gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
