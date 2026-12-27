# Step 25 — Real-data improvement

## Purpose and implementation

Checked authentic data sources and attempted rainfall integration under coverage and compatibility gates.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/features/step25_integrate_chirps_rainfall.py`](../../src/features/step25_integrate_chirps_rainfall.py)

## Verified state and interpretation

CHIRPS v3 is real source data, but the draft has 423/6,277 missing samples and is excluded. No new predictor was accepted.

## Main evidence

- [`data/external/chirps_v3/STEP25_CHIRPS_PROVENANCE.json`](../../data/external/chirps_v3/STEP25_CHIRPS_PROVENANCE.json)
- [`STEP25_DATA_IMPROVEMENT_REPORT.md`](../../STEP25_DATA_IMPROVEMENT_REPORT.md)
- [`data/processed/final_groundwater_features_v3_rainfall_boundary_masked_draft.csv`](../../data/processed/final_groundwater_features_v3_rainfall_boundary_masked_draft.csv)
- [`gis/derived/Anantapur_CHIRPSv3_mean_annual_precipitation_1998_2016_UTM43N.tif`](../../gis/derived/Anantapur_CHIRPSv3_mean_annual_precipitation_1998_2016_UTM43N.tif)
- [`MISSING_DATA.md`](../../MISSING_DATA.md)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
