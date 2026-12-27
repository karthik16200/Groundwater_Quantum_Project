# Step 26 — Groundwater target and temporal analysis

## Purpose and implementation

Audited authentic CGWB depth observations and compared station-grouped regression targets.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/analysis/step26_groundwater_target_analysis.py`](../../src/analysis/step26_groundwater_target_analysis.py)

## Verified state and interpretation

Depth regression did not beat the training-mean baseline; depth and well-status proxy remain separate outcomes.

## Main evidence

- [`outputs/metrics/step26_groundwater_target_audit.json`](../../outputs/metrics/step26_groundwater_target_audit.json)
- [`outputs/metrics/step26_monthly_depth_summary.csv`](../../outputs/metrics/step26_monthly_depth_summary.csv)
- [`outputs/metrics/step26_paired_station_year_season_differences.csv`](../../outputs/metrics/step26_paired_station_year_season_differences.csv)
- [`outputs/metrics/step26_postmonsoon_sample_size_sensitivity.csv`](../../outputs/metrics/step26_postmonsoon_sample_size_sensitivity.csv)
- [`outputs/metrics/step26_prior_spatial_cv_comparison.csv`](../../outputs/metrics/step26_prior_spatial_cv_comparison.csv)
- [`outputs/metrics/step26_prior_step17_target_cv_results_copy.csv`](../../outputs/metrics/step26_prior_step17_target_cv_results_copy.csv)
- [`outputs/metrics/step26_repeated_measurement_station_group_cv_metrics.csv`](../../outputs/metrics/step26_repeated_measurement_station_group_cv_metrics.csv)
- [`outputs/metrics/step26_repeated_measurement_station_group_cv_oof.csv`](../../outputs/metrics/step26_repeated_measurement_station_group_cv_oof.csv)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
