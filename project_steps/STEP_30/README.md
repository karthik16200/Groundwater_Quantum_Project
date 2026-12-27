# Step 30 — Temporal groundwater-level analysis

## Purpose and implementation

Audits the CGWB station time series, seasonal and annual variation, station and regional trends, spatial variation, rainfall matching, and forecast feasibility.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/analysis/step30_temporal_groundwater_analysis.py`](../../src/analysis/step30_temporal_groundwater_analysis.py)

## Verified state and interpretation

May depth averaged 3.247 m deeper than November in paired station/year records. No adjusted regional seasonal trend was detected; rainfall had zero date-specific matches and no forecast was fitted.

## Main evidence

- [`STEP30_TEMPORAL_GROUNDWATER_REPORT.md`](../../STEP30_TEMPORAL_GROUNDWATER_REPORT.md)
- [`outputs/metrics/step30_monthly_depth_summary.csv`](../../outputs/metrics/step30_monthly_depth_summary.csv)
- [`outputs/metrics/step30_annual_month_depth_summary.csv`](../../outputs/metrics/step30_annual_month_depth_summary.csv)
- [`outputs/metrics/step30_paired_station_year_differences.csv`](../../outputs/metrics/step30_paired_station_year_differences.csv)
- [`outputs/metrics/step30_seasonal_comparison_statistics.csv`](../../outputs/metrics/step30_seasonal_comparison_statistics.csv)
- [`outputs/metrics/step30_spatial_station_summaries.csv`](../../outputs/metrics/step30_spatial_station_summaries.csv)
- [`outputs/metrics/step30_spatial_autocorrelation.csv`](../../outputs/metrics/step30_spatial_autocorrelation.csv)
- [`outputs/metrics/step30_temporal_groundwater_audit.json`](../../outputs/metrics/step30_temporal_groundwater_audit.json)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
