# Step 32 — Uncertainty and robustness analysis

## Purpose and implementation

Assesses OOF calibration, spatial-block variability, model disagreement, repeated-run spread, geographic coverage and input perturbation sensitivity.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/analysis/step32_uncertainty_robustness.py`](../../src/analysis/step32_uncertainty_robustness.py)

## Verified state and interpretation

All four raw OOF models have negative Brier skill. PR-AUC intervals are wide; raw scores are not calibrated confidence in groundwater potential.

## Main evidence

- [`STEP32_UNCERTAINTY_ROBUSTNESS_REPORT.md`](../../STEP32_UNCERTAINTY_ROBUSTNESS_REPORT.md)
- [`outputs/metrics/step32_calibration_metrics.csv`](../../outputs/metrics/step32_calibration_metrics.csv)
- [`outputs/metrics/step32_calibration_bins.csv`](../../outputs/metrics/step32_calibration_bins.csv)
- [`outputs/metrics/step32_fold_metrics.csv`](../../outputs/metrics/step32_fold_metrics.csv)
- [`outputs/metrics/step32_fold_seed_variation.csv`](../../outputs/metrics/step32_fold_seed_variation.csv)
- [`outputs/metrics/step32_input_perturbation.csv`](../../outputs/metrics/step32_input_perturbation.csv)
- [`outputs/metrics/step32_oof_extrapolation_bins.csv`](../../outputs/metrics/step32_oof_extrapolation_bins.csv)
- [`outputs/metrics/step32_oof_extrapolation_wells.csv`](../../outputs/metrics/step32_oof_extrapolation_wells.csv)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
