# Step 28 — Quantum-inspired optimization experiments

## Purpose and implementation

Compared fixed CNN, budget-matched random search, the existing classical QIEA and mutation-off ablation.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/analysis/step28_qiea_experiments.py`](../../src/analysis/step28_qiea_experiments.py)
- [`src/analysis/summarize_step28_qiea_experiments.py`](../../src/analysis/summarize_step28_qiea_experiments.py)

## Verified state and interpretation

The paired QIEA-minus-random AP estimate is inconclusive; two seeds completed and the third remains excluded as incomplete. No quantum advantage is claimed.

## Main evidence

- [`STEP28_QIEA_EXPERIMENT_REPORT.md`](../../STEP28_QIEA_EXPERIMENT_REPORT.md)
- [`outputs/metrics/step28_run_summary.csv`](../../outputs/metrics/step28_run_summary.csv)
- [`outputs/metrics/step28_search_trace.csv`](../../outputs/metrics/step28_search_trace.csv)
- [`outputs/metrics/step28_convergence.csv`](../../outputs/metrics/step28_convergence.csv)
- [`outputs/metrics/step28_method_summary.csv`](../../outputs/metrics/step28_method_summary.csv)
- [`outputs/metrics/step28_paired_comparisons.csv`](../../outputs/metrics/step28_paired_comparisons.csv)
- [`outputs/metrics/step28_configuration_stability.csv`](../../outputs/metrics/step28_configuration_stability.csv)
- [`outputs/metrics/step28_seed_completion.csv`](../../outputs/metrics/step28_seed_completion.csv)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
