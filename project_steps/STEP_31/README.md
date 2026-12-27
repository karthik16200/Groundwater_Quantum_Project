# Step 31 — Hydrogeological explainability

## Purpose and implementation

Applies permutation, SHAP, partial dependence, interaction and CNN interpretation methods to saved models.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/validation/step31_hydrogeological_explainability.py`](../../src/validation/step31_hydrogeological_explainability.py)

## Verified state and interpretation

Explanations vary across model families and are confounded by clustered DRY locations. They describe model association, not physical causation.

## Main evidence

- [`STEP31_HYDROGEOLOGICAL_EXPLAINABILITY_REPORT.md`](../../STEP31_HYDROGEOLOGICAL_EXPLAINABILITY_REPORT.md)
- [`outputs/metrics/step31_existing_oof_context.csv`](../../outputs/metrics/step31_existing_oof_context.csv)
- [`outputs/metrics/step31_partial_dependence.csv`](../../outputs/metrics/step31_partial_dependence.csv)
- [`outputs/metrics/step31_interaction_grid.csv`](../../outputs/metrics/step31_interaction_grid.csv)
- [`outputs/metrics/step31_model_input_audit.json`](../../outputs/metrics/step31_model_input_audit.json)
- [`outputs/predictions/step31_local_attributions.csv`](../../outputs/predictions/step31_local_attributions.csv)
- [`PROJECT_STATUS.md`](../../PROJECT_STATUS.md)
- [`CHANGELOG.md`](../../CHANGELOG.md)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
