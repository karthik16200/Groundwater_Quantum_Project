# TARGET DEFINITION (Step 17)

This report states plainly what the classification target is and is not. Full derivation history is in `TARGET_METHODOLOGY.md` (Step 6/13); this file is the single authoritative, corrected description referenced by every Step 17 model and report.

## What the target is

**`target_well_status`**, a **groundwater-status proxy** (also called the **well-status proxy**), NOT a direct measurement of groundwater potential and NOT a groundwater-level/depth measurement.

- **Source:** Survey of India well-point layer (`gis/derived/Anantapur_Wells_UTM43N_clipped.gpkg`), attribute `well_type`, recorded as part of topographic well surveying, Step 2/6.
- **Values used:** `PERENNIAL` (well reported as holding water year-round) and `DRY` (well reported as dry). Other recorded well types are excluded from this classification target.
- **Encoding used in modelling:** `y = 1` for DRY (the minority/positive class for metrics), `y = 0` for PERENNIAL — chosen so precision/recall/F1 report on the rare, operationally interesting class rather than the 99.6% majority.

## Sample counts and class imbalance

| Class | Count | Share |
|---|---|---|
| PERENNIAL | 6,051 | 99.59% |
| DRY | 25 | 0.41% |

This is an extreme imbalance (≈242:1). Ordinary accuracy is not a meaningful metric here: a model that predicts PERENNIAL for every well scores 99.6% accuracy while identifying zero DRY wells. All Step 17 evaluation uses balanced accuracy, macro-F1, minority (DRY) precision/recall/F1, ROC-AUC, and PR-AUC, reported alongside the confusion matrix (`reports/STEP17_MODEL_COMPARISON.md`).

**No synthetic DRY wells were created and none of the 25 real DRY wells were duplicated or removed to rebalance the classes.** Class weighting (`class_weight="balanced_subsample"` for RF, weighted binary cross-entropy for the DNN/CNN) is used at training time instead.

## Why this is a proxy, not a direct potential/depth measurement

1. `PERENNIAL`/`DRY` is a categorical field-survey status, not a quantitative water-table depth or yield measurement.
2. It reflects the well's condition **at the time it was surveyed** — a snapshot, not a validated long-term indicator. A well recorded as DRY could reflect a temporary seasonal or pumping-related condition rather than a permanent lack of potential.
3. It says nothing about aquifer type, storage capacity, or recharge rate — the properties "groundwater potential" is meant to characterize.
4. It is well-specific, not areal: a DRY well tells us about that borehole (construction depth, local micro-siting), which is not necessarily the same as low potential at that location.

## Independent evidence that this target is largely a *location*, not a *terrain-physics*, signal

A Random Forest trained on **coordinates only** (no terrain features at all) separates DRY from PERENNIAL almost perfectly under spatial cross-validation (pooled out-of-fold ROC-AUC ≈ 1.00, PR-AUC ≈ 0.98 — see `reports/STEP17_MODEL_COMPARISON.md` and `reports/DATA_QUALITY_REPORT.md`). This is only possible because **all 25 DRY wells fall inside one small region** (a ~19 × 9 km box, 0.53% of the district's extent), not because location is scientifically informative about groundwater potential. This is reported as a limitation of the target, not a modelling success.

## Limitations (carried into every downstream report)

- Only 25 positive (DRY) examples exist project-wide — any classification metric on this minority class has wide, sample-size-driven uncertainty (see confidence intervals in `reports/STEP17_MODEL_COMPARISON.md`).
- The DRY wells are spatially clustered, not a random sample of dry conditions across the district, so performance under spatial CV should be read as "can the model generalise within/around this cluster," not "across the whole district."
- The target cannot be recalibrated into a continuous potential score without additional real data (e.g. yield, transmissivity, or long-term monitoring); any such score derived from this proxy alone should be read as a ranking, not an absolute potential estimate.
- This proxy is used because it is the only well-linked target available at well-point density; the CGWB depth-to-water target (`reports/CGWB_DEPTH_EXPERIMENT.md`) is the only real quantitative alternative, and it covers only 201 independently-sited stations.
