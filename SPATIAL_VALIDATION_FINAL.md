# SPATIAL VALIDATION - FINAL (Step 13)

## Classification target (well-status) - unchanged, already audited

The existing hybrid spatial-block/stratified split
(`results/data/{train,validation,test}_samples.csv`, Steps 9/12) is
**kept as-is**. Step 12's `VALIDATION_AUDIT.md` already quantified its
real limitation (32% of the 25 Dry wells have a cross-split nearest
neighbor) and confirmed the majority class is well-separated
(98.7-99.5% same-split). **No change made** - re-splitting would not
improve on this without either discarding real Dry wells or
fabricating more, both prohibited. The original split files are
untouched; nothing was overwritten.

## NEW: regression target (real CGWB depth) - new split created, original preserved as separate file

`data/processed/groundwater_depth_regression_dataset_split.csv` is a
**new file** (the pre-split version, `groundwater_depth_regression_dataset.csv`,
remains available unmodified) implementing a spatial block split
sized for its much smaller sample (201 real stations, vs. 6,076 wells
in the classification dataset):

- **Grid:** 5x5 (finer than the classification split's 4x4, chosen
  because 201 points spread thinly need smaller blocks to get a
  genuine three-way split at all - a 3x3 grid was tried first and
  failed to produce a validation split, logged and rejected before
  choosing 5x5).
- **Assignment:** whole blocks to train/validation/test by cumulative
  count (same method as the classification split), seed=42.
- **Result:** train 150 (74.6%), validation 28 (13.9%), test 23 (11.4%).

**No Dry-well-style minority-cluster problem exists here** - CGWB
station siting is a designed monitoring network, not concentrated in
one small area the way the 25 real Dry wells happen to be, so a pure
spatial block split works cleanly for this target without needing the
classification split's minority-stratification workaround.

## Test-set discipline (verified, not just claimed)
For the new regression model: hyperparameter search
(`train_rf_regression_groundwater_depth.py`) only references
`X_val`/`y_val` inside its grid-search loop; `X_test` first appears
after `best_model` is already selected - same pattern verified by code
inspection for the classification models in Step 12. Preprocessing was
fit on the new split's train partition only (median-impute + RobustScaler,
consistent with every other pipeline in this project).

## Why this split is appropriate
Spatial block splitting remains the right choice for the same reason
established since Step 9: nearby groundwater measurements are
spatially autocorrelated (the same principle demonstrated empirically
on the well data applies to CGWB stations too - hydrogeology varies
smoothly over space). A random split of 201 points would risk the
same optimistic-bias problem already demonstrated for the classification
data. Given the regression result itself was poor (negative test R2,
see `TARGET_METHODOLOGY.md`), this is not a case of a good split
producing misleadingly good numbers - if anything, the honest,
unflattering result is itself indirect evidence the split isn't
leaking information that would have inflated performance.
