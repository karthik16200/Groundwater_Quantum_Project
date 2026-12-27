# PROJECT STATUS

Last updated: 31 October 2026 — Step 33 Review 3 integration and Steps 1–33 implementation index (COMPLETE). Reconciled verified Steps 24–32 reports, raw metrics, folds, saved predictions, feature records and GIS rasters; corrected all step manifests and created `project_steps/README.md` as the single navigation point for implementation and evidence paths. The full test suite passes (114 tests). No accepted feature or target changed in Steps 24–32, so no model, map or prediction was retrained or replaced. Independent groundwater-potential validation remains a RED evidence gate for any claim that the final map is validated. See REVIEW3_COMPLETE_TECHNICAL_REPORT.md, REVIEW3_EXPERIMENT_INDEX.csv and REVIEW3_REMAINING_ISSUES.md.

## Official title (corrected)
**Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential**

The earlier title incorrectly included "and Vulnerability." Groundwater
vulnerability is no longer part of this project's scope - see
`PROJECT_SCOPE_FINAL.md` and `archive/removed_vulnerability_scope/README.md`.
This did not require restarting or overwriting any existing potential-mapping
work; it only removed the separate vulnerability branch.

## Current Step
Step 33 — Final Review 3 integration. COMPLETE. Verified and consolidated evidence from Steps 24–32, retained all Review 2 outputs, corrected the CGWB missing-data wording, and documented the remaining independent-validation gate. The accepted feature table, target, trained models and predictions remain unchanged; no retraining was warranted. The suite passes 114 tests. Full integration: REVIEW3_COMPLETE_TECHNICAL_REPORT.md; experiment map: REVIEW3_EXPERIMENT_INDEX.csv; open issues: REVIEW3_REMAINING_ISSUES.md.
Previous Step 31: Saved RF, DNN, CNN and classical QI-CNN models were explained without retraining. Distance to waterbody frequently ranks highly, but explanations differ by model and are confounded by a location-only OOF PR-AUC of 0.9772 and 25 clustered DRY proxy labels. No causal effect or independent map validation is established. Full evidence is in STEP31_HYDROGEOLOGICAL_EXPLAINABILITY_REPORT.md.

**Previous Step 30:** Temporal analysis of 5,755 authentic CGWB readings from 201 stations found a paired May-minus-November depth difference of +3.247 m and no regional annual trend significant after adjustment. No date-specific rainfall match was available. A chronological, coordinate-group-disjoint forecast pilot was designed but not fitted. Step 30 did not modify the target, feature table, models or map.

**Previous Step 29:** Advanced spatial generalization experiments are complete (development-cohort CV only). Thirty outer folds across five block/buffer designs, including two repeats of the Review 2 5 km/2 km design, used identical partitions across RF, DNN, CNN and QI-CNN. The geographic DRY-cluster holdout was infeasible because no DRY labels remained for training. No independent map validation or districtwide transfer claim is supported. The old final test split was excluded from design, partitions, fitting and scoring. Full evidence remains in STEP29_SPATIAL_GENERALIZATION_REPORT.md and its fold outputs.

## Step 23 - Final reproducibility and scientific audit
Comprehensive re-inspection: all 8 saved models loaded fresh and
verified; project-wide CRS/path/metric consistency checked directly
(not re-stated); DRY/PERENNIAL label-direction convention specifically
traced end-to-end (CSV -> model y -> RF classes_ -> SHAP -> final map
direction) and confirmed correct. **Two genuine bugs found and fixed:**
(1) `shap` was missing from `requirements.txt` despite being used in
Step 21 - a fresh install would have failed; added. (2) Two internal
doc links in STEP22's report incorrectly had a `reports/` prefix on two
root-level files - fixed. No model, metric, prediction, or map was
changed by either fix. Zero RED issues remain open. 114/114 tests pass.
Full detail: `FINAL_SCIENTIFIC_AUDIT.md`.

## Step 22 - Final groundwater-potential map (GIS-ready deliverables)
Used the final validated model (DNN, pre-declared-rule selection,
unchanged since Step 17). Directly re-verified the continuous,
classified, and uncertainty rasters: CRS/resolution/alignment/NoData/
value-range all pass, and confirmed the raster is genuinely clipped to
the district boundary (valid-footprint/boundary-area ratio 0.988, not
just a bounding box). Classification uses equal-area quintiles (not
arbitrary thresholds) - verified each of the 5 classes covers ~20% of
the district area. Built new GIS-ready deliverables: a vectorized
classified-polygon GeoPackage, a point-level validation/error GeoPackage
(6,076 wells with OOF predictions - chosen over an interpolated error
raster, which would have implied false spatial precision from only 25
DRY points), and a full metadata JSON. Organized under `gis/outputs/`,
`results/maps/`, `results/predictions/` (new canonical delivery
locations; original Step 17/18/21 files untouched). No groundwater
vulnerability content anywhere (enforced by test). No model retrained.
114/114 tests pass. Full detail:
`STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md`.

## Step 21 - Explainability, uncertainty, and sensitivity analysis
Part A (explainability): RF impurity/permutation importance consolidated;
added SHAP (TreeExplainer) on the final RF - confirms dist_to_waterbody_m
and elevation_m dominate. Added CNN occlusion + input-gradient saliency -
CNN weights TWI most heavily, a genuine architecture-dependent
disagreement with RF/SHAP, reported not resolved. Part B (uncertainty):
quantified from 4 real sources - across-fold PR-AUC swings >10x for
every model; model disagreement (RF vs CNN/QI-CNN Spearman as low as
0.21); DNN 3-seed + RF 300-tree internal SD (both ~0.02-0.03 mean,
~0.46-0.49 max); and a new extrapolation-distance map showing 49.2% of
the district is >5km from any labelled well. Prediction/confidence/
uncertainty explicitly distinguished. Part C (sensitivity): feature-group
ablation (terrain vs hydrology - the only 2 groups that exist; rainfall/
soil/geology/LULC/NDVI/lineaments honestly excluded as never obtained).
Hydrology alone (3 features) recovers most of the full model's
performance; terrain alone collapses to near-random; removing
dist_to_waterbody drops hydrology below terrain. New map:
`outputs/maps/Anantapur_Extrapolation_Distance_to_Nearest_Well.tif`.
Full detail: `STEP21_EXPLAINABILITY_UNCERTAINTY_SENSITIVITY.md`. No
model retrained; 105/105 tests pass.

## Step 20 - Final model evaluation and comparison (consolidation, no retraining)
Step 19 added no new features (confirmed by file hash), so no
preprocessing or model needed rebuilding. Consolidated and re-verified
the Step 17/18 pooled 5-fold spatial-CV results for RF/DNN/CNN/QI-CNN by
reading the actual saved CSV/JSON files directly. Confirmed: spatial
leakage prevented (buffer >=2,000 m every fold), no well-density or
target leakage, no preprocessing leakage (scaler fit train-only), no
test-set optimization (inner buffered folds used for tuning/early
stopping only). QIEA beat its budget-matched random-search control on
the inner search objective in 5/5 folds but not on pooled outer-test
PR-AUC - reported as a genuine mixed result, no quantum advantage
claimed. All 95% CIs overlap across the 4 models - no confident ranking
possible with only 25 DRY wells, stated explicitly. New artifact:
`outputs/figures/step20_confusion_matrices_all_models.png` (all 4
models, re-exported from existing numbers, nothing recomputed). Full
detail: `STEP20_FINAL_MODEL_EVALUATION.md`.

## Step 19 - Final groundwater-potential data integration (search only, nothing integrated)
Re-inspected all existing datasets (none re-downloaded, none missing
that Step 15/18 hadn't already found). Fresh search for the 6 missing
layers (rainfall, soil, geology, LULC, NDVI, lineaments) found one
genuinely better lead than any prior step: `Chronos19/IndianMonsoon_ENSO_Impact`
(Hugging Face, MIT license, no login) with real CHIRPS rainfall and
MODIS NDVI GeoTIFFs for India. **Not obtained** - confirmed empirically
(not assumed) that `huggingface.co` returns 403 `host_not_allowed` from
this sandbox. No dataset was integrated, so **no model needs
retraining** - the feature set is unchanged. Full record:
`STEP19_DATA_INTEGRATION_REPORT.md`.

## Step 18 - Final scientific validation and project audit
Re-verified every Step 17 output directly from source files. Found and
fixed one genuine bug: the uncertainty map
(`Anantapur_Groundwater_Potential_Uncertainty.tif`) was all-zero (a
placeholder left when the original run was interrupted before all 3
DNN ensemble seeds were saved); reproduced the missing 2 seeds and
recomputed a genuine ensemble SD (range 0-0.462). Point-prediction map
and classes were NOT changed. Corrected a wording error (QIEA beat
random search on inner-fold fitness in 5/5 folds, not 4/5 as earlier
text said - no metric changed). Re-confirmed: no vulnerability content,
no fabricated quantum-hardware claims, 6 layers still genuinely missing
(re-checked via fresh search; lineament/geology leads on
aikosh.indiaai.gov.in remain registration-gated, not bypassed). 105/105
tests pass after the fix. Full detail: `reports/STEP18_FINAL_SCIENTIFIC_AUDIT.md`.
**Only remaining item before final submission: assemble the report/PPT**
(source material all exists; nothing new to compute).

## Step 17 addendum - CNN-only train/validation/test completion
Added a single, spatially-buffered train/validation/test CNN run (not
just pooled CV): test=1,214 (4 DRY), val=705 (2 DRY), train=3,228 (16
DRY). Result: balanced accuracy 0.617, DRY recall 0.25, DRY precision
0.05, ROC-AUC 0.844 - a noisier, weaker single-split result than the
pooled 5-fold CNN (DRY recall 0.56), reported honestly, not reconciled.
New artifacts: cnn_metrics.json, training/confusion-matrix figures,
Anantapur_CNN_Groundwater_Status.{tif,png}, a dedicated saved CNN model,
and reports/STEP17_FINAL_REPORT.md. 105/105 tests pass. No quantum
component in this addendum (out of scope per this session's brief).

## Step 16 - Rebuilt the final groundwater-potential feature dataset
(`data/processed/final_groundwater_features_v2.csv`, 6,277 rows: 6,076
well-status + 201 CGWB depth; plus a 9-band raster stack). Validated:
0 missing/inf/NoData in shared features, exact reproduction of the Step
13 table, 73/73 tests pass. **COMPLETE - GREEN** (final for the layers
that exist; rainfall/soil/geology/LULC/NDVI/lineaments still absent).
Key findings: dist_to_waterbody is a very strong but fragile signal
(only 25 DRY wells); 141/201 CGWB "latest" readings pre-date 2015, so the
depth target mixes eras. Full detail: `STEP16_FINAL_FEATURE_DATASET_REPORT.md`.
No models were trained.

## Step 15 - Final GIS data integration and direct re-verification of every
existing dataset (rasters, vectors, CGWB observations), plus a documented
good-faith search for the 6 still-missing layers. **COMPLETE - GREEN.**
Full detail: `STEP15_FINAL_GIS_INTEGRATION_REPORT.md`. No CNN training and
no model retraining was performed in this step, per instructions.

## Step 14 - Scope correction (title + removal of the vulnerability
branch from active scope). **COMPLETE.**

## Step 13 - Repaired/extended the specific weak points Step 12
identified, without restarting or overwriting any existing work.
**COMPLETE.**

## Headline result: real groundwater depth data acquired
A renewed search found **real CGWB depth-to-water measurements** (201
monitoring stations in Anantapur, 5,755 quarterly readings, 1996-2017)
via a legitimate GitHub-hosted republication - the single most
significant gap this project has had since Step 2. 100% of stations
verified inside the project's own boundary polygon. Full provenance
in `data/external/cgwb_craigdsouza_original/PROVENANCE.md`.

## What this unlocked, and the honest result
A genuine regression model was trained on this real data (not a
proxy). **Result: test R2 = -0.539** - worse than predicting the
training mean. This is reported plainly: terrain covariates alone do
not usefully explain real groundwater depth without geology, aquifer,
or rainfall data (still missing). See `TARGET_METHODOLOGY.md`.

## DNN threshold tuning attempted - also an honest negative result
Per instructions, the DNN's decision threshold was tuned on validation
(maximizing macro-F1) and evaluated once on test. **The tuned
threshold (0.20) performed worse than the untuned default (0.5)** -
0 of 4 vs 3 of 4 Dry wells caught. Reported as a genuine finding about
threshold instability with only 4 validation examples, not hidden or
re-run until a better number appeared. See `MODEL_COMPARISON_STEP11_FINAL.csv`.

## What was preserved, unchanged
- The original well-status classification target, dataset, and both
  trained models (RF, DNN) from Steps 6/10/11 - untouched.
- The original spatial train/validation/test split for classification - untouched.
- All Step 12 audit documents and their findings - not overwritten, extended.

## What's still missing (re-confirmed, not just carried over)
Rainfall, soil, geology/lithology, LULC, NDVI, lineaments, groundwater
contamination/water-quality, agricultural land, industrial/pollution
sources, gridded population density. Soil and LULC were specifically
re-checked this step and confirmed hosted externally by the one
catalog found that references them (not GitHub-mirrored, genuinely
unobtainable from this sandbox). A real gridded population-density
file was located (not downloaded - documented as a concrete next target).

## Files created this step
- `data/external/cgwb_craigdsouza_original/` (original + checksum + provenance)
- `data/groundwater/Anantapur_CGWB_WaterLevel_long.csv`, `_station_summary.csv`
- `data/processed/groundwater_depth_regression_dataset.csv` (+ `_split.csv`)
- `data/processed/final_features_v2.csv`
- `src/models/train_rf_regression_groundwater_depth.py`
- `models/random_forest/rf_regression_groundwater_depth.joblib` (+ preprocessing pipeline)
- `results/metrics/rf_regression_metrics.csv`, `rf_regression_feature_importance.csv`, `rf_regression_hyperparameter_search_log.csv`
- `results/metrics/dnn_threshold_tuning_log.csv`, `dnn_tuned_threshold_test_metrics.csv`
- `results/predictions/rf_regression_predictions.csv`
- `figures/models/rf_regression_groundwater_depth_evaluation.png`
- `TARGET_METHODOLOGY.md`, `VULNERABILITY_METHODOLOGY.md` (later archived to
  `archive/removed_vulnerability_scope/`, Step 14), `SPATIAL_VALIDATION_FINAL.md`,
  `STEP_1_TO_11_FINAL_AUDIT.md`, `MODEL_COMPARISON_STEP11_FINAL.csv`

## GREEN / YELLOW / RED (unchanged from Step 12 except where noted)
Steps 1-8: GREEN. Step 9 (spatial validation): YELLOW (unchanged;
classification's minority-class leakage remains, new regression split
is clean). Step 10 (RF): YELLOW (unchanged - orphaned draft already
fixed in Step 12). Step 11 (DNN): YELLOW (reason updated - threshold
tuning was attempted and produced an informative negative result,
rather than the untried recommendation Step 12 left open). **No RED items.**

## CNN readiness - re-confirmed Step 15
9 aligned rasters (elevation, slope, aspect, profile curvature, TWI,
drainage density, distance to drainage, distance to waterbody, well
density) directly re-verified this step to share identical CRS
(EPSG:32643), 90 m resolution, bounds, and 2064x1909 dimensions.
Patch-extraction code does not yet exist. Not blocked.

## Step 15 addition: GIS data integration + verification
Every existing raster, vector, and the CGWB observation table was
re-opened and directly checked (not assumed from documentation) -
CRS, bounds, resolution, dimensions, NoData, geometry validity,
duplicates, and value plausibility. All passed. A documented search
for the 6 still-missing layers (rainfall, soil, geology, LULC, NDVI,
lineaments) found one concrete, named, government-sourced lead for
lineaments (`aikosh.indiaai.gov.in`, GSI/NGDR-derived,
`lineament_250k_ngdr`) - not obtained (host outside this sandbox's
network allowlist, and the portal itself may require a login even
with normal internet access). No dataset was fabricated. Full detail:
`STEP15_FINAL_GIS_INTEGRATION_REPORT.md`.

## Next Step (Steps 17-20 are complete)
**Remaining before final submission:** assemble the report/PPT (`reports/STEP18_FINAL_SCIENTIFIC_AUDIT.md` §K/M) - all source material exists.

**Optional Step 23 candidates:**
1. Pursue the `Chronos19/IndianMonsoon_ENSO_Impact` rainfall+NDVI lead
   (Hugging Face, no login needed - just network access this sandbox
   lacks) - now the top-priority data gap per Step 19's materiality
   assessment.
2. Pursue the Step 15/18 lineament or geology leads (`aikosh.indiaai.gov.in`)
   on a machine where you can complete their registration.
3. ~~Re-run the DNN/CNN/QI-CNN final map with a proper multi-seed ensemble
   for calibrated uncertainty~~ - **done in Step 18**: the uncertainty map
   now uses a genuine 3-seed ensemble SD.
4. If more real DRY wells become available outside the current spatial
   cluster, re-test cross-region generalisation, which is not currently
   possible with only 25, all clustered, DRY wells.

**No fabricated data anywhere in this project. See `reports/FINAL_PROJECT_STATUS.md` for the Step 1-17 table, `reports/STEP18_FINAL_SCIENTIFIC_AUDIT.md` for the full audit, and `STEP19_DATA_INTEGRATION_REPORT.md` for the latest data search.**

## Step 25 — Real groundwater-potential data improvement (data quality gate open)
The archive review copy was retained as the working copy and the Step 24 baseline hashes were rechecked unchanged. Retrieved an actual CHIRPS v3 1998-2016 monthly-data-derived rainfall draft and verified its source CRS, units, time period, native values, project-grid alignment and source URL manifest. It failed the mandatory observation-coverage check: 423/6,277 feature records (421 well-status and 2 CGWB depth records) are NoData because the first draft masked source cells before reprojection. The draft is preserved solely for audit; it is not a model input and no final feature table, model, prediction, map, validation output or metric has changed. The replacement integration script expands the source window, masks after reprojection and refuses to write a table with incomplete point coverage; its current remote retry failed because the CHIRPS public host could not be resolved. Geology/lithology and lineaments require a manual NGDR account/OTP/CAPTCHA workflow; SoilGrids coverage retrieval was unstable; Bhuvan LULC coverage and NDVI temporal matching remain to be verified. Full evidence and exact next actions: `STEP25_DATA_IMPROVEMENT_REPORT.md`.

## Step 24 — Review 3 gap analysis and research extension (complete; planning only)
Inspected the supplied Step 23 audit archive as a separate review copy. The active task folder had no newer project checkout, so the archive is the only evidenced state and must not be assumed to supersede a later user copy. Read the actual saved baseline metrics, data inventory, missing-data record, model/optimization sources, maps, predictions, logs, tests and Steps 18–23 reports. No model, dataset, raster, prediction, map or test was changed or rerun. Verified headline pooled spatial-CV scores from Step 17 CSV and Step 20 JSON; verified the budget-matched optimizer evaluation table and CGWB regression CSVs. Recorded the 25-DRY spatial cluster, well-status proxy target, missing six environmental layers, negative depth-regression evidence, descriptive-only uncertainty, and absence of independent map truth. Identified stale current-step/header text in this status file and leakage caveat in the older spatial split implementation; neither is evidence of a defect in the Step 17 buffered CV design. Detailed evidence-based review and Steps 25–31 experiment matrix are in the Step 24 deliverables in the task outputs folder. Exact Step 25 gate: identify authoritative current checkout, hash baseline artifacts, then qualify real rainfall and geology/lithology; do not alter models/maps unless real data pass QA.

## Step 27 — Extended model benchmarking (complete)
Verified Step 17 saved OOF sample IDs, labels, spatial blocks and fold IDs against the current v2 feature table and regenerated 5-fold/5-km/2-km-buffer design. Reused those actual RF, DNN, CNN, QI-CNN and budget-matched random-search predictions and recomputed classification metrics, including per-class precision/recall, confusion matrices, 500-replicate spatial-block bootstrap intervals and fold variability. Added a nested, training-only tuned HistGradientBoosting classifier on the same outer folds. For the separate CGWB depth task, added a nested HistGradientBoosting regressor on the predeclared Step 26 November target using the same five repeats of five 20-km spatial-block folds; retained Step 26 RF/Ridge/mean/location results as saved reference baselines.

The classifier's best ROC-AUC (HGB 0.935) did not translate to useful DRY detection at the fixed 0.5 threshold (precision 0.063, recall 0.080); the random-search CNN control had higher PR-AUC than QI-CNN (0.115 versus 0.076), so no single winner is declared. HGB depth regression had R² −0.059 and did not beat the fold-specific training-mean baseline. The 25 DRY wells remain one compact cluster, the class is a well-status proxy, and the map has no independent groundwater-potential validation. No map, target, dataset, existing model, prediction, or Step 17/26 result was changed.

Created `STEP27_EXTENDED_MODEL_BENCHMARK_REPORT.md`, `src/analysis/step27_extended_model_benchmark.py`, the machine-readable `outputs/metrics/step27_extended_model_comparison.csv`, fold metrics, confusion matrices, nested tuning records, OOF predictions, versioned model configurations and run log. Updated this status and the changelog. Step 25's failed rainfall draft remains excluded; no synthetic or newly fabricated measurements were used.



