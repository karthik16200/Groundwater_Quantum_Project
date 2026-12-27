# STEP 24 — REVIEW 3: GAP ANALYSIS AND RESEARCH EXTENSION

**Official title:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Scope:** Groundwater potential mapping only. Vulnerability and contamination vulnerability are out of scope.

## Evidence boundary and project state

The only project supplied for this review is `Groundwater_Quantum_Project_Step23_final_audit.zip` (modified 2026-10-04). The current task directory contained no project checkout before this review. I extracted the archive without altering it to `work/Groundwater_Quantum_Project_Step23_archive/Groundwater_Quantum_Project/` for inspection. Its complete tree contains 408 files, including source, config, datasets, GIS layers, models, predictions, logs, tests and reports. Its `PROJECT_STATUS.md` has a Step 23 entry, but its header and “Current Step” still say Step 17; this is a documentation inconsistency. The archive contains named reports for Steps 18–22 (`STEP18_FINAL_SCIENTIFIC_AUDIT.md`, `STEP19_DATA_INTEGRATION_REPORT.md`, `STEP20_FINAL_MODEL_EVALUATION.md`, `STEP21_EXPLAINABILITY_UNCERTAINTY_SENSITIVITY.md`, and `STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md`). There is no `STEP23`-named report; `FINAL_SCIENTIFIC_AUDIT.md` records Step 23 work. There is no evidence here of a later working copy. Accordingly, all “actual” results below mean files in this archived checkpoint, not confirmation of a newer local project state.

This review does not retrain or overwrite models, data, predictions, maps, or earlier reports. The review copy’s status and changelog are versioned by appending entries. New Step 24 deliverables are saved separately in the task `outputs` folder. The ZIP is retained intact.

## Verified data and study limitations

`data/DATA_INVENTORY.csv`, `MISSING_DATA.md`, the feature datasets and raster inventory show that terrain/hydrology layers, district boundary, SOI well locations, WRIS waterbodies and CGWB observations are present. The six explicitly absent feature layers are rainfall, soil, geology/lithology, LULC, NDVI and lineaments. `STEP19_DATA_INTEGRATION_REPORT.md` documents promising rainfall/NDVI leads but says they were not obtained. The “missing” condition is corroborated by the absence of their feature rasters/vectors in the inspected project tree, not treated as completed acquisition.

The potential classification target is `target_well_status`: 6,051 PERENNIAL and 25 DRY. It is an SOI well-status proxy, not a direct measure of groundwater potential, yield or aquifer storage. The archived `step17_dry_spatial_segregation.json` reports all DRY points in one ~19.3 × 8.8 km cluster (0.53% of district extent), with zero PERENNIAL points in its bounding box; the location-only RF has near-perfect discrimination. This makes the proxy highly confounded with location and prevents a defensible claim of district-wide, cross-region generalization. Do not synthesize or oversample DRY wells.

The depth-regression experiment uses real CGWB observations but has only 201 stations, temporal heterogeneity in the original “latest reading” target, and incomplete covariates. The repeated spatial-block CV results for the pre-declared November post-monsoon target show RF R² −0.028 (SD 0.036), MAE 4.738 m and RMSE 7.171 m (n=160); the training-mean baseline R² is −0.016, MAE 4.589 m and RMSE 7.130 m. Terrain/hydrology does not beat the baseline. The report says even the best terrain-based runs do not establish predictive skill. This is a data/target limitation, not by itself a coding defect.

## Baseline evidence from saved result files

Classification values below were read from `outputs/metrics/step17_model_comparison.csv` and cross-checked against `outputs/metrics/step20_final_model_evaluation.json`. They are pooled out-of-fold, five-fold buffered spatial-block results (6,076 wells; 25 DRY total), with DRY positive and threshold 0.5. Confidence intervals are broad and overlap. PR-AUC is especially important under 0.41% prevalence; accuracy is not a useful headline.

| Model | ROC-AUC (95% interval) | DRY PR-AUC (95% interval) | Balanced accuracy | DRY precision | DRY recall | DRY F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.876 (0.754–0.988) | 0.093 (0.018–0.256) | 0.520 | 0.250 | 0.040 | 0.069 |
| DNN / MLP | 0.792 (0.590–0.978) | 0.112 (0.009–0.478) | 0.632 | 0.069 | 0.280 | 0.111 |
| CNN | 0.889 (0.764–0.973) | 0.106 (0.014–0.310) | 0.773 | 0.140 | 0.560 | 0.224 |
| QI-CNN / QIEA | 0.847 (0.644–0.972) | 0.076 (0.006–0.257) | 0.786 | 0.082 | 0.600 | 0.144 |
| CNN, budget-matched random search | 0.905 (0.834–0.969) | 0.115 (0.012–0.402) | 0.756 | 0.045 | 0.560 | 0.084 |

The control is budget-matched at 42 distinct fitness evaluations per fold in `step17_qiea_selected_configs.csv`. QIEA inner-fold PR-AUC is higher in all five folds, but this search-objective advantage did **not** translate to held-out pooled PR-AUC: QIEA 0.076 versus random search 0.115. The per-fold CSV gives outer-test ROC for both; it does not by itself establish robust repeated-seed PR-AUC superiority. Neither result supports quantum advantage; QIEA is a classical algorithm inspired by quantum concepts.

The original Step 13 held-out CGWB regression file `results/metrics/rf_regression_metrics.csv` reports test n=23, RF MAE 5.376 m, RMSE 6.949 m, R² −0.539; mean-baseline test MAE 5.472 m, RMSE 6.617 m, R² −0.396. This split and target differ from the later repeated spatial CV and should not be conflated. The later T_C result above is the more relevant spatial-CV diagnostic.

Map verification is not independent validation: the final raster is model output, and existing validation wells are used in OOF evaluation rather than an independently acquired outcome dataset for wall-to-wall map truth. The equal-area classes and uncertainty rasters do not demonstrate calibrated probability or ground-truth accuracy. Current uncertainty evidence is descriptive (fold spread, model disagreement, DNN seed spread, RF tree spread); calibration against sufficiently independent labels has not been demonstrated.

## Genuine gaps, separated by cause

### Data and scientific-design limitations

1. Six missing environmental covariate families limit physical interpretation and are plausible causes of weak real-depth prediction. Prioritize rainfall and geology/lithology; only integrate sources whose provenance, period, resolution, coverage and licensing are checked.
2. Twenty-five spatially clustered DRY observations cannot support district-wide spatial generalization. Spatial folds are buffered, but they cannot hold out the entire cluster and retain DRY training examples. Treat reported CV as local/within-cluster evidence.
3. The PERENNIAL/DRY label is a well-status proxy and may reflect well construction, survey date, season, pumping and local conditions. It cannot be renamed direct groundwater potential truth.
4. CGWB depth is a separate, more direct outcome but sparse, time-dependent and currently not predicted better than the mean using available features.
5. Strong waterbody-distance dependence is plausible and must be stress-tested; archived Step 21 sensitivity says removing this feature materially degrades the hydrology-only signal. Dependence is not itself a software bug or proof the feature is invalid.
6. Map uncertainty/calibration and independent map validation are unestablished, and no data support extrapolation claims beyond sampled wells/regions.

### Code, workflow and reproducibility issues

The inspected source explicitly documents QIEA as a classical simulation and compares against random search. The evaluation scripts describe train-only scaling and buffered outer folds; the checkpoint includes fold audits, predictions, selected configurations and saved weights. No verified evidence in this review establishes label leakage in the Step 17 workflow. There is an observable status-file defect: header/current-step text is stale despite later Step 18–23 sections. A separate concern is provenance of the *older* `src/preprocessing/spatial_split.py`: its docstring openly says the 25 DRY examples are randomly split among themselves, allowing local minority-class leakage. This is not the Step 17 final CV design, but earlier single-split RF/DNN results must not be presented as equivalent to the later buffered CV. Reproduce from declared source before reuse. The archived workspace's execution environment was not available for a fresh full rerun; existing test logs and saved metrics are evidence of prior execution, not a fresh reproducibility check.

## Review 3 extension: Steps 25–31

The prioritized experiment matrix is in `STEP24_EXPERIMENT_PLAN.csv`; acceptance gates are in `STEP24_ACCEPTANCE_CRITERIA.md`. In brief: obtain and qualify real covariates; rerun depth regression against a fixed spatial protocol; bound proxy-target performance; quantify waterbody-feature dependence; compare QIEA with budget-matched random search over repeated seeds; calibrate uncertainty; then seek independent spatial/temporal validation before treating the map as validated. Step 25 is an acquisition-and-data-QA gate, not permission to fill gaps with synthetic data or to rerun all existing experiments.

## Reproducibility status

The saved baseline artifacts are internally aligned for headline metrics (Step 17 CSV and Step 20 JSON agree, and the CV fold audit, predictions, checkpoints and trained model files are present). Step 21 provides saved uncertainty/sensitivity outputs. This review did not execute the project’s Python environment or rerun tests/models, so code-level reproducibility is **not freshly verified**. Re-run only the targeted checks and experiments specified in the plan after obtaining real source data and confirming the working project path.

## Highest-priority actions

1. Confirm whether a newer working checkout exists and designate it as the authoritative project before edits are transferred.
2. On a network-enabled machine, acquire source-backed rainfall and geology/lithology first; pursue soil, LULC, NDVI and lineaments only when usable coverage and provenance are available.
3. Rebuild feature stacks with explicit temporal/spatial alignment and nodata/provenance checks; freeze the current baseline as a versioned comparator.
4. Run the CGWB T_C depth benchmark and train-mean/location-only controls under a predeclared repeated spatial-block protocol.
5. Establish an independent validation source or sharply limit conclusions to sampled-well ranking; only then consider recalibration of map uncertainty.

**Exact Step 25 starting point:** use the authoritative working checkout (currently not present in the task folder; the archive review copy is at `work/Groundwater_Quantum_Project_Step23_archive/Groundwater_Quantum_Project/`). Begin by verifying current project path and recording hashes of the six absent-layer inventory, `data/DATA_INVENTORY.csv`, current feature stack and baseline metrics. Then attempt real rainfall and geology/lithology acquisition from the documented sources; make no model or map changes unless source files pass provenance, coverage, CRS, date and resolution QA. If they cannot be obtained, record the failed attempt and stop Step 25 at the data gate.


