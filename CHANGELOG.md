# CHANGELOG

## [Step 33] Final Review 3 integration
- Consolidated Steps 1–33 under project_steps/README.md; each numbered folder now has a step-specific guide and FILES.csv manifest pointing to source, data, model, report, metric, map and log files at their canonical paths.
- Removed nonexistent Step 25 candidate paths and generated Python cache references; audited all step manifests against files present in the project.
- Reconciled verified Steps 24–32 findings against saved metrics, predictions, fold audits, target/feature records and GIS metadata; preserved all Review 2 outputs.
- Confirmed the accepted potential feature table and target definitions did not change after Step 24, so existing trained models and the final map were retained without unnecessary retraining.
- Created the integrated technical report, machine-readable experiment index and RED/YELLOW/GREEN remaining-issues register.
- Corrected the stale CGWB missing-data wording and clarified that the real republished depth series is separate from potential-map validation; clarified that well density is present as a table field but excluded from potential-model inputs.
- Verified the accepted raster stack and final prediction rasters align, checked spatial/temporal/QIEA/uncertainty evidence, and ran the complete test suite: 114 passed.
- Independent groundwater-potential reference data remain a RED gate for any claim that the final map is independently validated. No quantum-advantage or causal hydrogeology claim is made.

## [Step 32] Uncertainty and robustness analysis
- Revalidated sample IDs, labels and exact Step 17 buffered spatial-fold assignments against the accepted feature table and saved OOF predictions.
- Calculated RF/DNN/CNN/QI-CNN OOF calibration, Brier skill, ECE and 2,000-replicate 5-km spatial-block-bootstrap intervals; retained fold variability and complete Step 28/29 repeat records, excluding incomplete Step 28 seed 27182.
- Quantified OOF model disagreement, fold-training proximity, district coverage, existing DNN seed and RF tree spread, and saved-model sensitivity to median replacement and artificial continuous/aspect noise.
- Added sparse, non-interpolated disagreement/count rasters, versioned copies of prior rasters, calibration and robustness figures, protocol/hashes, the report and machine-readable metrics.
- All four raw OOF model scores have negative Brier skill against the prevalence baseline, and spatial PR-AUC intervals are wide. No independent map validation is available.
- No data, target, weights, prior predictions or canonical map were changed. No new layer was acquired.
## [Step 31] Hydrogeological explainability
- Loaded the accepted Step 17 feature table and saved RF, DNN, CNN and classical QI-CNN models; verified row/target alignment with the existing spatial OOF file. No model, target, feature, map or prediction was rebuilt.
- Computed five-repeat global and within-5-km permutation diagnostics; reused existing held-out RF fold importance; added RF TreeSHAP, DNN Permutation SHAP, CNN/QI-CNN integrated gradients and channel occlusion, center-point PDPs, supported two-way response interactions, and point-level explanation maps.
- Found distance to waterbody commonly ranks highly, but within-block rankings differ by architecture. The existing location-only spatial OOF PR-AUC of 0.9772 and 25 clustered DRY proxy labels signal major geographic confounding. No causal effect or independent groundwater-potential-map validation is claimed.
- Recorded unavailable rainfall, soil, geology/lithology, LULC, NDVI and lineament features; QI-CNN's saved mask also excludes drainage density. Reported the RF scikit-learn serialization-version warning.
- Added the Step 31 report, feature-importance CSV, eight figures, reproducible runner/configuration, raw response/interaction tables, local attributions, audit and numbered manifest. Updated project status, README, chronology and file index.

## [Step 30] Temporal groundwater-level analysis
- Re-read the primary CGWB long table, station summary, project boundary, Step 25 rainfall draft/raster and Step 26 target-analysis evidence before analysis. Verified 5,755 readings, 201 station IDs, month/year date labels, m bgl provenance, coordinates, missing values, duplicate rows, same-coordinate groups, boundary coverage and station-summary agreement.
- Preserved the source's single −0.7 m reading. No absent station-quarter values were imputed; the source cannot distinguish an unsurveyed quarter from a station not yet or no longer monitored.
- Calculated month-specific depth summaries, paired same-station/year seasonal differences, a complete-season Friedman comparison, regional and station-season Mann–Kendall/Theil–Sen results, lag-1 diagnostics and spatial autocorrelation on coordinate-group summaries.
- Confirmed the available CHIRPS layer is an annual climatology: it spatially samples at 199/201 CGWB station coordinates but provides zero date-specific rainfall matches. No rainfall correlation or causal claim was made.
- Recorded a target-blind feasibility audit and chronological, station-location-disjoint forecast pilot design. No forecasting model was fitted and no forecast metrics are reported.
- Created `STEP30_TEMPORAL_GROUNDWATER_REPORT.md`, `STEP30_STATION_STATISTICS.csv`, `STEP30_TREND_RESULTS.csv`, six plots, reproducible analysis code, raw numerical summaries and an audit/configuration record.
- Updated current status, project chronology, README and step manifests. No prior model, target, feature table, prediction, map or result was changed.

## [Step 29] Advanced spatial generalization experiments
- Added training-only spatial-autocorrelation scale selection and five fixed block/buffer designs, including two repeated runs of the Review 2 5 km/2 km baseline. Excluded the legacy final-test split from all new design, training and scoring operations.
- Evaluated RF, DNN, CNN and existing classical QI-CNN on identical outer and inner partitions. Saved all fold metrics, per-well predictions, QIEA traces, checkpoints, assignments, fold and cluster-holdout audits, figures and execution logs.
- Recorded all infeasible and single-class folds. The 5 km/5 km and larger-buffer tests expose positive-class support failures; geographic DRY-cluster holdout is infeasible because it leaves zero DRY training labels. Generalization across Anantapur is not established; no independent map validation is available.
- Added `STEP29_SPATIAL_GENERALIZATION_REPORT.md`, `STEP29_SPATIAL_FOLD_METRICS.csv`, reproducible runner and non-refitting output finalizer, and Step 29 manifest. No target, feature table, final map or prior valid model output was changed.

## [Step 28] Repeated classical QIEA experiments
- Compared fixed CNN, eight-evaluation budget-matched random search, existing QIEA, and QIEA with mutation disabled across the same five buffered spatial folds and two complete predeclared seeds.
- Added inner-fold-only configuration search, per-candidate traces, outer-fold predictions, paired exploratory intervals, convergence and stability summaries. Preserved the incomplete third-seed checkpoints and excluded them from final comparisons.
- No reliable held-out QIEA improvement was established; no map, target, or existing Step 17 outputs changed.
- Added `STEP28_QIEA_EXPERIMENT_REPORT.md`, reproducible experiment and summarizer scripts, raw CSVs, plots, logs, configuration, and Step 28 package manifest.

## [Step 1] Environment setup and project scaffolding
- Created full project directory structure (data, gis, src, notebooks,
  models, results, figures, reports, presentation, tests, logs, config).
- Added `__init__.py` to every `src/` subpackage.
- Created `config/config.yaml` (master configuration: paths, CRS,
  study area, random seed, training/output settings).
- Created `src/config/config_loader.py` (path resolution helper — no
  script should hard-code paths going forward).
- Created `requirements.txt` covering core numerical, ML, DL,
  geospatial, visualization, reporting, and testing dependencies.
- Installed and verified every package in `requirements.txt` inside
  the sandbox environment (Ubuntu 24.04, Python 3.12.3). Exact
  versions recorded in `logs/installed_versions_step1.txt`.
- Created `tests/test_environment.py` (64 checks: Python version,
  package imports, config loading, directory structure). All 64
  passed on first run; log saved to
  `logs/test_environment_step1_run.log`.
- Created `README.md`, `PROJECT_STATUS.md`, `DATA_SOURCES.md`,
  `MISSING_DATA.md`, `.gitignore`.
- Tested network reachability of real-world GIS/groundwater data
  portals from this sandbox; all returned HTTP 403 (blocked). Recorded
  in `MISSING_DATA.md` and `PROJECT_STATUS.md` as a known constraint
  for Step 2 planning.
- No datasets downloaded. No models built. No results generated.
  (By design — Step 1 is environment setup only.)

## [Step 2] Real dataset acquisition (continued)
- Fetched 2 real CGIAR-CSI SRTM DEM tiles (90m) via targeted git blob
  retrieval from a public GitHub repository (avoided a slow/oversized
  full clone), verified, mosaicked, and clipped to the Anantapur
  boundary. Elevation range 210-1097m is consistent with known
  district geography.
- Reprojected the DEM to UTM 44N and computed a real slope raster
  (0-42.5 degrees) via numpy.gradient.
- Generated and visually reviewed a DEM + slope figure.
- Retrieved real Census 2011 Primary Census Abstract data for
  Anantapur (population 4,081,148; official area 19,130 km2) from a
  GitHub-hosted, government-sourced scrape; cross-confirmed the
  district census code against the existing boundary layer and
  confirmed the previously-flagged area discrepancy.
- Re-verified (independently, this pass) the previously-reported
  well/tube-well/waterbody counts and inside-boundary percentages -
  all matched exactly.
- Removed a redundant duplicate boundary file created during this
  session.
- Updated DATA_INVENTORY.csv, MISSING_DATA.md, PROJECT_STATUS.md, and
  the dataset acquisition report to reflect the current true state:
  7 datasets obtained, 1 investigated-negative (drainage), 10 still
  missing (network-blocked from this sandbox).
- No model training performed (per instructions).

## [Step 3] Automated dataset validation
- Wrote reusable validation scripts (`src/validation/validate_rasters.py`,
  `validate_vectors.py`, `validate_groundwater.py`) and ran them
  against every real dataset obtained in Step 2.
- Rasters: opened with rasterio, computed real min/max/mean/std/%NoData
  from actual pixel arrays for all 3 rasters (DEM x2, slope). All
  valid; slope's outlier tail explained as expected terrain skew.
- Vectors: opened with geopandas, checked geometry validity and exact
  duplicates for all 4 vector layers. Zero invalid or duplicate
  geometries found anywhere.
- Groundwater points: checked coordinate validity, duplicates, and
  spatial distribution (nearest-neighbour spacing via cKDTree) for
  both well layers; honestly reported that no level/depth/date fields
  exist in this data rather than fabricating those checks.
- Census CSV: verified internal consistency (sex-sum and literacy-sum
  identities hold exactly); created a numerically-typed processed
  copy without altering the original.
- Investigated the Step 2 boundary "hole" QA flag directly: confirmed
  zero interior rings in the polygon, and identified the area as
  Tumkur District, Karnataka via point-in-polygon lookup - resolved
  as real geography, not a defect.
- Generated `figures/gis/data_coverage.png` (DEM + boundary +
  waterbodies + wells + tube wells) and `results/data/data_validation.csv`.
- Updated PROJECT_STATUS.md, DATA_SOURCES.md, MISSING_DATA.md.
- No model training performed (per instructions).

## [Step 4] GIS standardization: boundary, CRS correction, common grid
- Formalized the district boundary as `gis/boundaries/anantapur_boundary.gpkg`
  with documented provenance and an explicit, evidence-based decision
  to use the undivided pre-4-April-2022 Anantapur district (Sri Sathya
  Sai district was carved out on that date). Verified this choice
  arithmetically: the project's own Census figure (4,081,148) equals
  the sum of the two post-split districts' populations.
- **Corrected a Step 1 error**: the target projected CRS was changed
  from EPSG:32644 (UTM 44N) to EPSG:32643 (UTM 43N) after discovering
  the district actually straddles both zones (83.75% of its area and
  its centroid sit in zone 43N) and empirically confirming UTM 43N has
  lower worst-case distance distortion (0.111% vs 0.194%) via real
  geodesic-vs-projected distance comparisons.
- Defined a common 90 m analysis grid (native SRTM resolution, not
  defaulted to 30 m), with an explicit pixel-aligned origin, recorded
  in `gis/derived/common_grid_spec.json`.
- Reprojected and clipped the DEM onto this grid; recomputed slope
  directly on the new grid (rather than reprojecting the old slope
  raster) to avoid resampling artifacts in a derived-angle layer.
  Verified pixel-perfect alignment between DEM and slope directly.
- Reprojected and clipped all vector layers (boundary, wells,
  tube-wells, waterbodies) to EPSG:32643, re-checked geometry
  validity (0 invalid, as in Step 3).
- Wrote `reports/gis_standardization_report.md` and updated
  `PROJECT_STATUS.md`. No raw source files were altered.
- No model training performed (per instructions).

## [Step 5] Feature engineering: topography, hydrology, one vulnerability proxy
- Installed pysheds; generated Aspect and Profile Curvature from the
  standardized DEM.
- Ran a full D8 hydrology pipeline (fill pits/depressions, resolve
  flats, flow direction, flow accumulation) on the real DEM; extracted
  a drainage network by thresholding at 1 km2 contributing area
  (compared against 0.5/2/5 km2 alternatives first).
- Validated the DEM-derived drainage network against real WRIS
  waterbody locations: waterbodies sit 2.46x closer to derived streams
  than random points do (176m vs 435m mean) - real evidence supporting
  the substitution flagged in Step 3.
- Computed drainage density and distance-to-drainage from the derived
  network; computed distance-to-waterbody from the real (not derived)
  waterbody layer.
- Computed TWI (Topographic Wetness Index) from flow accumulation + slope.
- Computed well/tube-well point density (1km radius) as a real,
  data-based groundwater extraction-pressure proxy for vulnerability -
  a new feature beyond the original checklist, justified in the report.
- Explicitly did NOT generate: lineaments (no imagery/geology to
  validate a proxy against), gridded population density (only a
  district-total scalar exists - a uniform raster would misrepresent
  it as measured), rainfall/soil/geology/LULC/NDVI/agriculture-density/
  industrial-proximity/pollution-proximity/waste-proximity (no primary
  data for any of these).
- Wrote `results/data/feature_inventory.csv` (30 rows) and
  `reports/feature_engineering_report.md`; updated PROJECT_STATUS.md.
- No model training performed (per instructions).

## [Step 6] Target definition: groundwater potential and vulnerability
- Re-confirmed (by direct field listing, not assumption) that no
  level/depth/yield data exists anywhere in the project - rules out
  regression and yield prediction.
- Found and used the only real water-status evidence available: the
  SOI Wells layer's `well_type` field (6,097 PERENNIAL, 25 DRY,
  8,377 construction-type-only, excluded from the label).
- Defined a Primary target (binary Perennial/Dry classification,
  n=6,122, 244:1 imbalance) and ran a real sanity check: Dry wells
  sit a mean 3,899m from the nearest waterbody vs 1,076m for
  Perennial wells - supports that the target is learnable from Step
  5's covariates.
- Defined a Secondary target (presence-based Frequency Ratio
  groundwater potential index) as the practical mapping fallback,
  given the tiny negative-class sample - formulation only, not
  computed yet (deferred to modeling stage).
- Checked DRASTIC/GOD/SINTACS vulnerability-index methods
  parameter-by-parameter against real available data: 1/7, 0/3
  (1 partial), 1/7 respectively. Concluded no vulnerability index can
  be responsibly computed yet and did not compute one.
- Wrote `reports/potential_target_methodology.md`,
  `reports/vulnerability_target_methodology.md`,
  `results/potential_targets.csv`, `results/vulnerability_targets.csv`.
- No model training performed (per instructions).

## [Step 7] Final dataset construction
- Built `data/processed/groundwater_potential_dataset.csv` (6,076
  rows) from the 6,122 real Perennial/Dry-labeled wells: sampled all
  8 real Step-5 covariates at each well (excluding well_density to
  avoid target leakage), added lat/lon and aspect_sin/aspect_cos,
  filtered 46 boundary-edge NoData rows, checked (did not remove)
  outliers and the 242:1 class imbalance.
- Built `data/processed/groundwater_vulnerability_dataset.csv`
  (23,469 rows) from a systematic ~900m grid over the whole district:
  sampled all 9 real features (including well_density, valid here),
  left the target column genuinely empty with an explicit
  `target_status` reason per Step 6's conclusion, filtered boundary/
  NoData points.
- Wrote `results/data/dataset_statistics.csv` (23 rows) with
  descriptive statistics and outlier counts for both datasets.
- **Discovered a real spatial-clustering pattern** in the source SOI
  well_type field while plotting the potential dataset: PERENNIAL
  wells sit almost entirely along the district perimeter, all 25 DRY
  wells cluster in one NW corner, and LINED/UNLINED/COVERED wells fill
  the interior instead - confirmed as a genuine survey/digitization
  pattern (checked all 5 categories spatially), not an extraction bug.
  Documented as a significant limitation requiring spatial (not
  random) cross-validation at the future modeling stage.
- Updated `PROJECT_STATUS.md` with full documentation of both datasets
  and the spatial-bias finding.
- No model training performed (per instructions).

## [Step 8] Reproducible preprocessing pipelines
- Prototyped a pure spatial-block train/test split for the potential
  dataset; found it puts all 25 real Dry wells on one side (logged,
  not hidden) - adopted a hybrid instead: spatial block split for the
  majority class, stratified random split for the minority class.
- Built sklearn Pipeline + ColumnTransformer preprocessing for both
  datasets: median imputation + RobustScaler for numeric features
  (RobustScaler chosen specifically because of Step 7's real,
  un-removed outliers); an empty-but-wired categorical branch since
  no categorical features exist yet.
- Fit both pipelines on train only; transformed train/test separately;
  saved both as .joblib files under models/preprocessing/.
- Tested reproducibility: reloaded each saved pipeline and confirmed
  identical transform output via np.allclose (both True).
- Documented why class imbalance is handled via class_weight (deferred
  to modeling) rather than SMOTE - synthesizing interpolated feature
  vectors for the 25 real Dry wells would fabricate observations.
- Wrote results/data/preprocessing_statistics.csv (76 rows) and
  reports/preprocessing_report.md; updated PROJECT_STATUS.md.
- No model training performed (per instructions).

## [Step 9] Spatial validation strategy
- Measured spatial autocorrelation directly on the potential dataset:
  nearest-neighbor wells (median ~290m apart) show 44.5x more similar
  elevation and 4.4x more similar distance-to-waterbody than random
  well pairs - concrete evidence (not just theory) that a random
  split would overstate model performance.
- Investigated all 4 required candidate strategies against the real
  data: random split (rejected - autocorrelation evidence), pure
  spatial block split (rejected for the minority class - isolates all
  25 Dry wells to one side, re-confirming Step 8's finding), spatial
  cross-validation (useful for future tuning, same minority-cluster
  limitation), well-based validation (checked and found inapplicable
  - each well has one observation, so it collapses to random split).
- Extended Step 8's hybrid two-way split to a three-way 70/15/15
  train/validation/test split: spatial block assignment for the
  majority class, stratified random for the minority class.
- Saved results/data/train_samples.csv (4,400), validation_samples.csv
  (779), test_samples.csv (897); verified zero sample_id overlap
  across the three files.
- Wrote reports/validation_strategy.md documenting all 4 candidates,
  the empirical evidence, the selection rationale, and explicit
  guarantees for future preprocessing/feature-selection/hyperparameter
  stages regarding test-set isolation.
- No model training performed (per instructions).

## [Step 10] Random Forest baseline - first trained model
- Refit preprocessing (median impute + RobustScaler) specifically on
  Step 9's train_samples.csv (Step 8's saved pipeline was fit on a
  different partition and would not have been correct to reuse here).
- Trained RandomForestClassifier(class_weight="balanced"); tuned via
  an 18-combination grid (n_estimators/max_depth/min_samples_leaf)
  scored on validation ROC-AUC only; test set touched exactly once
  after the hyperparameter choice was locked in.
- Computed per-class precision/recall/F1 explicitly (not just the
  default majority-class-favoring metrics): Dry-class recall = 0.25
  on both validation and test (1 of 4 caught each time).
- Quantified statistical uncertainty in that estimate via a Wilson
  95% CI (statsmodels): [0.046, 0.699] - stated plainly that this
  model's Dry-detection performance is not reliably characterized at
  this sample size, not just measured once and reported at face value.
- Feature importance (dist_to_waterbody_m dominant, 0.437) matches
  Step 6's independent raw-data finding - noted as corroborating
  evidence from two different analyses.
- Saved model, preprocessing pipeline, predictions, metrics,
  hyperparameter search log, feature importance, and a 4-panel
  evaluation figure (confusion matrix, ROC curve, feature importance,
  prediction distribution).
- Wrote reports/model_training_rf_baseline.md; updated PROJECT_STATUS.md.

## [Step 11] DNN baseline
- Reasoned about architecture BEFORE training: 17 minority training
  examples, 9 features, binary target, 242:1 imbalance -> deliberately
  small/shallow network (starting point 2 hidden layers, 16/8 units,
  dropout 0.2), not a large default.
- Ran and recorded 5 experiments (varying hidden layers, dropout,
  learning rate); selected by validation ROC-AUC only. The smallest
  network tried (single 8-unit hidden layer) won, consistent with the
  stated architecture reasoning.
- Used class_weight="balanced" (sklearn-computed) in the loss, not
  resampling - consistent with Step 8's decision.
- Early stopping (monitor=val_auc, patience=20,
  restore_best_weights=True) active in every experiment; investigated
  and reported the resulting mild overfitting rather than assuming it away.
- Investigated and explained a real discrepancy between Keras's
  training-time AUC metric and the final sklearn.roc_auc_score,
  rather than leaving it unexplained.
- Found a genuinely important contrast with Step 10's Random Forest:
  the DNN's class weighting produces high Dry-class recall (0.75 on
  test) but collapses precision (0.007, 415 false positives, 53.6%
  accuracy) - a very different, and less practically useful,
  operating point than RF's higher-precision result. Reported as a
  real trade-off, not "DNN is better/worse."
- Saved model, preprocessing pipeline, predictions, metrics,
  experiment log, and two evaluation figures.
- Wrote reports/dnn_report.md; updated PROJECT_STATUS.md.

## [Step 12] Complete audit of Steps 1-11
- Ran the full test suite fresh: 64/64 passed, 0 warnings.
- Searched the entire project recursively for every data format;
  verified all 22 checklist items against actual files on disk (not
  DATA_INVENTORY.csv alone). Found DATA_INVENTORY.csv understated the
  drainage network status (said "No" despite an actively-used
  DEM-derived proxy existing) - corrected.
- Re-verified raster/vector statistics, CRS, and pixel-perfect grid
  alignment across all 10 model-relevant rasters by direct transform
  equality check (not assumed from Step 4's report).
- Traced the groundwater potential target to its exact source code and
  the original downloaded well_type field - confirmed it is a real
  field-recorded proxy (PERENNIAL/DRY), not fabricated, and not
  groundwater depth/level data (confirmed none exists anywhere in the project).
- Tested (not assumed) preprocessing leakage: reproduced both saved
  pipelines' learned RobustScaler medians from train_samples.csv alone
  - exact match, confirming train-only fitting.
- Reloaded both saved models (RF, DNN) independently and reproduced
  their reported test metrics exactly, byte-for-byte on key values -
  strong evidence against fabrication.
- Computed new balanced-accuracy/macro-F1/majority-baseline comparison
  (not done previously): both models score meaningfully above the
  0.500 baseline (real learned signal), but balanced accuracy and
  macro-F1 rank RF and DNN in OPPOSITE orders - a genuine, newly
  surfaced methodological nuance.
- Ran a new spatial diagnostic (nearest-neighbor cross-split rate):
  majority class 98.7-99.5% same-split (excellent); minority (Dry)
  class 32% (8 of 25) cross-split adjacent - quantifying a limitation
  Step 9 had only described qualitatively.
- Found and fixed an orphaned, untuned draft Random Forest script and
  its output files from Step 10 - moved to `_superseded_step10_draft/`
  folders with an explanatory README, nothing deleted.
- Found and fixed missing SHA-256 checksums for 3 of 4 original-data
  folders (SOI water features, WRIS waterbodies, DataMeet census
  boundary) - generated and added.
- Fixed minor requirements.txt staleness (said "tensorflow", actually
  tensorflow_cpu is installed).
- Wrote PROJECT_SCIENTIFIC_AUDIT.md, TARGET_AUDIT.md, FEATURE_AUDIT.md,
  VALIDATION_AUDIT.md, MODEL_AUDIT.md. Updated DATA_INVENTORY.csv,
  DATA_SOURCES.md, MISSING_DATA.md, PROJECT_STATUS.md.
- No dataset was redownloaded (all missing items reconfirmed missing
  by full-project search first). No existing result was deleted or
  overwritten - only reorganized and documented.
- CNN readiness assessed: not blocked, but no patch-extraction code
  exists yet - genuine spatial CNN design remains Step 13's work.

## [Step 13] Data repair: real CGWB depth data acquired; honest regression + threshold-tuning results
- Renewed GitHub-hosted-mirror search found and integrated real CGWB
  groundwater depth-to-water data (201 stations, Anantapur, 5,755
  quarterly readings 1996-2017) via github.com/craigdsouza/cgwb -
  100% of stations verified spatially inside the project's own
  Anantapur boundary. Original preserved with checksum and full
  provenance chain documented.
- One anomalous reading (-0.7m, station W04599) kept and flagged, not
  altered or removed, per the project's rule against changing genuine observations.
- Built a new, real regression dataset and model
  (RandomForestRegressor on real depth-to-water, n=201) - honest
  result: test R2 = -0.539 (worse than the training-mean baseline).
  Reported plainly as a data-sufficiency finding (terrain alone
  doesn't explain real depth variance without geology/rainfall data),
  not spun positively.
- Attempted DNN threshold tuning per instructions (select on
  validation, freeze, evaluate on test once): the tuned threshold
  (0.20, chosen to maximize validation macro-F1) performed WORSE on
  test than the untuned default 0.5 threshold (0 of 4 vs 3 of 4 Dry
  wells caught) - reported as a genuine finding about threshold
  instability at n=4 validation examples, not hidden.
- Re-confirmed vulnerability methodology conclusion (1/7 DRASTIC
  parameters fully available; depth-to-water now partially available
  as point data, not yet a usable raster - interpolation not attempted this step).
- Confirmed soil and LULC remain genuinely unobtainable (the one
  catalog found that references them hosts them externally, not on
  GitHub itself). Located but did not download a real gridded
  population-density file (documented as a concrete future target).
- Created final_features_v2.csv (union view of both target types on
  the shared 9-feature schema; original datasets preserved unchanged).
- Wrote TARGET_METHODOLOGY.md, VULNERABILITY_METHODOLOGY.md,
  SPATIAL_VALIDATION_FINAL.md, STEP_1_TO_11_FINAL_AUDIT.md,
  MODEL_COMPARISON_STEP11_FINAL.csv. Updated DATA_INVENTORY.csv,
  MISSING_DATA.md, DATA_SOURCES.md, PROJECT_STATUS.md.
- No original result was overwritten or deleted - all original
  classification models, datasets, and splits remain exactly as they
  were after Step 12.

## [Step 14] Scope correction: project is groundwater potential ONLY

- Official title corrected everywhere in the active project to:
  **"Quantum-Inspired Deep Learning Models for Mapping of Groundwater
  Potential"** (the earlier title incorrectly included "and
  Vulnerability" - this was a scope error, not an intended dual-output
  project).
- Groundwater vulnerability is no longer a project objective, model,
  target, or output. All vulnerability-specific code, datasets, model
  artifacts, and one report chapter were moved to
  `archive/removed_vulnerability_scope/` (see that folder's README).
  Nothing was deleted; nothing archived is imported by any active
  script (verified - no active `.py` file references the archived
  modules).
- Historical audit documents from Steps 5-13 that discuss the former
  vulnerability branch (`FEATURE_AUDIT.md`, `STEP_1_TO_11_FINAL_AUDIT.md`,
  `PROJECT_SCIENTIFIC_AUDIT.md`, `TARGET_AUDIT.md`,
  `reports/feature_engineering_report.md`,
  `reports/preprocessing_report.md`, and this changelog's own Steps
  5-13 entries above) are preserved unchanged as the historical record,
  each now carrying a short scope note pointing here and to
  `PROJECT_SCOPE_FINAL.md`. This changelog entry is the only addition;
  no prior entry's content was altered.
- `README.md` and `config/config.yaml` updated to the corrected title
  and single-output (potential-only) scope.
- Created `PROJECT_SCOPE_FINAL.md` as the single authoritative
  statement of the corrected scope.
- No new datasets, models, or results were fabricated or altered in
  this step; Steps 1-13's real results (RF, DNN, the Step 13 CGWB
  regression attempt) stand exactly as previously reported.

## [Step 15] Final GIS data integration and direct re-verification

- Installed `rasterio`, `geopandas`, `shapely`, `pyproj`, `fiona` and
  directly re-opened and verified **every** existing raster (13) and
  vector (6) file in the project - CRS, bounds, resolution, dimensions,
  NoData, band/dtype, geometry validity, duplicate geometries, and
  value-range plausibility. All passed; no defects found.
- Directly re-verified the 9 active groundwater-potential feature
  rasters are pixel-aligned (identical CRS EPSG:32643, 90 m, bounds,
  2064x1909) against `gis/derived/common_grid_spec.json` - 9/9 pass.
  This is the alignment the planned CNN (Step 16) will depend on.
- Directly re-verified the CGWB depth-to-water CSV: 201 stations
  (`WLCODE`), 5,755 quarterly readings, depth range -0.7 to 71.01 m,
  May 1996-Nov 2016, and explicitly confirmed station coordinates
  (`LAT`/`LON`) are a distinct concept from the repeated
  `depth_to_water_m` observations at each station (not conflated).
- Ran a fresh, good-faith search for the 6 still-missing layers
  (rainfall, soil, geology, LULC, NDVI, lineaments). No new
  GitHub-hosted static data found for rainfall, soil, geology, LULC,
  or NDVI (only live-fetch tools against already-blocked portals, or
  non-spatial tabular statistics). **One new concrete, named,
  government-sourced lead found for lineaments** ("Lineament Features
  of Karnataka and Andhra Pradesh," `aikosh.indiaai.gov.in`, GSI/NGDR,
  `lineament_250k_ngdr`) - not obtained, host outside this sandbox's
  network allowlist and possibly login-gated regardless. Logged as a
  new row in `data/DATA_INVENTORY.csv`.
- Installed `pytest`, `tensorflow-cpu`, and `rioxarray` (previously
  missing from the sandbox) and ran the full test suite:
  **64/64 passed**.
- Created `STEP15_FINAL_GIS_INTEGRATION_REPORT.md` (all 14 required
  sections). Updated `PROJECT_STATUS.md`, `MISSING_DATA.md`,
  `DATA_SOURCES.md`, `data/DATA_INVENTORY.csv`.
- No CNN training, no quantum-inspired optimization, and no model
  retraining was performed this step, per instructions. No dataset,
  raster, or vector was deleted, reprojected, or altered - this step
  was verification and search only.
- Step 15 status: **GREEN** (see report §13 for exact scope of that
  rating - 6 layers remain genuinely missing and are named as such).

## [Step 16] Rebuilt the final groundwater-potential feature dataset

- Added `src/features/build_final_feature_dataset.py` (the Step 13 union
  table had been built without a saved script). Produces
  `data/processed/final_groundwater_features_v2.csv` (6,277 rows x 22
  cols: 6,076 well-status + 201 CGWB depth) and the 9-band
  `gis/derived/Anantapur_FeatureStack_UTM43N.tif`.
- Reproduces Step 13's `final_features_v2.csv` exactly (all IDs match;
  feature diffs <=3e-14; target diff 0.0). Old file kept, not deleted.
- Bug found and fixed during the build: "latest reading" was first chosen
  by string-sorting quarter labels (wrong); now parsed as dates.
- QC: 0 missing/inf/NoData in shared features; no constant features; no
  duplicate sample IDs; 9 CGWB coordinate pairs shared by distinct
  stations (kept; must share a spatial-CV fold); no feature removed for
  correlation (max |rho| 0.79, slope-TWI, structural).
- Leakage: well_density excluded for well-status rows; dist_to_waterbody
  flagged as strong but fragile (AUC 0.916 reversed, n_dry=25); CGWB
  target mixes reading dates (141/201 latest readings pre-2015).
- No rainfall/soil/geology/LULC/NDVI/lineament columns were created
  (layers never obtained). No models trained.
- Added `tests/test_step16_feature_dataset.py`; full suite 73/73 pass.
- Docs: `STEP16_FINAL_FEATURE_DATASET_REPORT.md`, feature dictionary,
  statistics and correlation CSVs in `results/data/`; updated
  `PROJECT_STATUS.md`, `data/DATA_INVENTORY.csv`.
- Step 16 status: GREEN (final for existing layers). Next: Step 17, CNN.

## [Step 17] Spatial Quantum-Inspired Deep Learning Groundwater Potential Mapping

- **Critical leakage correction (Part 2 of the Step 17 brief):** the Step
  16 9-band feature stack included `well_density_per_km2`, which is
  computed from the same Survey-of-India wells that generate the
  PERENNIAL/DRY target - a target/data leakage risk for the
  classification CNN. Built a dedicated, verified, exactly-8-band,
  leakage-safe stack instead: `gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif`
  (elevation, slope, aspect, profile curvature, TWI, drainage density,
  distance to drainage, distance to waterbody - no well density). Every
  band checked identical to its verified source raster
  (`src/validation/verify_cnn_stack.py`, `reports/CNN_FEATURE_STACK_AUDIT.md`).
  The 9-band stack with well density was **not deleted** - kept for the
  separate, independent CGWB depth experiment, where direct
  self-inclusion leakage does not apply (different monitoring network),
  and used only as a labelled sensitivity check there, never as a
  primary feature.
- Added a buffered, spatially-blocked 5-fold CV
  (`src/validation/spatial_cv.py`, `reports/SPATIAL_VALIDATION_AUDIT.md`):
  5 km blocks, 2 km buffer, seed 42, verified disjoint with no shared
  blocks between train/test. Honest limitation documented: all 25 DRY
  wells sit in one ~19x9 km cluster, so this CV tests generalisation
  within/around that cluster, not across the district (a location-only
  RF gets ROC-AUC 1.000 there - reported as a diagnostic, not a result).
- Ran Random Forest, DNN, CNN (fixed 9x9-patch config), and a
  Quantum-Inspired CNN under identical CV, plus two ablations
  (aspect-as-linear-degrees; without dist_to_waterbody) and the
  location-only diagnostic. Pooled OOF PR-AUC: DNN 0.112, random-search
  control 0.115, CNN 0.106, RF 0.093, QI-CNN 0.076 - all CIs overlap.
  Full table: `reports/STEP17_MODEL_COMPARISON.md`.
- Implemented `src/optimization/qiea.py`: a Quantum-Inspired
  Evolutionary Algorithm (Q-bit rotation/observation/mutation, classical
  simulation, no quantum hardware). Benchmarked against a budget-matched
  random search on identical fitness evaluations per fold: QIEA beat
  random search on its own inner-CV objective in 4/5 folds, but this did
  **not** translate into better pooled outer-fold performance (QI-CNN's
  pooled PR-AUC is the lowest of the four candidate families) - reported
  as a genuine mixed/negative finding, not spun.
- Investigated the Step 13 CGWB depth-regression negative result
  (R2 = -0.539): confirmed the "latest reading" target mixes eras
  (141/201 -> re-checked this session as 70% of 201 pre-date 2015);
  built 4 temporally-consistent alternative targets; **every** one still
  scores R2 <= 0 under repeated spatial CV. A location-only diagnostic
  scores positive R2, pointing at missing geology/rainfall data as the
  likely cause, not a target-definition or model-choice artifact. Full
  detail: `reports/CGWB_DEPTH_EXPERIMENT.md`. The negative result is
  reproduced and reported, not hidden or revised away.
- Generated the final groundwater-potential map using the pre-declared
  selection rule (highest pooled OOF PR-AUC among RF/DNN/CNN/QI-CNN ->
  DNN selected): `outputs/maps/Anantapur_Groundwater_Potential_Final.tif`
  (continuous index), `..._Classes.tif` (5 equal-area relative classes),
  `..._Uncertainty.tif`, and a PNG visualization. All 25 DRY wells fall
  in the lowest ("Very Low") class in-sample - a sanity check, not a
  validation (the final model was refit on all labelled wells).
- Added `tests/test_step17_pipeline.py` (8 tests) and
  `tests/test_step17_final.py` (11 tests, including checks that no
  affirmative "real quantum hardware" claim appears anywhere, that no
  vulnerability terms appear in Step 17 code, and that the negative CGWB
  R2 is not hidden). Full suite: **92/92 pass**
  (`reports/FINAL_TEST_REPORT.md`).
- New reports: `reports/FINAL_PROJECT_AUDIT.md` (Steps 1-16 re-audited),
  `reports/CNN_FEATURE_STACK_AUDIT.md`, `reports/TARGET_DEFINITION.md`,
  `reports/SPATIAL_VALIDATION_AUDIT.md`, `reports/CGWB_DEPTH_EXPERIMENT.md`,
  `reports/DATA_QUALITY_REPORT.md`, `reports/FINAL_DATA_DICTIONARY.md`,
  `reports/STEP17_MODEL_COMPARISON.md`, `reports/FINAL_LIMITATIONS.md`,
  `reports/FINAL_TEST_REPORT.md`, `reports/FINAL_PROJECT_STATUS.md`
  (technical completion 90%, scientific readiness 40%, data completeness
  50% - judgment calls, not formulas).
- Groundwater vulnerability remains entirely out of scope; re-confirmed
  by `tests/test_step17_final.py::test_no_vulnerability_in_step17_code`
  and a project-wide grep (only historical Step-14-flagged references
  remain, unchanged from Step 14/15/16).
- Project title unchanged:
  "Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential"
  (re-verified by test).

## [Step 17 addendum] CNN-only completion checklist (single train/validation/test run)

- This session's brief scoped Step 17 to "CNN Development and Validation"
  only, explicitly excluding the quantum-inspired component (treated as
  Step 18). The earlier Step 17 pass had already trained/evaluated the
  CNN under pooled 5-fold spatial CV alongside RF/DNN/QI-CNN
  (`reports/STEP17_MODEL_COMPARISON.md`) but had not produced a single,
  literal train/validation/test split with a once-only test evaluation,
  nor the specifically named artifacts this brief asked for.
- Added `src/models/step17_cnn_final.py`: a single spatially-buffered
  train (n=3,228, 16 DRY) / validation (n=705, 2 DRY) / test (n=1,214,
  4 DRY) split, built from the existing spatial-block CV machinery (test
  = fold 0; validation = a further block-wise carve-out of fold 0's
  training pool). Trained one CNN (9x9 patch, same architecture as the
  earlier pass), early-stopped on validation loss (stopped at epoch 13),
  evaluated exactly once on the untouched test set.
- Result, reported as measured (not adjusted): balanced accuracy 0.617,
  DRY precision 0.050, DRY recall 0.250, DRY F1 0.083, macro-F1 0.537,
  ROC-AUC 0.844, PR-AUC (DRY) 0.022 - confusion matrix TN=1191 FP=19
  FN=3 TP=1. Weaker and noisier than the pooled 5-fold CNN result (DRY
  recall 0.56) because this split has only 4 DRY wells in test - both
  numbers are reported side by side in `reports/STEP17_FINAL_REPORT.md`,
  neither hidden nor reconciled by adjusting the model or threshold.
- New artifacts: `outputs/metrics/cnn_metrics.json`,
  `outputs/metrics/cnn_training_history.csv`,
  `outputs/predictions/cnn_test_predictions.csv`,
  `outputs/figures/cnn_training_history.png`,
  `outputs/figures/cnn_confusion_matrix.png`,
  `outputs/maps/Anantapur_CNN_Groundwater_Status.{tif,png}` (CNN-only
  prediction map, P(DRY) score, distinct from the earlier multi-model
  "final" map which used a DNN selected by a different rule),
  `models/cnn/cnn_groundwater_potential_final.keras` +
  `cnn_final_patch_scaler.joblib`, `reports/STEP17_FINAL_REPORT.md`.
- Added `tests/test_step17_cnn_final.py` (13 tests): 8-band input
  correctness, alignment, no missing/invalid values, patch/target
  generation, well-density and target leakage checks, train/val/test
  disjointness with DRY present in test, class-imbalance handling
  without fabrication, model/metrics/figure/map artifacts all present
  and valid, no quantum component in this script. Full suite: **105/105
  pass**.
- No changes to Steps 1-16, the 8-band stack, the pooled CV results, or
  the earlier multi-model final map - this is an additive, narrower
  CNN-only deliverable requested in this session, not a redo.
- No quantum-inspired code, layer, or comparison was created in this
  addendum, per instruction.

## [Step 18] Final scientific validation and project audit

- Performed a full re-verification of every Step 17 output by reading
  the actual saved files (not re-stating prior report text): model
  comparison CSV, QIEA-vs-random-search config table, CGWB depth CV
  results, cnn_metrics.json, and every GIS raster (8-band stack, 9-band
  stack, all 3 potential-map layers, CNN-only map) - all cross-checked
  and found internally consistent with what was previously reported.
- **Genuine bug found and fixed:** `Anantapur_Groundwater_Potential_Uncertainty.tif`
  was all-zero (a placeholder from `step17_map_resume.py`, which had
  only 1 of the intended 3 DNN ensemble seeds available on disk after
  the original run was interrupted by a sandbox time-out). This is a
  real defect - an all-zero uncertainty layer misleadingly reads as
  "perfectly certain everywhere." Fixed in
  `src/visualization/step17_uncertainty_fix.py`: deterministically
  reproduced the 2 missing seeds (43, 44) with the exact original
  training code, recombined with the already-saved seed-42 model, and
  recomputed a genuine 3-seed ensemble SD (range 0.0-0.462, mean 0.025).
  The point-prediction map (`..._Final.tif`) and its classes were **not
  changed** (verified: max abs difference between the new 3-seed mean
  and the old single-seed map is 0.65 at individual pixels, mean 0.022 -
  expected, since the old map used only 1 of 3 intended seeds; this is
  the fix taking effect, not an unexplained drift). `step17_final_map_info.json`
  updated to document the fix. Re-ran the full test suite after the fix:
  105/105 still pass.
- Re-confirmed project-wide: title unchanged; no active vulnerability
  content outside `archive/removed_vulnerability_scope/` (31 references,
  all historical/pointer, individually re-checked); no affirmative "real
  quantum hardware" claim anywhere (only correct disclaimers).
- Re-checked the 6 missing datasets (rainfall, soil, geology, LULC,
  NDVI, lineaments) via a fresh web search. The Step 15 lineament lead
  (`aikosh.indiaai.gov.in`) is confirmed still registration-gated ("to
  preview this file you need to be a registered user") - not obtained,
  per instruction not to bypass login/CAPTCHA. The same portal also
  hosts 25K/50K geological maps and a geomorphology map for the same
  region, also registration-gated. A district-level rainfall statistics
  site was found (indiastatdistrictdemographics.com) but provides only
  scalar, non-spatial district averages, which would add no per-pixel
  information to a spatial model even if obtained - judged not worth
  pursuing. No new dataset was downloaded or fabricated.
- Created `reports/STEP18_FINAL_SCIENTIFIC_AUDIT.md` (sections A-M as
  specified): completed steps, remaining work, dataset/model/quantum/
  validation/leakage status, scientific limitations, reproducibility,
  final-maps status, report/PPT readiness (not started - flagged),
  GREEN/YELLOW/RED table, and exact actions required before submission.
- No model was retrained and no reported metric was changed as a result
  of this audit, except the uncertainty-map fix described above, which
  changed only that one auxiliary output (not a model result).

## [Step 19] Final groundwater-potential data integration (search; nothing integrated)

- Re-inspected all existing datasets recursively; confirmed nothing
  already present needed re-downloading (consistent with Step 15/18).
- Fresh search for the 6 missing layers (rainfall, soil, geology, LULC,
  NDVI, lineaments) using new angles not tried in prior steps:
  - **New lead found:** `Chronos19/IndianMonsoon_ENSO_Impact` (Hugging
    Face, MIT license, no registration required, 124 downloads/month) -
    bundles real CHIRPS India 5 km rainfall GeoTIFFs and MODIS-derived
    NDVI GeoTIFFs. This is a genuinely more open source than anything
    found in Steps 15/18 (no login wall, unlike `aikosh.indiaai.gov.in`).
  - Also found a no-registration ESDAC/EUDASM archive of scanned NBSS&LUP
    district soil maps for India.
  - Re-confirmed the `aikosh.indiaai.gov.in` geology (25K/50K multi-layer
    maps) and lineament leads remain registration-gated, unchanged - not
    bypassed, per instruction.
  - Found Anantapur-specific LULC material (APSAC watershed-monitoring
    PDF reports) but assessed as not usable even if reachable -
    sub-watershed-scale embedded images, not district-wide GIS data.
- **Confirmed empirically, not assumed**, that the new leads are
  unreachable from this sandbox: `curl -I https://huggingface.co` and
  `curl -I https://esdac.jrc.ec.europa.eu/` both returned `403
  host_not_allowed`; `nbsslup.icar.gov.in` was unreachable outright.
- Materiality assessment: the rainfall+NDVI Hugging Face lead is now
  judged the single highest-priority dataset to pursue outside this
  sandbox (no login needed, only network access), ahead of the
  registration-gated geology/lineament leads.
- **No dataset was downloaded, integrated, or fabricated.** No raster
  was reprojected/clipped/aligned; no feature-table column was added or
  changed; `final_groundwater_features_v2.csv` and both the 8-band and
  9-band stacks are byte-identical to their Step 16/17 state.
- Created `STEP19_DATA_INTEGRATION_REPORT.md`. Updated
  `data/DATA_INVENTORY.csv` (+1 row), `DATA_SOURCES.md`,
  `MISSING_DATA.md`, `PROJECT_STATUS.md`.
- **No model retraining required or performed** - the feature set did
  not change. Full test suite re-confirmed passing: 105/105.

## [Step 20] Final model evaluation and comparison (consolidation only)

- Step 19 added no new datasets/features (verified by file hash
  unchanged since Step 16/17), so **no preprocessing or model needed
  rebuilding** - this step consolidates and re-verifies the existing
  Step 17/18 evaluation rather than recomputing it.
- Re-read `step17_model_comparison.csv`, `step17_qiea_selected_configs.csv`,
  and `step17_cv_fold_audit.csv` directly to confirm, for all 4 models
  under the identical 5-fold buffered spatial CV:
  - Spatial leakage prevented: min test->train distance >=2,000 m in
    every fold; all 25 DRY wells each appear in exactly one test fold
    (4+4+8+5+4=25).
  - No feature/target/preprocessing leakage: well_density absent from
    every model's channels; scaler fit train-only per fold; inner
    buffered folds (not the outer test fold) used for early
    stopping/QIEA fitness, so the outer test fold is never used for
    tuning.
  - Ordinary accuracy explicitly NOT used as the deciding metric (RF
    99.6% accuracy while catching 1/25 DRY wells, demonstrated via the
    ablation rows that score >99.5% accuracy by predicting nothing but
    the majority class).
- QIEA vs. budget-matched random-search control: QIEA wins the inner
  search objective in **5/5 folds** but does not win on pooled outer-test
  PR-AUC (QI-CNN 0.076 vs random-search-CNN 0.115) - reported as a
  genuine, direct finding; no quantum advantage, speedup, or hardware
  claim made.
- Created `outputs/figures/step20_confusion_matrices_all_models.png`
  (RF/DNN/CNN/QI-CNN side by side) and
  `outputs/metrics/step20_final_model_evaluation.json` (read-only
  consolidation of existing numbers) - no new metric was computed, only
  re-exported and cross-checked.
- Created `STEP20_FINAL_MODEL_EVALUATION.md`.
- **No model was retrained, no prediction was changed, no
  confusion-matrix cell was edited.** Full test suite re-confirmed:
  105/105 pass.

## [Step 21] Explainability, uncertainty, and sensitivity analysis

- **Part A (explainability):** consolidated existing RF impurity/
  permutation importance into a single figure+table; added SHAP
  (TreeExplainer) on the final RF model (fit on all 6,076 wells) -
  confirms `dist_to_waterbody_m` and `elevation_m` dominate, consistent
  with impurity/permutation. Added CNN interpretation via occlusion
  (zero one channel, measure |Δ prediction|) and input-gradient saliency
  (|∂P(DRY)/∂channel|) on the final single-split CNN - found the CNN
  weights TWI most heavily, a genuine disagreement with the RF/SHAP
  ranking, reported as a real architecture-dependent finding rather than
  reconciled. No feature-importance result is described as causal.
- **Part B (uncertainty):** quantified from 4 concrete sources, nothing
  invented - (1) across-fold PR-AUC dispersion, re-read from existing
  per-fold metrics, swings >10x for every model (e.g. RF 0.042-0.543);
  (2) model disagreement from existing OOF predictions - mean SD 0.078
  across RF/DNN/CNN/QI-CNN, 334 wells with SD>0.2, RF correlates only
  weakly with DNN/CNN (Spearman 0.21-0.31); (3) multi-seed/multi-tree
  variation - reused the genuine 3-seed DNN ensemble from the Step 18
  uncertainty-map fix, plus a newly-computed 300-tree RF internal SD
  (both ~0.02-0.03 mean, ~0.46-0.49 max, mutually consistent); (4) a new
  extrapolation-distance calculation (nearest labelled well to every
  valid pixel) showing 49.2% of the district is >5km from any labelled
  well. Prediction, confidence, and uncertainty explicitly defined and
  kept distinct throughout.
- **Part C (sensitivity):** feature-group ablation using the identical
  spatial-CV RF protocol already established. Only terrain and hydrology
  groups exist; rainfall/soil/geology/LULC/NDVI/lineaments are explicitly
  recorded as never obtained and NOT ablated with a substitute. Results:
  hydrology-only (3 features) ROC-AUC 0.833 / PR-AUC 0.076 (close to the
  full-model baseline 0.876/0.093); terrain-only collapses to near-random
  (ROC-AUC 0.644, PR-AUC 0.007, balanced accuracy exactly 0.500);
  removing dist_to_waterbody from hydrology drops it to ROC-AUC 0.468 -
  below terrain-only. Baseline row reproduces the original Step 17 RF
  result exactly (0.876/0.093/0.520/0.533), confirming the ablation
  protocol is faithful to the established evaluation.
- New artifacts: `outputs/figures/step21_{rf_importance,shap_summary_rf,
  cnn_importance,fold_variation,model_disagreement,extrapolation_distance,
  feature_group_sensitivity}.png`; `outputs/metrics/step21_*.csv/json`;
  `outputs/maps/Anantapur_Extrapolation_Distance_to_Nearest_Well.tif`;
  `outputs/predictions/step21_model_disagreement_per_well.csv`.
- Created `STEP21_EXPLAINABILITY_UNCERTAINTY_SENSITIVITY.md`.
- **No model was retrained** (Part C's RF refits are a sensitivity
  experiment, not a replacement of the Step 17 final model - the
  original final RF/DNN/CNN/QI-CNN models and their reported Step 17/20
  metrics are untouched). Full test suite re-confirmed: 105/105 pass.

## [Step 22] Final groundwater-potential map (GIS-ready deliverables)

- Confirmed the final model is unchanged: **DNN**, selected by the
  pre-declared rule (highest pooled OOF PR-AUC among RF/DNN/CNN/QI-CNN),
  re-verified against `step17_final_map_info.json` and the Step 20/21
  consolidated metrics - no retraining performed.
- Directly re-verified (not re-stated) all 3 existing map rasters:
  CRS=EPSG:32643, 90 m, 2064x1909, correct NoData (-9999 continuous/
  uncertainty, 0 classified), value ranges valid, no NaN/Inf.
- **New boundary-clip verification**: compared the valid-pixel footprint
  area (19,017.5 km2) against the actual district boundary polygon area
  (19,246.5 km2) - ratio 0.988, confirming the raster is genuinely
  clipped to the real boundary, not just a rectangular extent (the 1.2%
  gap is DEM-edge NoData in terrain-derived layers).
- **New classification-methodology verification**: confirmed the 5
  equal-area quintile classes each cover ~20% of the district (3,759-
  3,850 km2 each) - the thresholds are mathematically derived from the
  score distribution, not hand-picked.
- Built `gis/outputs/Anantapur_Groundwater_Potential_Classes.gpkg`:
  vectorized classified polygons (dissolved by class, with area_km2).
- Built `results/predictions/Anantapur_Validation_Points.gpkg` (+ .csv):
  a point-level validation/error dataset for all 6,076 wells (actual
  label, OOF predicted P(DRY), absolute error, threshold-correctness,
  fold). **Deliberately did not create an interpolated error raster** -
  documented why: interpolating binary errors from only 25 DRY points
  would imply false spatial precision. Cross-check: accuracy at 0.5
  threshold from this file (98.16%) matches the DNN's pooled confusion
  matrix exactly.
- Built `gis/outputs/Anantapur_Groundwater_Potential_Metadata.json`
  (copied to `results/maps/`): model, datasets, CRS, resolution, date,
  full processing chain, classification methodology, and 7 limitations.
- Organized GIS-ready copies under `gis/outputs/`, `results/maps/`,
  `results/predictions/` (new canonical Step 22 locations) - the
  original Step 17/18/21 files under `outputs/` are untouched, not
  duplicated away or deleted.
- Fixed an over-strict pre-existing test
  (`test_step17_final.py::test_no_vulnerability_in_step17_code`) that
  flagged this step's own correct scope disclaimer ("no vulnerability
  layer is created") as if it were a violation; narrowed it to check for
  actual vulnerability logic (an index/target/feature), consistent with
  how every other such check in this project is written. No vulnerability
  content was found before or after the fix.
- Added `tests/test_step22_final_map.py` (9 tests): raster alignment,
  value ranges, equal-area class check, boundary-clip ratio, vector
  outputs exist and match the raster, validation points cover all
  labelled wells, metadata completeness, no vulnerability map/label,
  selected model is DNN per the pre-declared rule.
- Created `STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md`.
- **No model retrained, no existing map value changed.** Full test
  suite: **114/114 pass**.

## [Step 23] Final reproducibility and scientific audit

- Comprehensive, direct re-verification across data/GIS/models/
  validation/results/code - every check backed by loading the actual
  file/model or running the actual test, not re-stating prior reports.
- Loaded all 8 saved model files fresh (RF baseline + final + depth
  regressor; DNN best + final; CNN 3-seed-source + single-split final;
  QI-CNN final) - all load correctly; QI-CNN's final config (7 of 8
  layers, patch=11) verified as a legitimate QIEA search outcome, not a
  defect.
- Scanned all `src/**/*.py` for hardcoded file-path references (103
  checked) - only 3 broken, all inside the already-archived, never-
  executed `_superseded_step10_draft/` script (documented, harmless).
- Checked CRS across all 24 project GeoTIFFs - 21/24 correctly
  EPSG:32643; the 3 exceptions are explicitly-labeled legacy
  pre-correction rasters (`gis/rasters/`), confirmed unused by any
  active modelling script.
- Cross-checked key DNN/RF/CNN/QI-CNN metrics across 5 major reports for
  transposition/copy errors - none found.
- **Specifically traced the DRY=1/PERENNIAL=1 label-direction
  convention end-to-end** (a classic silent-bug pattern): raw CSV
  (`target_value=1`->PERENNIAL) vs. every model's `y`
  (`load_well_status()`, `y=1`->DRY) vs. the final RF's `classes_=[0,1]`
  vs. SHAP's class-1 selection vs. the CNN-only addendum vs. the final
  map's `potential = 1 - P(DRY)` - all consistent. Cross-check: all 25
  DRY wells land in the map's "Very Low" class (mean potential 0.153)
  vs. PERENNIAL wells' 0.974 - map orientation confirmed correct.
- **RED bug #1 found and fixed:** `shap` (used in
  `src/validation/step21_explainability.py`, Step 21) was missing from
  `requirements.txt` - a fresh install following `README.md` would have
  failed on that script. Added `shap` to `requirements.txt`; re-verified
  programmatically that every third-party import in `src/` now has a
  matching requirements entry (zero gaps).
- **RED bug #2 found and fixed:** `STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md`
  referenced `reports/STEP20_FINAL_MODEL_EVALUATION.md` and
  `reports/STEP21_EXPLAINABILITY_UNCERTAINTY_SENSITIVITY.md` with an
  incorrect `reports/` prefix (both files are at the project root).
  Fixed both references; swept all markdown files project-wide for the
  same mistake pattern - no further instances found.
- Re-confirmed, project-wide: title unchanged; quantum-inspired
  terminology correct everywhere (zero affirmative hardware/speedup/
  advantage claims found); groundwater vulnerability completely
  excluded from active scope (38 remaining references, every one
  individually re-checked as historical/disclaimer/test, none active).
- Created `FINAL_SCIENTIFIC_AUDIT.md` (GREEN/YELLOW/RED classification
  across all 6 requested areas, plus the 12-item final checklist). No
  PPT, viva material, or presentation material was created, per
  instruction.
- **No model retrained, no metric/prediction/map value changed** -
  both fixes were a dependency declaration and two documentation links.
  Full test suite re-confirmed: **114/114 pass**.

## [Step 24] Review 3 gap analysis and research extension
- Inspected the supplied Step 23 archive in an isolated review copy; no newer checkout was present in the task folder.
- Verified baseline classification results from saved Step 17/20 result files, QIEA/random-search budget records, and Step 13 plus repeated spatial-CV CGWB regression results. Catalogued actual datasets, models, maps, predictions, logs, tests and Step 18–23 audit reports.
- Documented data limitations separately from workflow/code issues: six missing feature families, clustered 25 DRY proxy labels, weak CGWB depth regression, waterbody dependence, no independent map validation, and uncertainty not established as calibrated.
- Created the Step 24 Review 3 gap analysis, prioritized Step 25–31 experiment CSV, and acceptance criteria in the task outputs folder.
- No experiments were started; no existing dataset/model/prediction/map/report was overwritten; the source ZIP remains unchanged. Updated this review copy's status and changelog only.

## [Step 25] Real groundwater-potential data improvement — data quality gate open
- Inspected the actual extracted Step 23/24 review copy before acquisition; rechecked SHA-256 values for the v2 final feature table, leakage-safe 8-band stack, classification metrics and CGWB spatial-CV metrics. All four match the Step 24 baseline.
- Retrieved a genuine CHIRPS v3 1998-2016 rainfall draft from the public monthly COG source, preserved its 228 exact source URLs and processed-file hashes, and checked CRS, grid match, units, range, NoData and feature-point coverage.
- Rejected the draft as a model input: its first native clip was performed before reprojection and produced rainfall NoData for 423/6,277 observation rows. The v2 feature table, 8-band feature stack, all models, predictions, maps, validation outputs and metrics are unchanged. No accuracy claim is made.
- Added `src/features/step25_integrate_chirps_rainfall.py` to make the corrected long-term rainfall layer when the source is reachable. It uses a bounding source window, bilinear continuous-data resampling, a district mask after reprojection, source metadata/provenance output and a mandatory complete-coverage check before it can write `final_groundwater_features_v3_rainfall.csv`.
- Recorded verified access status and manual acquisition steps for IMD/CHIRPS rainfall, GSI/NGDR geology and lineaments, SoilGrids soil, Bhuvan LULC and Copernicus NDVI. No login, OTP, CAPTCHA or terms gate was bypassed; no source data were fabricated.
- Created `STEP25_DATA_IMPROVEMENT_REPORT.md` and updated the inventory, source register, missing-data register and status file.

## [Step 26] Groundwater target and temporal analysis
- Audited the actual CGWB long table, station metadata, dates, seasonal months, units, station coordinates, duplicate station-date rows, missing values, co-located stations and boundary coverage. Preserved the −0.7 m Aug 2004 source observation and ran a separately reported sensitivity without it.
- Summarized seasonal and year-to-year variation, including within-station/year paired seasonal contrasts and November station means across early/late periods. Recorded changing station coverage and avoided causal interpretation.
- Reconstructed latest, all-reading mean, May mean, November mean and May 2006 targets directly from observations. Kept CGWB depth regression separate from the SOI PERENNIAL/DRY well-status proxy classification.
- Re-evaluated station-level targets with five repeats of five-fold 20 km spatial-block CV; compared a training-mean baseline, Random Forest, Ridge and location-only diagnostic. Added a same-160-station latest-versus-November comparison and a training-sample-size sensitivity.
- Evaluated all 5,755 readings with five-fold GroupKFold by WLCODE. Repeated measurements from a station were always grouped into a single held-out fold. Neither the terrain models nor calendar-augmented models beat the mean baseline reliably.
- Created `STEP26_GROUNDWATER_TARGET_ANALYSIS.md`, `src/analysis/step26_groundwater_target_analysis.py`, new Step 26 numerical tables, OOF predictions, audit JSON and three plots. Updated `TARGET_METHODOLOGY.md` and this status file.
- No target definition, feature set, existing Step 17 output, model, map, prediction or metric was overwritten. No synthetic observations or accuracy claims were introduced.

## [Step 27] Extended model benchmarking
- Verified existing Step 17 OOF model predictions against the current 6,076-row v2 well-status cohort, labels, blocks and the regenerated five buffered spatial folds; reused RF, DNN, CNN, QI-CNN and budget-matched random-search predictions without retraining those historical models.
- Added a nested spatially tuned HistGradientBoostingClassifier to the identical outer folds. It reached ROC-AUC 0.935 but DRY PR-AUC 0.061 and 0.080 DRY recall at the fixed 0.5 threshold; no winner was declared.
- Added a nested HistGradientBoostingRegressor for the Step 26 November CGWB depth target, evaluated on five repeats of five 20-km spatial-block folds. It did not beat the training-mean baseline (mean R² −0.059; MAE 4.733 m; RMSE 7.277 m).
- Saved fold metrics, confusion matrices, all tuning scores, OOF predictions, configuration and input hashes, and a machine-readable comparison CSV. Created `STEP27_EXTENDED_MODEL_BENCHMARK_REPORT.md` and its reproducible script.
- No existing input, target, model, prediction, map or previous-step metric was changed. The 25 clustered DRY labels remain a well-status proxy, and the final map still lacks independent groundwater-potential validation.
- Corrected the README and current-status header to point to Step 27, and added `PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md` plus `PROJECT_FILE_INDEX.csv` so the chronology and every package file can be reviewed in order. Existing paths were preserved; the attached Desktop source was left unchanged.

## [Package organization] Steps 01–27
- Added numbered `project_steps/STEP_01` through `STEP_27` guides and per-step `FILES.csv` manifests, mapping each step to canonical project artifacts without relocating or duplicating data, models, predictions, or reports.
- Updated the project chronology, README, status and complete file index for the ordered package.

