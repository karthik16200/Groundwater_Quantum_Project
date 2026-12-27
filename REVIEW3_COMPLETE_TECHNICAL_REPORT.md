# Review 3 — Complete Technical Integration Report

**Official project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Scope:** Groundwater-potential mapping only  
**Integration date:** 31 October 2026  
**Status:** Step 33 integration complete. Existing Review 2 assets are preserved. No accepted predictor or target changed in Steps 24–32, so no model or final prediction was retrained.

## Executive finding

Review 3 adds a verified evidence record around the existing Review 2 model and map, plus experiments on data readiness, target quality, model comparisons, classical QIEA optimization, geographic separation, groundwater-depth time series, explainability, and uncertainty. The evidence does **not** validate the final map against independent groundwater-potential observations, demonstrate reliable geographic transfer, establish a QIEA benefit, or support causal hydrogeological claims. The PERENNIAL/DRY task remains a strongly imbalanced well-status proxy (25 DRY among 6,076 labels), while measured CGWB depth remains a separate regression and temporal-analysis outcome.

The old final map, Review 2 splits, model files, predictions, GIS products, and reports were not replaced. Step 25 accepted no new model feature, and Step 26 did not change the target. Retaining the existing final model and map is therefore the correct integration decision; retraining would not answer a new scientific question.

## What Review 2 established

Review 2 (Steps 1–23) assembled the Anantapur potential-mapping workflow, the accepted terrain/hydrology feature table, RF/DNN/CNN/classical QI-CNN implementations, buffered spatial out-of-fold evaluation, saved model artifacts, and GIS outputs. Step 22 selected the DNN under the predeclared main-family selection rule and generated a district map. Its continuous score is `1 − P(DRY)` and the five map classes are equal-area quintiles. This is a relative ranking based on a well-status proxy; it is neither a calibrated probability of groundwater potential nor a direct measurement of aquifer yield, water level, or sustainable availability.

The accepted table is `data/processed/final_groundwater_features_v2.csv` (6,277 total records: 6,076 proxy records and 201 measured-depth records). For the proxy classification, labels are 6,051 PERENNIAL and 25 DRY; DRY is the positive class in model metrics. The potential model stack uses eight raster layers, with aspect encoded as sine and cosine for nine model channels. A `well_density_per_km2` table field is not an accepted model channel. The accepted raster stack is 90 m, EPSG:32643, 2,064 × 1,909 cells. All four final Step 22 rasters were directly checked against it and match in dimensions, CRS, transform, and resolution.

Review 2 did not provide independent map validation. Its spatial cross-validation estimates prediction on held-out blocks from the same proxy-labelled sample system, not agreement with direct groundwater-potential truth.

## What Review 3 added and tested

| Step | Research question / work | Verified result |
|---|---|---|
| 24 | Which research gaps should govern the extension? | Prioritized missing real predictors, proxy-target and DRY-cluster limitations, depth-regression weakness, waterbody dependence, optimizer control, uncertainty, and independent validation. |
| 25 | Did new real predictors pass source and coverage checks? | CHIRPS v3 source data were retrieved and processed as a draft, but 423 of 6,277 point rows were NoData. The draft was excluded from the accepted feature table and map. No usable new feature was accepted; geology/lithology, soil, LULC, NDVI, and lineaments remain unavailable. |
| 26 | Can a consistent measured-depth target be predicted with existing covariates? | A November target was defined for 160 stations across 56 spatial blocks. RF did not beat the training-mean baseline; the negative/near-zero R² results do not justify replacing the classification target. |
| 27 | Do extended classifiers improve held-out proxy performance? | HGB had the highest pooled ROC-AUC (0.935), but DRY PR-AUC was 0.061 and DRY recall at 0.5 was 0.08 (2 of 25). No model is a supported winner. |
| 28 | Does classical QIEA improve CNN selection over equal-budget random search? | No reliable benefit was established. The paired DRY AP difference was +0.025 (QIEA minus random) with a wide exploratory 95% interval [−0.213, +0.287]. QIEA and mutation-off selected the same configurations and scores in all ten complete seed-fold pairs. |
| 29 | Does performance hold under greater geographic separation? | Performance varied and generally weakened in larger-separation stress designs, but fold/class support is sparse. A geographic cluster holdout left zero DRY examples for training and was explicitly infeasible. No districtwide transfer claim is supported. |
| 30 | What temporal patterns are present in the CGWB depth series? | The 5,755-record, 201-station panel shows shallower November than May depth in 1,205 same-station/year pairs (mean May-minus-November +3.247 m). No examined regional seasonal annual trend survived false-discovery adjustment. There were zero date-specific rainfall matches; no forecast model was fitted. |
| 31 | Are model explanations hydrogeologically stable? | Distance to waterbody often ranks highly, but explanations vary by model and within-block results weaken some global associations. The exceptionally strong location-only diagnostic (OOF AP 0.977) alongside only 25 clustered DRY labels flags geographic confounding. Explanations are associations, not causes. |
| 32 | Are model scores calibrated and robust? | All four raw OOF models have negative Brier skill against the prevalence-only baseline. Spatial PR-AUC intervals are broad; disagreement and seed/tree spread were quantified. Neither probability nor coverage distance is a calibrated error probability. |

Reproducible scripts, configurations, fold assignments, raw predictions, metrics, plots, and audit files remain at their canonical paths and are enumerated in `REVIEW3_EXPERIMENT_INDEX.csv` and `PROJECT_FILE_INDEX.csv`.

No independent conventional hydrogeological potential index was evaluated in Steps 24–32. The feature-group ablations and training-mean regression baseline are diagnostics, not a validated physical benchmark. Required verified aquifer/geology and other conditioning layers are unavailable, and DRASTIC is a groundwater-vulnerability method outside this project's scope. The report therefore does not present a conventional hydrogeological score as a competing groundwater-potential prediction.

## Verified baseline evidence

The classification values below are read from `outputs/metrics/step17_model_comparison.csv`, the saved metric summary derived from the five-fold spatial out-of-fold predictions for 6,076 proxy observations (25 DRY). The prevalence is 0.004115. DRY precision and recall use the existing 0.5 threshold. Average precision (AP/PR-AUC) and DRY class recall are emphasized because accuracy is dominated by PERENNIAL.

| Model | ROC-AUC | DRY AP / PR-AUC | Balanced accuracy | Macro F1 | DRY precision | DRY recall |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.8762 | 0.0929 | 0.5198 | 0.5334 | 0.2500 | 0.040 |
| DNN | 0.7924 | 0.1122 | 0.6322 | 0.5509 | 0.0693 | 0.280 |
| CNN | 0.8886 | 0.1059 | 0.7729 | 0.6080 | 0.1400 | 0.560 |
| QI-CNN (classical QIEA) | 0.8467 | 0.0762 | 0.7861 | 0.5647 | 0.0820 | 0.600 |
| Budget-matched random-search CNN control (Step 17) | 0.9050 | 0.1150 | 0.7557 | 0.5291 | 0.0455 | 0.560 |

These are descriptive pooled OOF summaries, not independent map-validation scores. The Step 28 repeated optimizer design has a different budget (eight candidate configurations per search and two complete seeds); its results must not be combined with or represented as a replication of Step 17's 42-evaluation search. Step 28's fixed CNN AP was 0.284 (SD 0.296), random-search CNN 0.133 (SD 0.127), QIEA-selected CNN 0.158 (SD 0.195), and mutation-off QIEA 0.158 (SD 0.195) across ten seed-fold pairs. Ten distinct QIEA configurations were selected in those ten runs (modal frequency 0.10), indicating low selection stability. The wide paired interval and identical mutation-off result leave the QIEA hypothesis unconfirmed.

For the separate November depth-regression target, the Step 26 spatially grouped results were: training-mean baseline R² −0.0163, MAE 4.589 m, RMSE 7.130 m; RF R² −0.0284, MAE 4.738 m, RMSE 7.171 m; Ridge R² −0.1115, MAE 4.958 m, RMSE 7.454 m. The Step 27 HGB repeat mean R² was −0.0588 (five repeats), also below the baseline. This is insufficient evidence for useful depth prediction with the present feature and observation support.

## Consistency and quality checks

| Check | Status | Evidence and interpretation |
|---|---|---|
| Target definition and label direction | GREEN | Proxy labels are explicitly PERENNIAL/DRY, with DRY positive in classification; CGWB depth is kept as a separate outcome. The target was not silently changed. |
| Feature inventory and authenticity | GREEN / YELLOW | Accepted inputs are the existing terrain/hydrology stack. Step 25's genuine CHIRPS draft fails coverage QA and remains excluded. CGWB depth is a secondary republication whose original agency email/package was not independently inspected. |
| CRS, raster geometry and alignment | GREEN | The accepted stack and four final Step 22 rasters share EPSG:32643, 90 m pixels, 2,064 × 1,909 shape, and the same affine transform. This verifies alignment, not source completeness or map accuracy. |
| Train/validation/test separation | GREEN | Step 27 uses spatial validation; Step 28 searches only inner folds and evaluates outer folds; Step 29's added runs used the development cohort and did not use the legacy final test to choose scales, fit, or score. |
| Spatial leakage and class support | YELLOW | Buffered fold audits record zero buffer violations and no shared test/train blocks where the design is feasible. Zero-buffer stress folds can have close neighbours and CNN patch-context overlap. Some large-buffer folds and the DRY cluster holdout are infeasible or single-class; none are hidden. |
| Model evaluation | YELLOW | Results are reproducible from saved OOF/fold files but are fragile due to 25 clustered DRY labels. ROC-AUC alone can look favorable while DRY AP, recall, and calibration remain weak. No stable winner or external generalization is shown. |
| QIEA fairness and interpretation | YELLOW | Step 28 matched search space, objective, folds, and eight unique configuration evaluations; CNN-fit counts differ slightly (random 15.8 vs QIEA 16.0 on average because one random configuration was invalid). The comparison is small and inconclusive. The optimizer is classical; no quantum advantage is claimed. |
| Temporal analysis | GREEN / YELLOW | Station/date/units/duplicate checks and station-grouped methods are documented. Month labels are not exact dates; spatial coordinate duplicates and uneven coverage constrain inference. Seasonal contrasts are descriptive, not causal. No forecast was run. |
| Explainability | YELLOW | Multiple methods and within-block permutations were used, but explanation rankings differ by architecture and are confounded by the clustered proxy outcome. They do not establish hydrogeological causation. |
| Uncertainty and calibration | YELLOW | Spatial blocks were used for resampling. Negative Brier skill for all models means raw OOF probabilities are not reliable confidence values. Only seven 5-km blocks contain DRY labels. |
| Execution environment and test coverage | YELLOW | The existing suite passes 114 tests, but it does not directly automate every Step 24–32 scientific analysis. Step 31 logged a scikit-learn model-serialization version warning (RF saved under 1.8.0, loaded under 1.9.1); finite predictions were returned, but exact explanation reproduction should use a pinned environment. |
| Final map validation | RED | The map has no independent groundwater-potential reference observations. Do not describe it as independently validated or use its proxy score as measured groundwater potential. Obtain independent, spatially distributed potential evidence before making that claim. |
| Reproducibility and software | GREEN | Step reports, configurations, raw result tables, scripts, folds, figures, and maps are retained and cross-indexed. The complete existing test suite passed: 114 tests. |

## Hypotheses and scientific conclusions

1. **New predictors improve the potential map:** not tested. No Step 25 layer passed the model-input acceptance gate, so no improvement can be claimed.
2. **Measured depth is a better replacement target:** not supported. Grouped regression did not beat its training-mean baseline, and depth is not interchangeable with the well-status proxy.
3. **An advanced classifier improves generalization:** not demonstrated. HGB's higher ROC-AUC coexists with low DRY AP/recall; spatial performance is unstable and no external region was tested.
4. **QIEA improves over budget-matched random search:** inconclusive and unsupported by the available repeated experiment. Its estimated AP advantage is imprecise, QIEA did not beat fixed CNN, and the mutation ablation was identical.
5. **Models transfer across geographically separated Anantapur areas:** not established. Wider separation reduces positive support and the DRY-cluster holdout cannot train on DRY examples.
6. **Season and year explain the observed depth series:** seasonal differences are present descriptively; no regional annual seasonal trend survives adjustment. Rainfall correlation and causation cannot be evaluated because date-specific rainfall was unavailable.
7. **Explanations reveal physical causes:** rejected as an interpretation. The saved methods describe model associations only, with strong location confounding and architecture differences.
8. **Raw model scores are dependable confidence values:** unsupported. All four have negative Brier skill against the prevalence baseline.

## Required next actions

The research blocker is acquisition of independent, geographically distributed groundwater-potential validation observations with dates, units, station locations, and documented provenance. Then qualify authentic geology/aquifer, rainfall time series, soil, LULC, NDVI, and lineament products through the Step 25 coverage, temporal, CRS, license, and completeness gates. Only accepted feature or target changes should trigger a versioned feature rebuild and retraining. Until then, retain the map as a proxy-derived relative index, preserve the negative and mixed findings, and do not claim calibrated probability, causal hydrogeology, quantum advantage, or districtwide generalization.
