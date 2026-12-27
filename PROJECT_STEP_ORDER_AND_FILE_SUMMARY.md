# Project File Summary and Step Order

**Official title:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Scope:** Groundwater-potential mapping only. Groundwater vulnerability and contamination vulnerability are out of scope.

## Package source and organization decision

The Desktop path supplied in the earlier request is an extracted project folder, not a `.zip` file. It contained 324 files. Its complete relative-path inventory was compared with the Step 27 working copy; every attached file was present, with no attached-only files. That working copy included the Step 24–27 deliverables and six updated status/provenance records. Step 28, Step 29, Step 30 and Step 31 materials have since been added to the same working copy. The Desktop source folder remains unchanged.

The project has not been physically rearranged. Existing script, data, model and report paths remain stable, so references and reproduction commands continue to work. The package includes `project_steps/STEP_01` through `project_steps/STEP_33`; each folder has a README and a `FILES.csv` manifest mapping that step to the original files without duplicating or moving them. The project-wide index lists every packaged file, including these step manifests, with its path, size, type, area, step reference and purpose. The index includes its own row, with its size left blank to avoid a self-referential file-size value.

## Project summary

This is an evidence-based groundwater-potential mapping project with two distinct outcomes:

- **PERENNIAL/DRY classification:** 6,076 SOI well-status records (6,051 PERENNIAL, 25 DRY). This is a well-status proxy, not direct groundwater-potential truth. All 25 DRY wells are spatially clustered, so existing spatial folds cannot demonstrate generalization to a separate DRY region.
- **CGWB groundwater-depth regression:** a separate measured outcome. Step 26 summarized the real station time series and found that current terrain/hydrology features do not beat the fold-specific mean baseline under spatial validation. The target is not interchangeable with the well-status proxy.

The accepted feature table remains data/processed/final_groundwater_features_v2.csv. Step 25 acquired authentic CHIRPS v3 source data but its draft failed coverage QA and is excluded; no new predictor was accepted, and geology/lithology, soil, LULC, NDVI and lineaments remain unavailable. Step 26 separated the well-status proxy from real CGWB depth and found November-target regression no better than the mean baseline. Step 27 added HGB but did not establish a winner. Step 28 found no reliable classical QIEA improvement over budget-matched random search. Step 29 found separation-sensitive and support-limited performance; the clustered DRY holdout was infeasible. Step 30 found seasonal depth differences, no adjusted significant regional seasonal trend, and no date-specific rainfall matches; forecasting was not run. Step 31 found model explanations vary and are confounded by location; associations are not causes. Step 32 found negative Brier skill for all raw OOF models and wide spatial PR-AUC uncertainty. Step 33 integrated these results without changing the accepted target or features or retraining the models. The final map still has no independent groundwater-potential validation, and the legacy final test split remained excluded from new design and tuning.

## Chronological step order

| Order | Work completed or planned | Evidence / current state |
|---|---|---|
| Steps 1–11 | Initial data preparation, target/feature development, baseline RF/DNN work, and first audit cycle | `STEP_1_TO_11_FINAL_AUDIT.md`, historical reports under `reports/`, and archived execution outputs |
| Steps 12–14 | Target/model validation corrections and project-scope/title correction; vulnerability work retained only in the historical archive | `PROJECT_STATUS.md`, `PROJECT_SCOPE_FINAL.md`, `archive/removed_vulnerability_scope/` |
| Step 15 | GIS integration and direct checks of CRS, alignment, coverage and layer quality | `STEP15_FINAL_GIS_INTEGRATION_REPORT.md` |
| Step 16 | Final feature-table rebuild and audit | `STEP16_FINAL_FEATURE_DATASET_REPORT.md` |
| Step 17 | Buffered spatial-CV RF, DNN, CNN and QI-CNN baseline; budget-matched random-search control; separate depth experiment; OOF evaluation | `reports/STEP17_MODEL_COMPARISON.md`, `outputs/metrics/step17_*`, `outputs/predictions/step17_*` |
| Step 18 | Scientific validation and project audit | `reports/STEP18_FINAL_SCIENTIFIC_AUDIT.md` |
| Step 19 | Search for real data improvements; no new feature was accepted | `STEP19_DATA_INTEGRATION_REPORT.md` |
| Step 20 | Consolidated final model evaluation without retraining | `STEP20_FINAL_MODEL_EVALUATION.md` |
| Step 21 | Explainability, descriptive uncertainty and feature sensitivity | `STEP21_EXPLAINABILITY_UNCERTAINTY_SENSITIVITY.md` |
| Step 22 | Final groundwater-potential map and GIS outputs | `STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md` |
| Step 23 | Reproducibility and scientific audit | `FINAL_SCIENTIFIC_AUDIT.md` |
| Step 24 | Review 3 gap analysis and research-extension planning | `STEP24_REVIEW3_GAP_ANALYSIS.md`, `STEP24_EXPERIMENT_PLAN.csv`, `STEP24_ACCEPTANCE_CRITERIA.md` |
| Step 25 | Verified real-data acquisition and integration gate; the rainfall draft failed coverage QA, so no new feature was accepted | `STEP25_DATA_IMPROVEMENT_REPORT.md`; missing-data register remains authoritative |
| Step 26 | CGWB target/temporal analysis; depth regression remains exploratory and separate | `STEP26_GROUNDWATER_TARGET_ANALYSIS.md`, `outputs/metrics/step26_*`, `outputs/figures/step26_*` |
| Step 27 | Extended spatial model benchmark; new HGB models evaluated, no winner, no final-map rebuild | `STEP27_EXTENDED_MODEL_BENCHMARK_REPORT.md`, `outputs/metrics/step27_*`, `outputs/predictions/step27_*` |
| Step 28 | Repeated classical QIEA versus budget-matched random-search experiment; two complete optimizer seeds, one incomplete seed excluded | `STEP28_QIEA_EXPERIMENT_REPORT.md`, `outputs/metrics/step28_*`, `outputs/predictions/step28_outer_predictions.csv`, `outputs/figures/step28_*` |
| Step 29 | Advanced spatial generalization; five block/buffer designs, baseline repeated, common model partitions, cluster holdout documented infeasible | `STEP29_SPATIAL_GENERALIZATION_REPORT.md`, `STEP29_SPATIAL_FOLD_METRICS.csv`, `outputs/configs/step29_*`, `outputs/metrics/step29_*`, `outputs/predictions/step29_outer_predictions.csv`, `STEP29_SPATIAL_VALIDATION_FIGURES/` |
| Step 30 | CGWB temporal groundwater-level analysis, seasonal comparisons, annual and station-level trends, spatial variation, rainfall time-match and forecast feasibility | `STEP30_TEMPORAL_GROUNDWATER_REPORT.md`, `STEP30_STATION_STATISTICS.csv`, `STEP30_TREND_RESULTS.csv`, `outputs/metrics/step30_*`, `STEP30_TEMPORAL_GROUNDWATER_FIGURES/`
| Step 31 | Hydrogeological explainability across saved RF, DNN, CNN and QI-CNN; permutation, SHAP, patch attribution, PDP, interactions and point maps | STEP31_HYDROGEOLOGICAL_EXPLAINABILITY_REPORT.md, STEP31_FEATURE_IMPORTANCE.csv, STEP31_EXPLAINABILITY_FIGURES/, outputs/metrics/step31_*, outputs/predictions/step31_local_attributions.csv |
| Step 32 | Uncertainty and robustness across RF, DNN, CNN and classical QI-CNN; calibration, spatial-block bootstrap, fold/repeat variability, disagreement, coverage, seed spread and input stress tests | STEP32_UNCERTAINTY_ROBUSTNESS_REPORT.md, STEP32_UNCERTAINTY_METRICS.csv, outputs/metrics/step32_*, outputs/predictions/step32_oof_uncertainty.csv, outputs/maps/step32/, outputs/figures/step32_uncertainty_robustness/ |
| Step 33 | Integrated Review 3 evidence, verified cross-step consistency, documented remaining issues, updated data register and reran the full test suite | `REVIEW3_COMPLETE_TECHNICAL_REPORT.md`, `REVIEW3_EXPERIMENT_INDEX.csv`, `REVIEW3_REMAINING_ISSUES.md`; 114 tests passed; no retraining |
| Step 34 onward | Prioritize independent groundwater-potential validation and verified recharge/aquifer layers; retain uncertainty limits until better evidence is obtained | Do not substitute the PERENNIAL/DRY proxy for direct potential validation; preserve spatial holdout integrity and the potential-only scope. |

### Suggested continuation after Step 33

Prioritize independent evidence for groundwater potential and verified hydrogeological predictors before further model development. The Step 30 CGWB depth-forecast design remains a separate optional regression study and must not be presented as validation of the potential map. If no independent potential evidence can be obtained, preserve that validation limitation rather than substituting the PERENNIAL/DRY proxy.

The historical `STEP24_EXPERIMENT_PLAN.csv` remains unchanged so its original proposal is preserved. Its Step 26/27 labels predate the actual work; follow this guide for the current chronology. The integrated findings and issue classification are in the Step 33 report and issue register.

## Directory guide

| Area | What it contains |
|---|---|
| `data/` | Raw, external, groundwater-observation and processed tables. `DATA_INVENTORY.csv` and `MISSING_DATA.md` record provenance and gaps. |
| `gis/` | District boundaries, source/legacy rasters, vectors, derived stacks and final GIS outputs. |
| `src/` | Feature processing, model training, optimization, validation, mapping, analysis and reporting scripts. |
| `models/` | Saved estimators, weights and preprocessing objects from earlier completed experiments. |
| `outputs/` | Versioned metrics, OOF/test predictions, maps, figures, configs and execution logs. |
| `results/`, `figures/`, `logs/` | Historical experiment artifacts retained at their original paths. |
| `reports/` and project-root Markdown/CSV files | Methodology, audit, status, scope, limitations and step reports. Newer Step 24–33 reports are at the root to match the existing project convention. |
| `tests/` | Existing project checks. They are preserved and were not changed for this organization pass. |
| `project_steps/STEP_01`–`STEP_33/` | Numbered step guides and manifests mapping each step to canonical files elsewhere in the project. |
| `archive/` | Historical/superseded work retained for provenance, including the removed vulnerability branch. |
| `notebooks/`, `presentation/`, `config/` | Existing analysis/presentation materials and project configuration. |

Current indexed file counts by project area (includes numbered step guides and manifests; generated Python/pytest caches are excluded):

| Area | Files |
|---|---:|
| archive/ | 12 |
| config/ | 1 |
| data/ | 37 |
| figures/ | 10 |
| gis/ | 39 |
| logs/ | 18 |
| models/ | 18 |
| outputs/ | 181 |
| project_steps/ | 67 |
| Project-root documents | 45 |
| reports/ | 22 |
| results/ | 35 |
| src/ | 60 |
| STEP29_SPATIAL_VALIDATION_FIGURES/ | 9 |
| STEP30_TEMPORAL_GROUNDWATER_FIGURES/ | 6 |
| STEP31_EXPLAINABILITY_FIGURES/ | 8 |
| tests/ | 6 |
| **Total indexed files** | **574** |

## Recommended reading order

1. `README.md` — project setup and overall structure.
2. `PROJECT_STATUS.md` and `PROJECT_SCOPE_FINAL.md` — current state and scope.
3. `data/DATA_INVENTORY.csv` and `MISSING_DATA.md` — data provenance and gaps.
4. `reports/FINAL_LIMITATIONS.md` — interpretation limits before using any result.
5. Step 24 gap analysis and acceptance criteria — why the later work was selected.
6. Step 25 data report — which source data passed or failed the integration gate.
7. Step 26 target/temporal report — measured depth results and target separation.
8. Step 27 benchmark report — current model comparisons and their limitations.
9. Step 28 optimizer experiment report — repeated comparison, convergence and limitations.
10. Step 29 spatial-generalization report — fold-level transfer diagnostics and limits.
11. Step 30 temporal groundwater report — station-level depth, seasonal contrasts, trends and forecast design.
12. Step 31 explainability and Step 32 uncertainty reports — model association and reliability limits.
13. `REVIEW3_COMPLETE_TECHNICAL_REPORT.md` and `REVIEW3_REMAINING_ISSUES.md` — integrated findings and open evidence gates.
14. `REVIEW3_EXPERIMENT_INDEX.csv` and `PROJECT_FILE_INDEX.csv` — experiment evidence and complete package inventory.

No datasets, model weights, maps, predictions or existing reports were moved or deleted to create this order guide. The Desktop source folder remains untouched.


