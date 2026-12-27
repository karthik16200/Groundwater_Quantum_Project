# STEP 27 — EXTENDED MODEL BENCHMARKING

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Scope:** Groundwater-potential mapping only.  
**Status:** Benchmark completed on the Step 23 archive review copy, 18 October 2026.

## Main finding

The existing Step 17 classification results were checked against the current well-status table and regenerated spatial-fold assignments, then compared with a new, nested histogram-gradient-boosting classifier. The new classifier had the highest pooled ROC-AUC (0.935), but its DRY average precision was 0.061 and it identified only 2 of the 25 DRY wells at the fixed 0.5 threshold. The random-search CNN control had the highest pooled DRY average precision (0.115), while CNN and QI-CNN had higher DRY recall at that threshold. The metrics trade off, their intervals are broad, and the DRY labels come from one compact cluster. **No model is declared a winner, and these results do not validate a district-wide groundwater-potential map.**

For the separate, measured groundwater-depth task, the new gradient-boosting regressor did not beat the fold-specific training-mean baseline. Its mean R² over five spatial-CV repeats was −0.059 (SD 0.033), with MAE 4.733 m and RMSE 7.277 m. The measured-depth regression and PERENNIAL/DRY proxy classification remain separate tasks.

## Data and target used

The classification benchmark used `data/processed/final_groundwater_features_v2.csv`, the accepted feature table. The Step 25 rainfall draft remains excluded because it failed point-coverage QA. The current classification cohort contains **6,076** observations: **6,051 PERENNIAL and 25 DRY** (DRY prevalence 0.41%). The 25 DRY wells occupy one small geographic cluster; the five Step 17 test folds contain 4, 4, 8, 5 and 4 DRY wells. PERENNIAL/DRY is an SOI well-status proxy, not a direct measurement of groundwater potential.

Classification inputs are the nine Step 17 encoded terrain/hydrology channels: elevation, slope, profile curvature, TWI, drainage density, distance to drainage, distance to waterbody, and sine/cosine aspect. The table and leakage-safe CNN raster stack SHA-256 values are recorded in `outputs/configs/step27_model_configurations.json`.

The independent regression task used the actual CGWB station data and the Step 26 **T_C post-monsoon target**: each station's mean November depth-to-water reading in 1998–2016, requiring at least three November readings. It has 160 station-level target rows in 56 spatial blocks. Depth is in metres below ground level. This target is neither converted to nor used as a PERENNIAL/DRY label.

## Validation and model procedure

### Classification

The saved Step 17 out-of-fold (OOF) predictions for Random Forest, DNN, CNN, QI-CNN and the budget-matched random-search CNN control were reused. The Step 27 script verified one-to-one sample coverage and exact agreement of sample IDs, labels, spatial blocks and fold IDs with the current feature table and regenerated five-fold design. The design groups 5 km spatial blocks and drops training points within 2 km of each outer test fold. These historical models were not retrained in Step 27; their source configurations and QI/random-search fold configurations are retained in the project.

The only new classifier is `HistGradientBoostingClassifier`, a tabular tree-boosting comparator. It uses the same nine channels. Eight predeclared configurations were ranked by mean DRY average precision over two inner stratified spatial-block folds inside each outer training fold; the same 2 km buffer was applied to those inner folds. The selected model was refit on the outer training fold. Class weights were computed from training labels only and capped at 50. A fixed 0.5 threshold was used to match the Step 17 comparisons; thresholds were not selected from test labels. The held-out outer folds were not modified.

Pooled OOF ROC-AUC and PR-AUC are reported with 95% percentile intervals from 500 resamples of 5 km spatial blocks. Fold-level values and SDs are also saved. With only 25 clustered positive labels, these intervals describe resampling variation in this observed cluster and do not represent cross-region uncertainty.

### Groundwater-depth regression

The comparison target and outer folds are those declared in Step 26: five repeats of five 20 km spatial-block folds. Each station contributes one aggregated T_C target row per repeat, so repeated readings from a station cannot appear in both train and test. The new `HistGradientBoostingRegressor` selects among four predeclared configurations by inner two-fold `GroupKFold` grouped by spatial block, minimizing validation MAE. It is compared with the actual Step 26 training-mean, Random Forest, Ridge and location-only diagnostic results. Step 26 results were read from the saved metric file and not overwritten.

## Classification results

The PR-AUC column is average precision for DRY. `P/R` means precision/recall. Confusion counts are `TN/FP/FN/TP` at threshold 0.5. The intervals below are spatial-block bootstrap intervals for pooled OOF metrics.

| Model | ROC-AUC (95% CI) | DRY PR-AUC (95% CI) | Balanced accuracy | Macro F1 | PERENNIAL P/R | DRY P/R | TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.876 (0.754–0.988) | 0.093 (0.018–0.256) | 0.520 | 0.533 | 0.996 / 1.000 | 0.250 / 0.040 | 6048 / 3 / 24 / 1 |
| DNN (MLP) | 0.792 (0.590–0.978) | 0.112 (0.009–0.478) | 0.632 | 0.551 | 0.997 / 0.984 | 0.069 / 0.280 | 5957 / 94 / 18 / 7 |
| CNN (spatial patches) | 0.889 (0.764–0.973) | 0.106 (0.014–0.310) | 0.773 | 0.608 | 0.998 / 0.986 | 0.140 / 0.560 | 5965 / 86 / 11 / 14 |
| Quantum-inspired CNN (QIEA) | 0.847 (0.644–0.972) | 0.076 (0.006–0.257) | 0.786 | 0.565 | 0.998 / 0.972 | 0.082 / 0.600 | 5883 / 168 / 10 / 15 |
| CNN, budget-matched random search | 0.905 (0.834–0.969) | 0.115 (0.012–0.402) | 0.756 | 0.529 | 0.998 / 0.951 | 0.045 / 0.560 | 5757 / 294 / 11 / 14 |
| HistGradientBoostingClassifier | 0.935 (0.877–0.983) | 0.061 (0.016–0.173) | 0.538 | 0.533 | 0.996 / 0.995 | 0.063 / 0.080 | 6021 / 30 / 23 / 2 |

The HGB classifier's five-fold mean (SD) was 0.906 (0.096) ROC-AUC and 0.119 (0.119) DRY PR-AUC; its 0.5-threshold DRY recall was zero in four folds and 2/4 in the fifth. Across models, the broad bootstrap intervals and high fold variability reflect the small, spatially clustered positive class. ROC-AUC alone would overstate the practical usefulness of HGB here; PR-AUC, balanced accuracy, per-class recall and confusion counts show its weak DRY detection at the stated threshold.

### QIEA versus budget-matched random search

The saved nested Step 17 search checkpoints confirm **42 inner fitness evaluations per method per outer fold**. On the common OOF folds, QI-CNN has ROC-AUC 0.847 and DRY PR-AUC 0.076 versus 0.905 and 0.115 for the random-search CNN control. QI-CNN has somewhat higher balanced accuracy (0.786 versus 0.756), DRY recall (0.60 versus 0.56) and DRY precision (0.082 versus 0.045), while the random-search control has higher ROC-AUC and PR-AUC. There is no consistent held-out advantage for QIEA in this benchmark. The optimizer is a classical implementation inspired by quantum concepts; this experiment establishes neither quantum hardware use nor quantum speedup or advantage.

## Groundwater-depth regression results

Values below are mean metrics across the five Step 26 spatial-fold repeats; R² SD is the between-repeat spread. The fold-specific training-mean predictor is the reference for skill.

| Model | R² mean (SD) | MAE (m) | RMSE (m) | Skill vs training mean |
|---|---:|---:|---:|---:|
| Training-mean baseline | −0.016 (0.018) | 4.589 | 7.130 | 0.000 |
| Random Forest (Step 26) | −0.028 (0.036) | 4.738 | 7.171 | −0.012 |
| Ridge (Step 26) | −0.111 (0.051) | 4.958 | 7.454 | −0.093 |
| Location-only RF diagnostic (Step 26) | 0.089 (0.026) | 4.361 | 6.749 | 0.104 |
| HistGradientBoostingRegressor | −0.059 (0.033) | 4.733 | 7.277 | −0.042 |

HGB is worse than the fold-specific mean baseline by R², MAE and RMSE and has negative skill against that baseline. Its MAE is close to the terrain RF, but that does not constitute useful predictive skill. The location-only diagnostic's positive result indicates spatial structure may matter; it is not a groundwater-process model and does not validate a district-wide prediction surface. These results reinforce Step 26's conclusion that current terrain/hydrology inputs and station coverage do not support a reliable depth regression.

## Interpretation and limitations

- The 25 DRY observations are all located in one compact cluster, with only 4–8 in any outer test fold. The buffered folds test held-out blocks within/around that cluster; they cannot test transfer to a geographically independent DRY cluster.
- PERENNIAL/DRY is a well-status proxy. This benchmark is not independent validation against direct groundwater-potential observations, and it does not establish map-wide accuracy or generalization beyond available observations.
- The Step 17 distance-to-waterbody ablation previously had much lower RF discrimination than the full feature set. This flags potential reliance on that variable; it is not a new Step 27 ablation and should be revisited after real hydrogeological layers pass Step 25 QA.
- Step 25's rainfall draft did not pass point-coverage QA and was excluded. No new covariate, label, measurement or synthetic observation was introduced here.
- The classification models trade off ranking, class recall and false positives. No single metric or threshold makes one model a defensible universal winner under this target imbalance.
- The reported classification bootstrap intervals and fold SDs cannot fix target validity or provide external geographic validation. No groundwater-potential map was retrained or independently validated in Step 27.

## Saved artifacts and reproducibility

Run from the project root:

```powershell
python src/analysis/step27_extended_model_benchmark.py
```

The script verifies the saved Step 17 folds and predictions, fits only the new nested HGB models, and writes versioned Step 27 outputs:

- `outputs/metrics/step27_extended_model_comparison.csv` — machine-readable classification and depth comparison table.
- `outputs/metrics/step27_classification_fold_metrics.csv` and `step27_classification_confusion_matrices.csv` — per-fold metrics and confusion counts.
- `outputs/metrics/step27_hgb_classification_inner_tuning.csv` and `step27_hgb_regression_inner_tuning.csv` — every inner-fold tuning score.
- `outputs/metrics/step27_depth_regression_repeat_metrics.csv` — metrics for each of the five spatial-CV repeats.
- `outputs/predictions/step27_classification_oof_predictions.csv` and `step27_depth_regression_oof.csv` — held-out predictions, labels/observations, fold IDs and block IDs.
- `outputs/configs/step27_model_configurations.json` — data hashes, software versions, existing model settings, exact QIEA/random-search settings by fold, HGB grids and selected configurations.
- `outputs/logs/step27_benchmark_run.json` — completion summary.
- `src/analysis/step27_extended_model_benchmark.py` — reproducible analysis script.

Existing datasets, saved weights, Step 17 predictions and metrics, maps, and Step 26 outputs were not overwritten. Step 17 classification metrics reproduced from its saved OOF files match the saved Step 17 comparison; only the new HGB outputs were newly fitted for Step 27. No accuracy-improvement claim is made.

## Research consequence

The next scientifically useful gain depends on better target coverage and real explanatory data, not another small hyperparameter search: obtain independently located, verified well-status/groundwater-potential observations and qualify rainfall, geology/lithology and soil data through the Step 25 provenance and coverage gate. Once those data exist, repeat the waterbody ablation and the spatial benchmark with the same held-out design. Keep depth regression separate and require it to beat the training-mean baseline under spatial validation before presenting it as a useful prediction model.
