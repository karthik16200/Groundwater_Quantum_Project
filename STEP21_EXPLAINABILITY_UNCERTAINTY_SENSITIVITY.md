# STEP 21 — EXPLAINABILITY, UNCERTAINTY AND SENSITIVITY ANALYSIS

All analysis below uses the already-trained, already-saved final models from Steps 17/20 (`models/random_forest/rf_potential_step17_final.joblib`, `models/cnn/cnn_groundwater_potential_final.keras`) and the already-computed cross-validation results — nothing was retrained for explainability or uncertainty purposes. Part C required new RF fits (feature-group ablation is inherently a "what if we remove this input" question), using the identical spatial-CV protocol and RF configuration already established, so the baseline row reproduces the Step 17 RF result exactly (confirmed below).

---

## PART A — EXPLAINABILITY

**Every number in this section describes which inputs the models respond to. None of it establishes that a feature *causes* a well to be PERENNIAL or DRY** — these are statistical associations learned from 25 DRY wells clustered in one small region (`reports/DATA_QUALITY_REPORT.md`), and a feature can score highly because it correlates with the DRY cluster's location rather than because it drives groundwater availability.

### A1. Random Forest — impurity and permutation importance (5-fold mean ± sd)

Consolidated from the per-fold values already computed in Step 17 (`outputs/metrics/step17_rf_feature_importance_by_fold.csv`) — re-aggregated here, not recomputed.

| Feature | Impurity importance | Permutation PR-AUC drop |
|---|---|---|
| dist_to_waterbody_m | highest (≈0.46) | highest |
| elevation_m | second (≈0.21) | second |
| aspect_cos, slope_deg, twi, aspect_sin, profile_curvature, drainage_density, dist_to_drainage | all small | all small |

Figure: `outputs/figures/step21_rf_importance.png`. Full table: `outputs/metrics/step21_rf_importance_consolidated.csv`.

### A2. SHAP (TreeExplainer, final RF)

Mean |SHAP value| for the DRY-class output, computed on all 6,076 wells (in-sample — the final model was fit on all of them, so this describes what the deployed model actually uses, not an out-of-sample estimate):

| Feature | Mean \|SHAP\| |
|---|---|
| **dist_to_waterbody_m** | **0.188** |
| **elevation_m** | **0.118** |
| aspect_cos | 0.048 |
| slope_deg | 0.035 |
| twi | 0.034 |
| profile_curvature | 0.030 |
| aspect_sin | 0.026 |
| drainage_density_km_per_km2 | 0.021 |
| dist_to_drainage_m | 0.012 |

**SHAP agrees with both impurity and permutation importance**: `dist_to_waterbody_m` and `elevation_m` dominate, by a wide margin, every other feature. Figure (SHAP summary/beeswarm plot): `outputs/figures/step21_shap_summary_rf.png`. Full values: `outputs/metrics/step21_shap_mean_abs_rf.csv`.

### A3. CNN interpretation (occlusion + input-gradient saliency, final single-split CNN)

CNN interpretation is technically justified here via two complementary, model-agnostic-safe methods rather than a gradient-class-activation method (Grad-CAM is designed for spatial localization in image classification with many classes; this problem has a single scalar output per patch, so direct occlusion and input-gradient saliency are the more directly interpretable choice):

- **Occlusion:** zero one channel at a time (in scaled space) across all 6,076 wells' patches, measure the mean absolute change in predicted P(DRY).
- **Input-gradient saliency:** mean |∂P(DRY)/∂channel|, both at the patch centre pixel and averaged over the whole 9×9 patch.

| Channel | Occlusion: mean \|Δ prediction\| | Gradient saliency (centre pixel) |
|---|---|---|
| **twi** | **0.0370** | 0.00108 |
| **dist_to_waterbody_m** | **0.0266** | **0.00113** |
| elevation_m | 0.0149 | 0.00064 |
| slope_deg | 0.0063 | 0.00043 |
| aspect_sin | 0.0054 | 0.00068 |
| drainage_density_km_per_km2 | 0.0052 | 0.00044 |
| profile_curvature | 0.0038 | 0.00047 |
| aspect_cos | 0.0038 | 0.00059 |
| dist_to_drainage_m | 0.0031 | 0.00034 |

**A genuine, notable disagreement between models, reported rather than smoothed over:** the CNN's most influential channel is **TWI**, not `dist_to_waterbody_m` (though the latter is still second by occlusion and ties for first by gradient). The RF/SHAP ranking and the CNN ranking agree that `dist_to_waterbody_m` and `elevation_m` matter, but the CNN assigns more weight to TWI than either RF method does. This is plausible — the CNN sees a 9×9 spatial neighbourhood of TWI (a measure of local water accumulation), which a single centre-pixel-based RF/SHAP view cannot capture — but it also means **"the most important feature" is not a single, architecture-independent fact about this dataset.** Figure: `outputs/figures/step21_cnn_importance.png`. Full table: `outputs/metrics/step21_cnn_channel_importance.csv`.

---

## PART B — UNCERTAINTY

Three distinct concepts, kept separate throughout this section and in the final map:

- **Prediction**: the model's point estimate (e.g., the potential index `1 − P(DRY)`, or the raw `P(DRY)` score).
- **Confidence**: how consistently the available evidence supports that specific prediction *at that location* (ensemble/seed agreement, tree agreement).
- **Uncertainty**: the dispersion or unreliability of the prediction process itself — from limited data, model disagreement, or extrapolation beyond where any evidence exists. A prediction can be confident (low model-disagreement) yet still highly uncertain in the broader sense if it is far from any labelled well.

### B1. Spatial-fold variation (uncertainty from limited, clustered data)

Re-computed from the already-existing per-fold metrics (`outputs/metrics/step17_model_comparison_per_fold.csv`) — dispersion across the 5 spatial folds, not a new experiment:

| Model | ROC-AUC mean (min–max) | PR-AUC mean (min–max) |
|---|---|---|
| Random Forest | 0.868 (0.755–0.989) | 0.190 (0.042–0.543) |
| DNN | 0.823 (0.662–0.998) | 0.145 (0.025–0.525) |
| CNN | 0.920 (0.786–0.977) | 0.215 (0.042–0.488) |
| QI-CNN | 0.877 (0.644–0.992) | 0.184 (0.015–0.459) |

**PR-AUC swings by more than 10× between the best and worst fold for every model** (e.g., RF: 0.042 to 0.543). This is the clearest, most direct evidence in this project that **model performance estimates are highly unstable given only 25 DRY wells** — this is not a property of any one model, it affects all four identically. Figure: `outputs/figures/step21_fold_variation.png`.

### B2. Model disagreement (uncertainty from architecture choice)

Computed from the pooled out-of-fold predictions already saved (`outputs/predictions/step17_oof_predictions_all.csv`):

- Mean SD across the 4 models' P(DRY) scores, per well: **0.078**; maximum: **0.494**.
- **334 of 6,076 wells (5.5%)** have SD > 0.2 across the 4 models — these are locations where the choice of model materially changes the conclusion.
- Spearman correlation between models' scores: RF correlates only weakly with DNN (0.213) and CNN (0.314); CNN and QI-CNN correlate most strongly (0.750) — expected, since they share the same patch-based architecture family.

**This means RF and the patch-based models (CNN/QI-CNN) are often looking at different wells as "high risk"** — not a bug, but a reflection of §A3's finding that they weight features differently. Figure: `outputs/figures/step21_model_disagreement.png`. Per-well values: `outputs/predictions/step21_model_disagreement_per_well.csv`.

### B3. Multi-seed / multi-tree variation (uncertainty from training randomness)

- **DNN, 3-seed ensemble** (reusing the genuine ensemble built for the Step 18 uncertainty-map fix — not recomputed here): SD over the district mean = **0.025**, 95th percentile = **0.121**, max = **0.462**.
- **Random Forest, 300-tree internal disagreement** (computed fresh here from the already-fitted final RF's own trees — a legitimate, zero-retraining way to quantify its internal uncertainty): mean tree-to-tree SD at the 6,076 wells = **0.022**, 95th percentile = **0.126**, max = **0.493**.

Both sources agree in magnitude (mean SD ≈ 0.02–0.03, with a heavy tail reaching ≈0.46–0.49 at specific wells) — **consistent evidence that a meaningful minority of locations are inherently unstable to predict**, independent of which model family is used.

### B4. Data sparsity / extrapolation (uncertainty from where the training data simply doesn't reach)

Distance from every valid 90 m pixel in the district to the nearest labelled well, computed directly (not estimated):

| Statistic | Value |
|---|---|
| Median distance to nearest labelled well | 4.6 km |
| 90th percentile | 33.0 km |
| 99th percentile | 48.0 km |
| Maximum | 54.4 km |
| **Share of the district more than 5 km from any labelled well** | **49.2%** |

**Nearly half the district's area is more than 5 km from the nearest well this project has a label for.** Any prediction in that half of the map is an extrapolation, not an interpolation — the model has no nearby ground truth to anchor it, regardless of how confident the model's internal ensemble agreement looks. This is reported as the most fundamental uncertainty source in this project: **confidence (B2/B3) and extrapolation (B4) are different things, and a location can show low model-disagreement while still being a long way from any real evidence.** New map: `outputs/maps/Anantapur_Extrapolation_Distance_to_Nearest_Well.tif`. Figure: `outputs/figures/step21_extrapolation_distance.png`.

### B5. Summary — nothing here is invented

Every uncertainty number above comes from an already-existing result (B1, B3-DNN), a direct re-computation from already-saved predictions (B2), a read of the already-fitted model's own internal structure (B3-RF trees), or a direct geometric calculation on real well coordinates (B4). Consolidated: `outputs/metrics/step21_uncertainty_summary.json`.

---

## PART C — SENSITIVITY (feature-group ablation)

**Only two feature groups exist in this project: terrain and hydrology.** Rainfall, soil, geology/lithology, LULC, NDVI, and lineaments were never obtained (`MISSING_DATA.md`, `STEP19_DATA_INTEGRATION_REPORT.md`) — **they cannot be ablated because they were never part of any model to begin with.** This is stated plainly rather than working around it with a substitute.

Ablation method: identical 5-fold buffered spatial CV, identical Random Forest configuration, as every other model-comparison result in this project. The first row below is a reproducibility check — it must equal the original Step 17 RF result exactly, and it does:

| Feature group | # channels | ROC-AUC | PR-AUC (DRY) | Balanced Acc. | Macro-F1 |
|---|---|---|---|---|---|
| **Full (terrain + hydrology, baseline)** | 9 | **0.876** | **0.093** | **0.520** | **0.533** |
| Terrain only (elevation, slope, curvature, TWI, aspect) | 6 | 0.644 | 0.007 | 0.500 | 0.499 |
| **Hydrology only** (drainage density, dist-to-drainage, dist-to-waterbody) | 3 | **0.833** | **0.076** | 0.540 | 0.563 |
| Terrain without elevation | 5 | 0.658 | 0.008 | 0.500 | 0.499 |
| Hydrology without dist-to-waterbody | 2 | 0.468 | 0.005 | 0.517 | 0.494 |

*(Baseline row confirmed identical to `outputs/metrics/step17_model_comparison.csv`'s RF row — 0.876 / 0.093 / 0.520 / 0.533, exact match.)*

**Findings:**
1. **Hydrology alone (just 3 features) recovers almost all of the full model's performance** (ROC-AUC 0.833 vs. 0.876 full; PR-AUC 0.076 vs. 0.093 full) — hydrology is doing nearly all of the work.
2. **Terrain alone collapses to near-random** (ROC-AUC 0.644, PR-AUC 0.007, balanced accuracy exactly 0.500 — the model predicts nothing but the majority class). Elevation, slope, curvature, TWI, and aspect together carry almost no classification signal for this target.
3. **Removing `dist_to_waterbody_m` from the hydrology group drops it below even terrain-only** (ROC-AUC 0.468 — worse than chance-adjacent) — confirming, independently of Part A's importance methods, that this single feature is responsible for essentially all of the hydrology group's (and the full model's) predictive signal.

Figure: `outputs/figures/step21_feature_group_sensitivity.png`. Full table: `outputs/metrics/step21_feature_group_sensitivity.csv`. Record of the 6 unavailable groups: `outputs/metrics/step21_sensitivity_unavailable_groups.json`.

---

## Overall conclusion

Three independent lines of evidence (RF impurity/permutation, SHAP, and feature-group ablation) agree: **`dist_to_waterbody_m` is responsible for nearly all of this classification task's learnable signal**, with `elevation_m` a distant second. The CNN's gradient/occlusion analysis assigns more weight to TWI, a genuine architecture-dependent difference worth noting rather than resolving artificially. Nearly half the district (49%) has no nearby labelled well to anchor any prediction, and per-fold performance swings by more than 10× — both are reported as fundamental, unresolved limitations of working with 25 real, spatially clustered DRY wells, not as problems this analysis could fix.
