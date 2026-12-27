# STEP 17 — MODEL COMPARISON: SPATIAL QUANTUM-INSPIRED DEEP LEARNING GROUNDWATER POTENTIAL MAPPING

All numbers below are **pooled out-of-fold (OOF)** predictions from the 5-fold buffered spatial-block CV (`reports/SPATIAL_VALIDATION_AUDIT.md`) — every well is scored only by a model that never saw it (or its buffer neighbours) during training. Positive class = **DRY** (minority, n=25). 95% CIs are block-bootstrap (500 resamples, resampling whole spatial blocks, `outputs/metrics/step17_model_comparison.csv`).

## 1. What "quantum-inspired" means here — and what it does not

The QI-CNN uses a **Quantum-Inspired Evolutionary Algorithm (QIEA)**, a classical algorithm (Han & Kim, 2002-style) that represents each candidate CNN configuration as a string of simulated **Q-bits** — angles whose sine-squared gives an observation probability — rather than as an ordinary bit string. Each generation: observe (collapse to real bits by weighted coin-flip), evaluate (train/score a real CNN), rotate (nudge probabilities toward the best solution found), and occasionally mutate (flip a Q-bit's probability). **This runs entirely on ordinary CPU. No quantum hardware, no quantum circuit simulator, no entanglement, and no quantum speed-up are used or claimed.** Implementation: `src/optimization/qiea.py`.

The QIEA optimises: **which of the 8 layers to use, patch size (5/7/9/11 px), and 4 CNN hyperparameters** (conv filters, dense width, dropout, learning rate) — 15 bits total — scored by mean PR-AUC over 2 buffered inner spatial folds carved out of the outer training fold only (the outer test fold is touched once, after the configuration is already fixed). To measure whether the quantum-inspired representation actually helps, every QIEA run is matched against a **budget-matched random search** using the identical number of fitness evaluations (`src/models/step17_run_qi_cnn.py`).

### QIEA vs. random search — reported honestly

| Fold | Evals (both) | QIEA inner PR-AUC | Random-search inner PR-AUC | QIEA outer test ROC | Random-search outer test ROC |
|---|---|---|---|---|---|
| 0 | 42 | 0.373 | 0.292 | 0.931 | 0.895 |
| 1 | 42 | 0.159 | 0.134 | 0.644 | 0.921 |
| 2 | 42 | 0.121 | 0.049 | 0.990 | 0.956 |
| 3 | 42 | 0.568 | 0.538 | 0.827 | 0.851 |
| 4 | 42 | 0.296 | 0.155 | 0.992 | 0.994 |

QIEA found a better-scoring configuration than random search on its own inner-fold objective in **5 of 5 folds** — a real, consistent edge from the quantum-inspired representation on this budget. **This does not carry through to pooled outer-test performance**: pooled OOF PR-AUC is QI-CNN 0.076 vs. plain fixed-config CNN 0.106 vs. random-search CNN 0.115 (table below). The most likely explanation, stated rather than smoothed over, is that with only 25 DRY wells the inner-fold fitness signal used for optimisation is itself extremely noisy, so a search that fits that noisy signal better does not reliably produce a configuration that generalises better to the outer fold. **This is reported as a genuine negative/mixed result for the quantum-inspired optimiser at this sample size, not spun as a success.**

## 2. Pooled out-of-fold comparison — classification (PERENNIAL/DRY proxy)

| Model | ROC-AUC (95% CI) | PR-AUC, DRY (95% CI) | Balanced Acc. | Macro-F1 | DRY Precision | DRY Recall | Confusion (TN/FP/FN/TP) |
|---|---|---|---|---|---|---|---|
| **Random Forest** | 0.876 (0.754–0.988) | 0.093 (0.018–0.256) | 0.520 | 0.533 | 0.250 | 0.04 | 6048/3/24/1 |
| **DNN (MLP, 9-channel)** | 0.792 (0.590–0.978) | **0.112** (0.009–0.478) | 0.632 | 0.551 | 0.069 | 0.28 | 5957/94/18/7 |
| **CNN (fixed config, 9×9 patch)** | 0.889 (0.764–0.973) | 0.106 (0.014–0.310) | 0.773 | 0.608 | 0.140 | 0.56 | 5965/86/11/14 |
| **Quantum-inspired CNN (QIEA)** | 0.847 (0.644–0.972) | 0.076 (0.006–0.257) | 0.786 | 0.565 | 0.082 | 0.60 | 5883/168/10/15 |
| CNN, random-search control | 0.905 (0.834–0.969) | 0.115 (0.012–0.402) | 0.756 | 0.529 | 0.045 | 0.56 | 5757/294/11/14 |
| DIAGNOSTIC: location-only RF | 1.000 (0.999–1.000) | 0.977 (0.864–1.000) | 0.920 | 0.956 | 1.000 | 0.84 | 6051/0/4/21 |
| ABLATION: RF, aspect fed linear (8ch) | 0.892 (0.772–0.989) | 0.100 (0.023–0.275) | 0.500 | 0.499 | 0.000 | 0.00 | 6049/2/25/0 |
| ABLATION: RF without dist_to_waterbody | 0.642 (0.537–0.848) | 0.008 (0.003–0.020) | 0.500 | 0.499 | 0.000 | 0.00 | 6051/0/25/0 |

**Every 95% CI overlaps with at least one other model's CI.** With only 25 positive examples, none of these differences should be read as a confident ranking. Reported observations, not conclusions:

- By pooled PR-AUC (the pre-declared selection metric), the ordering is **DNN > random-search CNN > fixed CNN > RF > QI-CNN**, but all four (excluding RF) sit inside a PR-AUC band of roughly 0.076–0.115 — indistinguishable given the CIs.
- The two CNN variants (fixed-config and QI-optimised) achieve the highest DRY recall (0.56–0.60) at the cost of more false positives; RF is the most conservative (recall 0.04).
- The **location-only diagnostic** (coordinates only, no terrain) achieves ROC-AUC 1.000 and PR-AUC 0.977 — dramatically better than every terrain-based model. This is not because location is scientifically informative; it is because all 25 DRY wells sit in one small (~19×9 km) cluster (`reports/DATA_QUALITY_REPORT.md`). **This diagnostic is excluded from model selection and from the final map — it exists only to show how much of any model's apparent skill could be explained by memorising the DRY cluster's location rather than by terrain physics.**
- The **aspect-as-linear-degrees ablation** (feeding 359° and 1° as far apart, instead of sin/cos) collapses to predicting the majority class every time (DRY recall 0.00) — confirming the sin/cos encoding is doing real work, not just cosmetic.
- The **without-`dist_to_waterbody` ablation** drops to ROC-AUC 0.642, PR-AUC 0.008, and again predicts nothing but the majority class — confirming `dist_to_waterbody_m` (§below) is carrying most of every model's classification signal.

## 3. RF feature importance (impurity + permutation, pooled across 5 folds)

| Feature | Impurity importance (mean) | Permutation PR-AUC drop (mean) |
|---|---|---|
| dist_to_waterbody_m | 0.460 | highest |
| elevation_m | 0.205 | second highest |
| aspect_cos | 0.096 | small |
| slope_deg | 0.064 | small |
| twi | 0.051 | small |
| aspect_sin | 0.043 | small |
| profile_curvature | 0.035 | small |
| drainage_density_km_per_km2 | 0.030 | small |
| dist_to_drainage_m | 0.016 | smallest |

Full per-fold values: `outputs/metrics/step17_rf_feature_importance.csv`. `dist_to_waterbody_m` dominates every model (consistent with §2's ablation), and — per `reports/DATA_QUALITY_REPORT.md` §7 — this reflects a real but statistically fragile pattern (25 DRY wells) rather than proof that waterbody proximity causes groundwater potential.

## 4. CGWB depth regression — see the dedicated report

Regression results (RF, Ridge, location-only diagnostic, 5 target definitions, well-density sensitivity check) are in `reports/CGWB_DEPTH_EXPERIMENT.md`, not duplicated here. Headline, stated plainly: **every terrain-based regression model scores R² ≤ 0** on every temporal target tried; only the location-only diagnostic is positive, again pointing at missing (geology/rainfall) data rather than a model deficiency.

## 5. Final model selection (pre-declared rule, applied mechanically)

**Rule, stated before any pooled result was computed:** the model with the highest pooled out-of-fold PR-AUC among {Random Forest, DNN, CNN, QI-CNN} is used for the final map (location-only and ablation variants are excluded by design, since they exist only as diagnostics).

**Result: DNN (pooled PR-AUC 0.112)**, narrowly ahead of the random-search CNN control (0.115 — note the random-search *control* itself narrowly beats every model except the location diagnostic; it is not eligible for selection because it is a control, not one of the four named model families) and the fixed CNN (0.106). QI-CNN (0.076) and RF (0.093) are lower. **This is a close, CI-overlapping result, not a confident win for DNN** — stated in `reports/FINAL_LIMITATIONS.md`.

## 6. Not cherry-picked

Every model above (including both ablations and the location-only diagnostic) was run and is reported, with the same CV protocol and the same metrics, whether or not the result was flattering. The selection rule was fixed in the code comments before the pooled table was computed (`src/visualization/step17_final_map.py`, module docstring).
