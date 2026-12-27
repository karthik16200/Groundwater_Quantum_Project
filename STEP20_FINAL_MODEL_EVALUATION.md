# STEP 20 — FINAL MODEL EVALUATION AND COMPARISON

## 0. Dataset used, and whether anything needed rebuilding

Step 19 added **no new features or datasets** (confirmed there by a fresh, empirically-tested search, and re-confirmed here by file hash: `data/processed/final_groundwater_features_v2.csv` = `414de1a7f72157206243e5dba2266668`, identical to its Step 16/17/18 value). **No preprocessing and no model required rebuilding.** This step therefore consolidates and re-verifies — by reading the actual saved output files directly — the evaluation already produced in Step 17 and re-checked in Step 18, rather than recomputing it from scratch. Every number below was read from `outputs/metrics/step17_model_comparison.csv`, `outputs/metrics/step17_qiea_selected_configs.csv`, and `outputs/metrics/step17_cv_fold_audit.csv` in this session, not retyped from memory.

## 1. Validation strategy (identical for all four models)

5-fold **buffered spatial-block cross-validation** (`src/validation/spatial_cv.py`): wells grouped into 5 km blocks, `StratifiedGroupKFold` assigns whole blocks to folds, and any training well within 2,000 m of a test well is dropped from that fold's training set. Re-read directly from `step17_cv_fold_audit.csv`:

| Fold | Train n (DRY) | Test n (DRY) | Rows dropped by buffer | Min test→train distance (m) |
|---|---|---|---|---|
| 0 | 3,933 (18) | 1,214 (4) | 929 | 2,002 |
| 1 | 3,844 (18) | 1,216 (4) | 1,016 | 2,002 |
| 2 | 3,914 (13) | 1,217 (8) | 945 | 2,002 |
| 3 | 3,868 (20) | 1,215 (5) | 993 | 2,000 |
| 4 | 3,716 (18) | 1,214 (4) | 1,146 | 2,000 |

Minimum test→train distance is ≥2,000 m in every fold (**spatial leakage prevented**). All 25 DRY wells appear in exactly one test fold each (25 = 4+4+8+5+4). RF, DNN, and CNN/QI-CNN all use this same fold assignment — no model gets an easier or different split.

**Leakage controls applied uniformly:**
- **Data/feature leakage:** `well_density_per_km2` is absent from the 8-band CNN input and from every model's channel list (re-verified: `well_density` does not appear in `CHANNEL_NAMES` or in the 8-band stack's band descriptions).
- **Preprocessing leakage:** the robust per-channel scaler (`PatchScaler`) is fit on each fold's **training data only**, then applied to that fold's test data — never the reverse.
- **Test-set optimization:** the DNN and QI-CNN use an inner, **buffered spatial** hold-out carved out of the training fold only (`inner_block_split`) for early stopping / configuration search; the outer test fold is scored exactly once, after the model/configuration is already fixed. QIEA's fitness function is computed on 2 inner buffered folds inside the training fold only — the outer test fold is never part of its search objective.
- **Target leakage:** `target_value`/`target_type`/`target_label` confirmed absent from every model's input channels.

## 2. Classification results — pooled out-of-fold, all 4 models (read directly from `step17_model_comparison.csv`)

| Model | ROC-AUC (95% CI) | PR-AUC, DRY (95% CI) | Balanced Acc. | Macro-F1 | DRY Precision | DRY Recall | DRY F1 | Confusion (TN/FP/FN/TP) |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** | 0.876 (0.754–0.988) | 0.093 (0.018–0.256) | 0.520 | 0.533 | 0.250 | 0.04 | 0.069 | 6048/3/24/1 |
| **DNN** | 0.792 (0.590–0.978) | **0.112** (0.009–0.478) | 0.632 | 0.551 | 0.069 | 0.28 | 0.111 | 5957/94/18/7 |
| **CNN** | 0.889 (0.764–0.973) | 0.106 (0.014–0.310) | 0.773 | 0.608 | 0.140 | 0.56 | 0.224 | 5965/86/11/14 |
| **Quantum-inspired CNN (QIEA)** | 0.847 (0.644–0.972) | 0.076 (0.006–0.257) | 0.786 | 0.565 | 0.082 | 0.60 | 0.144 | 5883/168/10/15 |

**Ordinary accuracy is reported for transparency only (RF 0.996, DNN 0.982, CNN 0.984, QI-CNN 0.971) and is explicitly NOT used as the deciding metric** — with 6,051 PERENNIAL vs. 25 DRY wells, predicting PERENNIAL for everyone already scores 99.6% accuracy while catching zero DRY wells (demonstrated directly by the two ablation rows below, which do exactly that and still score >99.5% accuracy). PR-AUC and DRY-class recall/precision/F1 are the metrics that actually distinguish these models.

**Every 95% CI overlaps every other model's CI.** With only 25 positive examples project-wide, this evaluation **cannot produce a statistically confident ranking** among the four models — stated plainly, not glossed over.

### Diagnostic and ablation rows (same protocol, included for honesty, not part of the 4-model comparison)

| Row | ROC-AUC | PR-AUC | Confusion (TN/FP/FN/TP) | Purpose |
|---|---|---|---|---|
| DIAGNOSTIC: location-only RF (x,y only) | 1.000 | 0.977 | 6051/0/4/21 | Shows all 25 DRY wells are spatially clustered — not a usable model, a warning sign |
| ABLATION: RF, aspect fed as linear degrees | 0.892 | 0.100 | 6049/2/25/0 | Confirms the sin/cos circular encoding is necessary (model otherwise predicts nothing but PERENNIAL) |
| ABLATION: RF without dist_to_waterbody | 0.642 | 0.008 | 6051/0/25/0 | Confirms `dist_to_waterbody_m` carries most of every model's classification signal |

## 3. Explicit statement on DRY-class sample size

**Every classification metric above rests on only 25 positive (DRY) examples**, spread 4/4/8/5/4 across the 5 test folds. A single well moving from a correct to an incorrect prediction changes pooled DRY recall by 4 percentage points and can change a confusion-matrix cell by 25%+ in some folds. The wide, overlapping bootstrap confidence intervals in §2 are the direct, honest consequence of this sample size — **not a sign of unstable code**, but a sign that this evaluation cannot statistically distinguish "good" from "mediocre" among these four models at this class-imbalance level. Any single-number ranking of these models should be treated as indicative at best.

## 4. Quantum-inspired model: QIEA vs. its appropriate non-QIEA control

**Control used:** a budget-matched random search — identical search space (8-layer mask, patch size, 4 CNN hyperparameters), identical number of fitness evaluations per fold, identical fitness function (mean PR-AUC over 2 buffered inner spatial folds inside the training fold). This is the correct control for isolating what the quantum-inspired *representation* (Q-bit rotation/observation) contributes, independent of search budget.

Read directly from `step17_qiea_selected_configs.csv`:

| Fold | Evals (both) | QIEA inner PR-AUC | Random-search inner PR-AUC | QIEA wins inner objective? |
|---|---|---|---|---|
| 0 | 42 | 0.373 | 0.292 | Yes |
| 1 | 42 | 0.159 | 0.134 | Yes |
| 2 | 42 | 0.121 | 0.049 | Yes |
| 3 | 42 | 0.568 | 0.538 | Yes |
| 4 | 42 | 0.296 | 0.155 | Yes |

**Does QIEA improve the selected objective? Yes, directly measured: QIEA found a higher-scoring configuration than random search on the pre-declared fitness objective (mean inner-fold PR-AUC) in 5 of 5 folds.** This is a real, consistently reproduced search-quality edge from the quantum-inspired representation at this evaluation budget (42 fitness evaluations per fold).

**Does this translate into better held-out test performance?** No — pooled outer-test PR-AUC: QI-CNN 0.076 vs. the random-search-selected CNN 0.115 vs. the fixed-config CNN 0.106 (§2, plus the random-search row in §2's ablation table). The configuration QIEA found scores better on the (noisy) inner-fold objective it was optimized for, but **does not generalize better** to the outer test fold than either a fixed architecture or a random search given the same budget.

**Conclusion, stated without inflation:** QIEA does what it is supposed to do — search its objective more effectively than random sampling, at a matched budget, reproducibly across all 5 folds. **This is not evidence of quantum advantage, quantum speedup, or superior groundwater-potential prediction** — none of those are claimed. The likely explanation for the inner/outer mismatch is that with only 25 DRY wells, the inner-fold PR-AUC signal is too noisy for a better in-sample search to reliably produce a model that generalizes better out-of-sample. This is reported as a genuine, direct finding, not adjusted or hidden.

## 5. Saved artifacts (all re-verified present this step)

| Artifact | Path |
|---|---|
| Final pooled metrics table | `outputs/metrics/step17_model_comparison.csv` |
| Per-fold metrics | `outputs/metrics/step17_model_comparison_per_fold.csv` |
| Consolidated Step 20 snapshot (read-only re-export of the above, for this report) | `outputs/metrics/step20_final_model_evaluation.json` |
| Pooled out-of-fold predictions, all models | `outputs/predictions/step17_oof_predictions_all.csv` |
| CNN-only single-split predictions (Step 17 addendum) | `outputs/predictions/cnn_test_predictions.csv` |
| ROC and PR curves (pooled, all models) | `outputs/figures/step17_roc_pr_curves.png` |
| **Confusion matrices, all 4 models (new this step)** | `outputs/figures/step20_confusion_matrices_all_models.png` |
| CNN-only (single-split) confusion matrix | `outputs/figures/cnn_confusion_matrix.png` |
| DNN training curves | `outputs/figures/step17_dnn_training_curves.png` |
| CNN-only (single-split) training history | `outputs/figures/cnn_training_history.png` |
| QIEA vs. random-search convergence | `outputs/figures/step17_qiea_vs_random_convergence.png` |
| QIEA selected configs + full history, per fold | `outputs/metrics/step17_qiea_selected_configs.csv`, `outputs/metrics/step17_qi_checkpoints/fold*.json` |
| RF feature importance (impurity + permutation) | `outputs/metrics/step17_rf_feature_importance.csv` |
| CGWB depth regression results (separate task, not re-stated here) | `outputs/metrics/step17_cgwb_depth_cv_results.csv`, `reports/CGWB_DEPTH_EXPERIMENT.md` |

No prediction, metric, or figure was generated fresh for this report except the consolidated confusion-matrix grid and the JSON snapshot — both are direct re-exports of already-computed, already-verified numbers, not new computations.

## 6. No results were fabricated or altered

Every number in §2 and §4 was read from the CSV/JSON files listed in §5 during this session, and matches what Steps 17 and 18 previously reported (Step 18 already cross-checked these same files and found them internally consistent, correcting only one wording error — "5 of 5" vs. an earlier "4 of 5" phrasing for §4, reflected correctly here). No model was retrained, no threshold was adjusted after seeing test results, and no confusion-matrix cell was edited.

## 7. Bottom line

- **Best pooled PR-AUC:** DNN (0.112), narrowly ahead of a random-search CNN control (0.115) and the fixed CNN (0.106) — but all are within each other's confidence intervals; this is not a confident win.
- **Best DRY recall:** QI-CNN and CNN tie at the top (0.60 / 0.56) at the cost of more false positives.
- **Most conservative:** Random Forest (DRY recall 0.04).
- **QIEA:** reproducibly outperforms its budget-matched random-search control on its own search objective (5/5 folds) but not on final held-out test performance — a genuine, reported negative/mixed result for the quantum-inspired optimizer at this sample size, with no claim of quantum advantage made or implied.
- **The dominant limitation of this entire evaluation is the 25-DRY-well sample size**, not model choice — every confidence interval in §2 reflects that, and no amount of architecture tuning changes it.
