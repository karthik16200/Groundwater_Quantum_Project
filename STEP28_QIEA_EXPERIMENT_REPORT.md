# STEP 28 — QUANTUM-INSPIRED OPTIMIZATION EXPERIMENTS

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Scope:** Groundwater-potential mapping only  
**Status:** Completed analysis on two full predeclared seed replicates; a third replicate was started but is incomplete and excluded.  
**Run date:** 30 October 2026

## Research question and conclusion

Does the project's classical QIEA produce a repeatable held-out improvement over budget-matched random search when both select CNN configurations from the same search space using the same spatial folds and inner objective?

**Finding:** This experiment does not provide reliable evidence that QIEA improves held-out performance over random search. Across ten paired seed-fold evaluations, QIEA's outer-fold DRY average precision (AP/PR-AUC) averaged 0.158 (SD 0.195), versus 0.133 (SD 0.127) for random search. The paired difference was +0.025, with a descriptive hierarchical-bootstrap 95% interval of −0.213 to +0.287. The interval is very wide and includes no difference and material effects in either direction. The fixed CNN averaged 0.284 (SD 0.296), higher than either search-selected arm in this small comparison. The complete QIEA and its mutation-off ablation selected the same configuration and produced the same held-out scores in all ten runs.

These data support a **mixed / inconclusive optimizer result**, not a QIEA advantage. The class is extremely imbalanced (25 DRY out of 6,076 observations) and all DRY observations are spatially clustered. This benchmark is of an SOI well-status proxy; it is not independent validation of groundwater potential across the district.

## Frozen design

### Data, target and spatial validation

- Classification uses the existing accepted `data/processed/final_groundwater_features_v2.csv`: 6,076 SOI well-status observations (6,051 PERENNIAL, 25 DRY). `DRY` is the positive class for AP.
- No observations, features or labels were fabricated. The Step 25 rainfall draft remains excluded.
- All methods use the Step 17 five-fold spatial design: 5 km spatial blocks and a 2 km train-test buffer. The same outer folds are repeated for each seed; each test fold contains 4, 4, 8, 5 or 4 DRY observations.
- Search uses only two buffered, stratified spatial-group inner folds inside each outer training set. The outer test observations and labels are not passed to the search function or configuration selector.
- The primary objective is mean DRY average precision over the two inner folds. The classification threshold is not tuned on the outer test set.
- Robust channel scaling is fitted separately within each inner-training split. The final outer-fold scaler is fitted only on outer-training data.

### Comparison arms

1. **Fixed CNN:** all 9 encoded channels, 9×9 patch, 16/32 convolution filters, dense layer 32, dropout 0.3, Adam learning rate 0.001, batch size 128, 8 epochs. It is refit per seed and outer fold.
2. **Budget-matched random search:** uniform sampling of distinct bit strings from the existing 15-bit Step 17 CNN configuration space.
3. **QIEA:** the existing classical angle-based QIEA implementation, using the same 15-bit space, population 4, two generations, and mutation probability 0.02.
4. **Mutation-off ablation:** the same QIEA representation and angle rotation with mutation probability set to zero. This tests the mutation component while keeping the CNN architecture and rest of the optimizer fixed.

Each search received eight unique objective evaluations per outer fold. No search method or metric was changed after looking at held-out outcomes. Search-selected configurations are refit on the outer-training fold and evaluated once on the corresponding outer test fold.

The project’s earlier Step 17 search used 42 configurations per method per outer fold. Step 28 uses eight per method because the repeated CNN fits on this Windows CPU required several minutes per seed-fold run. The current four-arm comparison is budget-matched internally; do not treat its performance values as a direct same-budget replication of the Step 17 42-evaluation experiment.

### Seeds and completion

The seeds declared before new outer results were inspected were **2027, 31415 and 27182**. Seeds 2027 and 31415 each completed all five folds and form the final analysis (10 shared seed-fold pairs per method). Seed 27182 completed folds 0 and 1 only; its checkpoints are retained, but it is excluded from all summaries, comparisons, plots and confidence intervals. This compute-limited reduction to two complete replicates lowers the precision of the uncertainty estimates.

All arms use common model-training seeds within a given seed-fold pair. Search seeds are paired by outer fold. CNN evaluation counts below are actual inner-fold network fits, not just optimizer objective calls.

## Held-out performance

Values are means across the ten complete seed-fold evaluations; parentheses show SD across those evaluations.

| Method | ROC-AUC | DRY AP / PR-AUC (primary) | Balanced accuracy | Macro F1 | DRY precision | DRY recall |
|---|---:|---:|---:|---:|---:|---:|
| Fixed CNN | 0.928 (0.088) | 0.284 (0.296) | 0.744 (0.176) | 0.593 (0.070) | 0.126 | 0.503 |
| Random-search CNN | 0.871 (0.129) | 0.133 (0.127) | 0.722 (0.141) | 0.576 (0.076) | 0.110 | 0.468 |
| QIEA-selected CNN | 0.878 (0.112) | 0.158 (0.195) | 0.698 (0.135) | 0.558 (0.061) | 0.085 | 0.420 |
| QIEA, mutation off | 0.878 (0.112) | 0.158 (0.195) | 0.698 (0.135) | 0.558 (0.061) | 0.085 | 0.420 |

Fold variation is large. The fixed CNN's mean PR-AUC is influenced by a held-out fold with AP 1.00, while another fold is near 0.04; this is not a stable district-wide performance claim. ROC-AUC is not sufficient for the rare DRY class, so AP, class-sensitive metrics and fold results should be read together.

## Paired comparisons and uncertainty

The following paired differences use the same seed and spatial fold. Intervals are from a two-way hierarchical bootstrap that resamples the two complete optimizer seeds and five common folds. With only two complete seeds and a single clustered DRY group, these intervals are exploratory summaries, not strong population-level inferential guarantees.

| Paired difference | Mean difference | Descriptive 95% interval |
|---|---:|---:|
| QIEA − random search, DRY AP | +0.025 | −0.213 to +0.287 |
| QIEA − mutation-off ablation, DRY AP | 0.000 | 0.000 to 0.000 |
| QIEA − fixed CNN, DRY AP | −0.126 | −0.262 to −0.011 |
| Random search − fixed CNN, DRY AP | −0.151 | −0.493 to +0.075 |
| QIEA − random search, ROC-AUC | +0.008 | −0.186 to +0.172 |
| QIEA − random search, balanced accuracy | −0.024 | −0.225 to +0.178 |
| QIEA − random search, DRY recall | −0.048 | −0.475 to +0.350 |

QIEA's selected configurations had mean inner objective 0.203 (SD 0.174), compared with 0.176 (SD 0.112) for random search. A higher inner score did not translate into a reliably higher outer score: the outer PR-AUC paired interval crosses zero. No outer test result was used to revise a configuration or search rule.

## Search effort, convergence and configuration stability

| Search method | Unique configurations per fold (mean) | Inner CNN fits per fold (mean) | Search time per fold (mean ± SD) | Selected configurations across 10 runs |
|---|---:|---:|---:|---:|
| Random search | 8.0 | 15.8 | 253 ± 450 s | 10 unique |
| QIEA | 8.0 | 16.0 | 161 ± 226 s | 10 unique |
| QIEA, mutation off | 8.0 | 16.0 | 133 ± 138 s | 10 unique |

The random-search count is lower by two CNN fits in one seed-fold run: its eight unique bit strings included one empty layer mask, which received the predeclared invalid-configuration score without fitting a CNN. The QIEA and mutation-off methods each fitted two inner-fold CNNs for all eight evaluated candidates in every run. Thus the *configuration-call* budgets were equal, while realized CNN-fit counts differed slightly in that one comparison; this is retained and disclosed in the raw results.

The mean pairwise Jaccard similarity of selected input-layer sets was 0.432 for QIEA, 0.432 for the mutation-off ablation, and 0.444 for random search. Each method selected ten different exact configurations across the ten completed seed-fold runs (modal exact-configuration frequency 1/10). The selected configurations therefore show low exact stability. Full QIEA and mutation-off produced identical evaluated candidate sets and selected configurations in all ten runs; at this small search budget, the mutation gate contributed no observable selection or held-out difference. This does not prove that mutation is irrelevant at other budgets.

See `outputs/figures/step28_search_convergence.png` for the inner-objective traces and `outputs/figures/step28_outer_pr_auc.png` for held-out fold variation. The time measurements are from a CPU-only Windows run with TensorFlow; they should not be interpreted as a general speed comparison between algorithms or hardware.

## Interpretation and limitations

- **No measurable, reproducible QIEA advantage over random search is established.** The mean QIEA-minus-random PR-AUC difference is small relative to its seed-fold variation and its exploratory interval spans positive and negative values.
- The fixed CNN did better on average in this run, but its fold variation is very large. No model is declared a general winner from ten seed-fold observations.
- Two complete seeds provide limited information about optimizer-seed uncertainty. A third predeclared seed is incomplete and is not included in the result tables.
- In one paired run the random search evaluated one empty feature mask without training a CNN, so it used two fewer CNN fits than QIEA. The number of distinct objective calls was matched at eight, but actual CNN-fit parity was not perfect in that case.
- The search budget (8 configurations) is smaller than the Step 17 budget (42). The results answer an internally budget-matched Step 28 comparison, not a definitive rerun of Step 17 at 42 evaluations.
- The test folds contain only 4–8 DRY points each, and all 25 DRY points are clustered. Fold variation and bootstrap intervals cannot establish transfer to an independent DRY region.
- PERENNIAL/DRY is a well-status proxy, not direct groundwater-potential truth. This experiment does not independently validate the final groundwater-potential map.
- QIEA is implemented classically and ran on ordinary CPU TensorFlow. There was no quantum hardware, quantum speedup or quantum advantage claim.

## Reproducibility and saved outputs

From the project root, the experiment is launched with:

```powershell
python -u src/analysis/step28_qiea_experiments.py
```

The original candidate evaluations, per-fold held-out predictions and search traces are checkpointed under `outputs/metrics/step28_checkpoints/`. After the intended completed seed set has been selected, regenerate the CSV summaries and plots with:

```powershell
python src/analysis/summarize_step28_qiea_experiments.py
```

The summarizer includes only complete seeds 2027 and 31415 and records seed 27182 as incomplete/excluded.

- `src/analysis/step28_qiea_experiments.py` — repeated nested experiment using the existing QIEA and CNN utilities.
- `src/analysis/summarize_step28_qiea_experiments.py` — aggregation, paired bootstrap intervals, convergence plots and configuration-stability outputs.
- `outputs/configs/step28_qiea_experiment.json` — frozen configurations, seeds and analysis settings.
- `outputs/metrics/step28_run_summary.csv` — per-method, per-seed, per-fold outer metrics, runtime and evaluation counts.
- `outputs/metrics/step28_search_trace.csv` — each evaluated candidate and inner-fold score.
- `outputs/metrics/step28_convergence.csv` — running best inner objective by candidate evaluation.
- `outputs/metrics/step28_method_summary.csv` — descriptive method means and SDs.
- `outputs/metrics/step28_paired_comparisons.csv` — paired differences and exploratory hierarchical-bootstrap intervals.
- `outputs/metrics/step28_configuration_stability.csv` — exact-configuration and layer-set stability.
- `outputs/metrics/step28_seed_completion.csv` — complete and partial seed accounting.
- `outputs/predictions/step28_outer_predictions.csv` — outer-fold held-out predictions with sample, fold, seed and spatial-block IDs.
- `outputs/figures/step28_search_convergence.png` and `outputs/figures/step28_outer_pr_auc.png` — scientific plots.
- `outputs/logs/step28_execution.log` — execution log, including interruption/resume history.

Existing Step 17 model, prediction, metric and map files were not overwritten. No final map or target was changed.
