# Step 29 — Advanced spatial generalization experiments

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Scope:** Groundwater-potential mapping only

## Finding

The experiments show that classification performance is sensitive to geographic separation, but they do **not** establish dependable generalization to an unseen part of Anantapur. DRY average precision (AP) generally falls in the larger-block/larger-buffer stress designs, especially for DNN and CNN, while individual folds vary widely and RF behaves inconsistently. The geographic cluster holdout is infeasible: its training set has 5,158 PERENNIAL labels and zero DRY labels. No final map was independently validated.

The target remains the observed PERENNIAL/DRY well-status proxy. It is not a direct measurement of groundwater potential. The 21 DRY wells available to the new development-only folds are drawn from the project's 25 clustered DRY records; the four DRY records in the legacy test split were never opened or used for Step 29 design, partitions, fitting or scoring.

No model is declared a winner. Fold variability, low DRY support, the spatial cluster, unavailable positive examples in several inner splits and the proxy target make ranking unreliable. The classical QIEA remains an optimizer inspired by quantum concepts; this experiment makes no claim of quantum hardware or advantage.

## Evidence reviewed and data boundary

Review 2's spatial validation was inspected in [`reports/SPATIAL_VALIDATION_AUDIT.md`](reports/SPATIAL_VALIDATION_AUDIT.md), [`outputs/metrics/step17_cv_fold_audit.csv`](outputs/metrics/step17_cv_fold_audit.csv), and the saved Step 17 OOF predictions. It used five 5 km spatial-block folds with a 2 km buffer on the 6,076-record cohort. Its five folds contain 4–8 DRY test records and retained-train minimum distances of about 2 km. Review 2 itself explicitly limits its inference to nearby unseen wells around the known DRY cluster.

For new experiments, the runner reads only `results/data/train_samples.csv` (4,400 records: 4,383 PERENNIAL, 17 DRY) and `results/data/validation_samples.csv` (779: 775 PERENNIAL, 4 DRY), for 5,179 development records total. The runner does not load `results/data/test_samples.csv`; after model runs I read only its split size and class counts for an exclusion audit (897 records, including four DRY). Those values were not used in scale selection, partitioning, model fitting or scoring. The existing Review 2 scores are included as a separately tagged historical reference only; they were appended after the new design and model run and are not mixed into the new development-cohort summaries.

The nine existing terrain/hydrology predictors were used. Step 25 accepted no new feature layer, so Step 29 made no feature-table, target, map, model-weight or existing prediction changes. All existing project data and model outputs were preserved.

## Spatial-scale rationale and protocol

Distances are in metres in EPSG:32643. The grid origin is fixed at (0,0), so an excluded area does not move the block grid. Candidate scales were declared in code before the new model metrics were generated. The final held-out test split was not used to select scales.

Using only the legacy training cohort (n=4,400; 17 DRY), the measured training extent is about 181 km east-west by 163 km north-south. The DRY training-coordinate bounding box is 19.1 km by 8.6 km. Five-kilometre blocks retain the existing Review 2 reference scale; 10 km tests the training-only label-correlation decay range; 20 km is a cluster-scale stress case. Buffer distances are 0, 2, 5 and 10 km: 0 isolates the block-only effect, 2 km reproduces the existing buffer, 5 km is one 5 km cell width, and 10 km is paired with the 20 km stress design.

The training-only, 500,000-pair sampled autocorrelation analysis is saved in [`outputs/metrics/step29_training_autocorrelation.csv`](outputs/metrics/step29_training_autocorrelation.csv). Mean pairwise correlation across the nine features declines from 0.276 at 0–2.5 km, to 0.169 at 2.5–5 km, 0.148 at 5–10 km, 0.114 at 10–20 km, and 0.072 at 20–40 km. The well-status label correlation is 0.223 at 2.5–5 km and 0.172 at 5–10 km, then approximately zero beyond 10 km. Label-correlation estimates are especially fragile because only 17 DRY labels contribute and they are clustered.

| Design | Outer spatial folds | Seeds | Block | Buffer | Rationale |
|---|---:|---|---:|---:|---|
| 5 km blocks / 0 km buffer | 5 | 42 | 5 km | 0 km | Block-only reference |
| 5 km blocks / 2 km buffer | 10 | 42, 2027 | 5 km | 2 km | Review 2 scale; repeated spatial CV |
| 5 km blocks / 5 km buffer | 5 | 42 | 5 km | 5 km | Buffer-width sensitivity |
| 10 km blocks / 5 km buffer | 5 | 42 | 10 km | 5 km | Larger-block sensitivity |
| 20 km blocks / 10 km buffer | 5 | 42 | 20 km | 10 km | DRY-cluster-scale stress test |

Every design uses five-fold `StratifiedGroupKFold` on whole blocks. Model comparisons use identical outer and inner partitions. RF, DNN, CNN and QI-CNN use their preserved project implementations/configurations; DNN early stopping and QI-CNN search use only inner training/validation. Preprocessing is fit on the applicable training partition. Outer-fold labels are used only for stratified fold construction and outer scoring, never for model fitting or hyperparameter selection. The QI-CNN continues to use the existing classical 15-bit QIEA with a maximum of four unique candidate evaluations per outer fold.

For each fold, `training_count` is the retained outer training set used for the final refit; `validation_count` is the inner validation subset used for model selection/early stopping and is included in the final refit training set after selection. `inner_search_training_count` is the disjoint inner fitting subset. Counts and PERENNIAL/DRY composition are saved alongside UTM extents, within-partition nearest-neighbour spacing, test-to-train nearest distances, block overlap, buffer violations and model metrics. No fold is removed from the CSV. Undefined single-class test metrics are marked `valid_single_class_test`; folds without training DRY or with an unusable positive-class inner split are explicitly flagged.

## Results

### Review 2 historical reference

These means are recomputed from the existing saved Step 17 fold predictions, not from new training. Values are five-fold mean with fold standard deviation (SD). The full-cohort historical reference is not directly comparable to the development-only Step 29 CV.

| Model | DRY AP mean ± SD | ROC-AUC mean | Balanced accuracy | Macro F1 | DRY precision | DRY recall |
|---|---:|---:|---:|---:|---:|---:|
| RF | 0.190 ± 0.211 | 0.868 | 0.525 | 0.524 | 0.050 | 0.050 |
| DNN | 0.145 ± 0.215 | 0.823 | 0.662 | 0.530 | 0.039 | 0.340 |
| CNN | 0.215 ± 0.206 | 0.920 | 0.753 | 0.607 | 0.147 | 0.520 |
| QI-CNN | 0.184 ± 0.210 | 0.877 | 0.756 | 0.548 | 0.062 | 0.540 |

### New development-only spatial validation

AP and ROC-AUC are threshold-free. Balanced accuracy, macro F1 and per-class precision/recall use the unchanged 0.5 probability threshold. Entries are fold means; AP is shown as mean ± fold SD and the `n` column is the number of class-complete outer folds with an estimable AP. These are descriptive fold summaries, not independent-sample confidence intervals.

| Design | Model | n | DRY AP mean ± SD | ROC-AUC | Balanced accuracy | Macro F1 | DRY precision | DRY recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 5 km / 0 km | RF | 5 | 0.324 ± 0.188 | 0.922 | 0.500 | 0.499 | 0.000 | 0.000 |
| 5 km / 0 km | DNN | 5 | 0.255 ± 0.210 | 0.893 | 0.878 | 0.590 | 0.119 | 0.783 |
| 5 km / 0 km | CNN | 5 | 0.385 ± 0.295 | 0.945 | 0.714 | 0.563 | 0.106 | 0.450 |
| 5 km / 0 km | QI-CNN | 5 | 0.137 ± 0.144 | 0.877 | 0.757 | 0.566 | 0.091 | 0.542 |
| 5 km / 2 km | RF | 10 | 0.279 ± 0.172 | 0.896 | 0.500 | 0.499 | 0.000 | 0.000 |
| 5 km / 2 km | DNN | 10 | 0.298 ± 0.248 | 0.904 | 0.725 | 0.574 | 0.107 | 0.463 |
| 5 km / 2 km | CNN | 10 | 0.316 ± 0.261 | 0.926 | 0.739 | 0.619 | 0.215 | 0.492 |
| 5 km / 2 km | QI-CNN | 10 | 0.177 ± 0.169 | 0.888 | 0.711 | 0.591 | 0.205 | 0.450 |
| 5 km / 5 km | RF | 3 | 0.180 ± 0.244 | 0.828 | 0.500 | 0.499 | 0.000 | 0.000 |
| 5 km / 5 km | DNN | 3 | 0.149 ± 0.089 | 0.783 | 0.738 | 0.598 | 0.171 | 0.500 |
| 5 km / 5 km | CNN | 3 | 0.195 ± 0.154 | 0.775 | 0.499 | 0.498 | 0.000 | 0.000 |
| 5 km / 5 km | QI-CNN | 0 | Not estimable | — | — | — | — | — |
| 10 km / 5 km | RF | 4 | 0.061 ± 0.090 | 0.856 | 0.500 | 0.499 | 0.000 | 0.000 |
| 10 km / 5 km | DNN | 4 | 0.159 ± 0.186 | 0.834 | 0.552 | 0.547 | 0.281 | 0.115 |
| 10 km / 5 km | CNN | 4 | 0.177 ± 0.268 | 0.875 | 0.538 | 0.514 | 0.021 | 0.083 |
| 10 km / 5 km | QI-CNN | 1 | 0.029 | 0.967 | 0.498 | 0.499 | 0.000 | 0.000 |
| 20 km / 10 km | RF | 3 | 0.191 ± 0.319 | 0.696 | 0.500 | 0.498 | 0.000 | 0.000 |
| 20 km / 10 km | DNN | 3 | 0.090 ± 0.100 | 0.641 | 0.559 | 0.544 | 0.237 | 0.125 |
| 20 km / 10 km | CNN | 3 | 0.057 ± 0.071 | 0.752 | 0.500 | 0.498 | 0.000 | 0.000 |
| 20 km / 10 km | QI-CNN | 0 | Not estimable | — | — | — | — | — |

RF has non-zero ranking performance under AP in some folds, but at the fixed 0.5 threshold it predicts no DRY wells in any new spatial fold: mean DRY recall is zero in each design. This is why accuracy or ROC-AUC alone would misstate minority-class usefulness. CNN and DNN thresholded DRY recall also varies sharply by fold and separation; precision remains low.

On the shared 10-fold 5 km/2 km design, descriptive paired AP differences were mixed: CNN minus RF averaged +0.037 (SD 0.165; positive on 5/10 folds), CNN minus DNN +0.019 (SD 0.101; positive on 6/10), and CNN minus QI-CNN +0.139 (SD 0.262; positive on 7/10). The ranges include meaningful losses as well as gains. No formal significance claim is justified from these overlapping, small-cluster folds.

### Geographic separation and feasibility

Median test-to-retained-training distance averaged about 3.9 km for 5 km/0 km, 4.8 km for 5 km/2 km, 7.5 km for 5 km/5 km, 11.7 km for 10 km/5 km, and 27.3 km for 20 km/10 km. Minimum retained distances passed the intended buffer: 2,000.1 m, 5,000.2 m, 5,000.4 m and 10,001.8 m for the buffered designs. There were zero train/test shared blocks and zero buffer violations in the generated folds. The no-buffer design has train/test points as close as 94.9 m and up to 313 retained training points within 810 m of a test point in one fold, a relevant CNN-patch support overlap/dependence diagnostic.

As a descriptive pooled check across the class-complete folds from different designs, Spearman association between median test-to-train distance and DRY AP was negative for CNN (rho −0.49, n=25), DNN (−0.34, n=25), and RF (−0.47, n=25), and weaker for QI-CNN (−0.18, n=16). These folds are not independent and designs differ in training size, DRY support and buffer, so this is evidence of sensitivity, not a causal distance effect or a formal trend test. The 20 km/10 km RF mean is highly variable (0.191 ± 0.319), illustrating why no monotone model ranking is claimed.

The 5 km/5 km design leaves zero DRY in two outer training folds and only three feasible outer folds; QI-CNN has no usable positive-class inner search validation in the remaining folds. The 10 km/5 km and 20 km/10 km designs also yield several single-class outer test folds or inner splits without a DRY positive. The 20 km/10 km design has only 1–21 DRY in its training folds and 0–16 in test folds. All these cases are retained and flagged in the metrics and partition audit.

The geographic-cluster holdout assigns the legacy training DRY envelope to test: 5,158 training records have 0 DRY, while the holdout contains 21 DRY and no PERENNIAL records. It is correctly marked `infeasible_no_training_DRY`; model metrics are undefined. This directly confirms that the current label distribution cannot support a model trained in a DRY-free region and evaluated on the known DRY cluster, nor the converse with useful DRY training support.

## Interpretation and limitations

- The larger-separation designs generally expose weaker and more variable held-out classification, especially for DNN/CNN, but they also remove many training records and frequently lose positive examples. Their metrics cannot isolate distance from training-size and class-support effects.
- RF, DNN, CNN and QI-CNN behave differently; the apparent ranking depends on the design and metric. RF's zero DRY recall at threshold 0.5 is a practical warning despite non-zero AP in several folds.
- The label is a PERENNIAL/DRY well-status proxy, not a measured groundwater-potential outcome. Spatial generalization of this proxy is not equivalent to validation of a groundwater-potential map.
- Twenty-one development DRY records are clustered in one small area; the final old test split was intentionally excluded. Some stress folds have too few DRY examples for stable evaluation or model selection.
- The geographic cluster holdout has no DRY labels in training, so no cross-cluster performance estimate is possible. Independent groundwater-potential validation remains absent.
- Existing covariates are only the accepted terrain/hydrology features. Missing rainfall, geology/lithology, soil, LULC, NDVI and lineament layers may contribute to transfer failure; Step 29 cannot identify their causal role.
- No formal confidence interval or inferential test is reported. Fold SD and paired fold differences are descriptive because observations recur across alternative designs and the rare class has a single spatial cluster.

## Reproducibility and outputs

From the project root, the full experiment can be rerun with:

```powershell
python -u src/analysis/step29_spatial_generalization.py
```

This regenerates partitions and model outputs. The existing fitted run is preserved in the per-fold JSON checkpoints and execution log. The final audit enrichment (partition bounds, nearest-neighbour diagnostics, explicit single-class statuses and figure refresh) can be repeated without model fitting with:

```powershell
python src/analysis/step29_finalize_outputs.py
```

Primary artifacts:

- [`STEP29_SPATIAL_FOLD_METRICS.csv`](STEP29_SPATIAL_FOLD_METRICS.csv) — historical reference plus every new model/fold row, including undefined/infeasible statuses and per-class confusion-derived metrics.
- [`outputs/configs/step29_validation_protocol.json`](outputs/configs/step29_validation_protocol.json), [`outputs/configs/step29_partition_definitions.csv`](outputs/configs/step29_partition_definitions.csv), and [`outputs/configs/step29_partition_assignments.csv`](outputs/configs/step29_partition_assignments.csv) — frozen designs and row-level fold membership, including cluster holdout.
- [`outputs/metrics/step29_fold_design_audit.csv`](outputs/metrics/step29_fold_design_audit.csv) and [`outputs/metrics/step29_cluster_holdout_audit.csv`](outputs/metrics/step29_cluster_holdout_audit.csv) — class counts, counts by role, geographic coverage, nearest-neighbour and overlap/buffer diagnostics.
- [`outputs/predictions/step29_outer_predictions.csv`](outputs/predictions/step29_outer_predictions.csv) — held-out per-well predictions for successful fits.
- [`outputs/metrics/step29_qiea_search_trace.csv`](outputs/metrics/step29_qiea_search_trace.csv) and `outputs/metrics/step29_checkpoints/` — classical QIEA candidate search traces and resumable fold results.
- [`outputs/logs/step29_execution.log`](outputs/logs/step29_execution.log) — completed run log.
- [`STEP29_SPATIAL_VALIDATION_FIGURES/`](STEP29_SPATIAL_VALIDATION_FIGURES/) — training-only autocorrelation, fold maps, all class-complete AP folds, and AP versus geographic separation.

Step 29 changes no groundwater target or feature dataset, and it makes no map-accuracy or cross-region-transfer claim. The next useful scientific step is to obtain independent, real DRY/perennial evidence outside the existing DRY cluster, or additional spatially distributed CGWB observations with suitable target definitions, before attempting a definitive geographic transfer test.
