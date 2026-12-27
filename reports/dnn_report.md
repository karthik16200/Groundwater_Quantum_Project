# DNN Baseline - Step 11

**Full metrics:** `results/dnn/dnn_best_model_metrics.csv`
**Experiment log (all 5 configurations):** `results/dnn/dnn_experiment_log.csv`
**Predictions:** `results/dnn/dnn_predictions.csv`
**Model:** `models/dnn/dnn_potential_best_model.keras`
**Figures:** `figures/models/dnn/dnn_best_model_evaluation.png`, `dnn_all_experiments_comparison.png`

## 1. Architecture decision - sized for this dataset, not a default

Before choosing any architecture, the actual data constraints were
considered explicitly, per instructions:

| Factor | This dataset | Consequence for architecture |
|---|---|---|
| Sample count | 4,400 train rows | Moderate - fine for a small network |
| **Minority class count** | **17 train, 4 validation, 4 test** | Severe constraint - deep learning conventionally assumes thousands of examples per class; two orders of magnitude short here |
| Feature count | 9 real numeric features | Small input dimension - does not need wide layers |
| Target type | Binary classification | Sigmoid output, binary cross-entropy loss |
| Class balance | 242:1 | Requires class weighting or the model will only ever predict the majority class |

**Consequence:** a small, shallow network (starting point: 2 hidden
layers, 16 and 8 units, dropout 0.2) was used as the baseline
configuration, deliberately avoiding a large/deep architecture. With
only 17 minority training examples, a bigger network has enough
capacity to simply memorize them, and validation performance (also
only 4 examples) would not reliably reveal that overfitting - per
instructions, this was not attempted "to see if it helps."

- **Input layer:** 9 features (Dense input).
- **Hidden layers:** 1-2 layers, 8-32 units, tested across experiments (see section 3).
- **Activation:** ReLU (hidden), sigmoid (output).
- **Dropout:** 0.2-0.4, tested - justified specifically by the
  minority-class overfitting risk above.
- **Output layer:** 1 unit, sigmoid (probability of Perennial).
- **Loss:** binary cross-entropy.
- **Optimizer:** Adam, learning rate 3e-4 to 1e-3, tested.
- **Early stopping:** monitors validation ROC-AUC, patience=20,
  `restore_best_weights=True` - the model is never evaluated at its
  final (potentially overfit) epoch, only at its best validation-AUC epoch.
- **Class imbalance handling:** `class_weight={0: 129.4, 1: 0.50}`
  (computed via `sklearn.utils.class_weight.compute_class_weight`,
  "balanced" - inversely proportional to class frequency), passed to
  `model.fit()`. No resampling/SMOTE, consistent with Step 8's decision.

## 2. Five experiments run, all recorded

| Experiment | Hidden layers | Dropout | LR | Epochs (early-stopped) | Val ROC-AUC | Val Dry-recall |
|---|---|---|---|---|---|---|
| exp1_baseline | [16, 8] | 0.2 | 1e-3 | 145 | 0.8206 | 0.500 |
| exp2_more_dropout | [16, 8] | 0.4 | 1e-3 | 153 | 0.8134 | 0.500 |
| **exp3_smaller_net (selected)** | **[8]** | **0.2** | **1e-3** | **21** | **0.8374** | **1.000** |
| exp4_lower_lr | [16, 8] | 0.2 | 3e-4 | 24 | 0.7752 | 1.000 |
| exp5_wider | [32, 16] | 0.3 | 1e-3 | 125 | 0.8352 | 0.500 |

Selected by **validation ROC-AUC only** (test untouched during
selection): `exp3_smaller_net`, a single 8-unit hidden layer - the
**smallest** network tried performed best, consistent with the
architecture reasoning in section 1 (more capacity was not better,
given how little minority-class signal exists).

**A note on the AUC values in the training-curve figure**
(`dnn_all_experiments_comparison.png`): those curves use Keras's
built-in `AUC` metric, which approximates AUC via a fixed number of
threshold bins (200 by default) computed during training. The
authoritative final numbers in this report use `sklearn.roc_auc_score`
(exact, rank-based) computed once after training, on the
`restore_best_weights` model. With only 4 minority-class validation
examples, these two computations can diverge more visibly than they
would with larger data - the sklearn number is the one to trust; the
training-curve AUC is shown only to illustrate the optimization
trajectory, not as a final metric.

## 3. Final results - and a real, important contrast with the Random Forest baseline

| Metric | Validation | Test |
|---|---|---|
| Recall, class 0 (Dry) | **1.000** (4 of 4) | **0.750** (3 of 4) |
| Precision, class 0 (Dry) | **0.007** | **0.007** |
| Accuracy | 0.318 | 0.536 |
| ROC-AUC | 0.837 | 0.702 |
| Confusion matrix (test, [Dry, Perennial]) | | `[[3,1],[415,478]]` |

**This is a genuinely different, and practically worse, trade-off
than the Random Forest baseline (Step 10).** The DNN's aggressive
`class_weight` (129:1) pushes it to flag far more locations as "Dry"
overall - it catches 3 of 4 real Dry test wells (vs RF's 1 of 4), but
at the cost of **415 false positives** (real Perennial wells wrongly
flagged Dry) out of 897 test rows - test accuracy collapses to 53.6%.
Random Forest's `class_weight="balanced"` (a different mechanism -
reweighting samples in a bagged-tree ensemble, not a scalar loss
penalty) produced a far more conservative, higher-precision result
(Step 10: 1 of 4 caught, but only 3 false positives total).

**Neither number is "the DNN is better" or "RF is better" in
isolation** - they represent different points on the same underlying
precision/recall trade-off, driven by how each algorithm's imbalance
handling interacts with a 242:1 ratio and a 4-example test minority
class. ROC-AUC (rank-based, threshold-independent) suggests the DNN's
underlying ranking ability (0.70-0.84) is somewhat weaker than RF's
(0.89-0.93 from Step 10) - this is a more stable basis for comparing
the two models than the default-threshold confusion matrices, which
are both dominated by extreme-imbalance artifacts.

## 4. Overfitting check - genuinely inspected, not assumed absent

The selected model (`exp3_smaller_net`) stopped after only 21 epochs
(early stopping triggered quickly). Its loss curves
(`dnn_best_model_evaluation.png`, top-left) show train loss falling
faster than validation loss, with a visible but modest gap by epoch
20 - some overfitting is present, as expected for any model on this
little minority-class data, but early stopping intervened before it
became severe. The two smallest-epoch-count experiments (exp3, exp4)
also happen to be the two that achieved perfect validation Dry-recall
- plausibly because they stopped before the network had "settled into"
a more conservative decision boundary, not necessarily because they
generalize better. This is stated as a real, unresolved uncertainty,
not smoothed over.

## 5. What was NOT done

No architecture was hand-picked after seeing test results - all 5
experiments were scored on validation only, and the test set was
evaluated exactly once with the already-selected model. No number in
this report was estimated - every metric came from `sklearn` or
Keras's own training history. No claim is made that the DNN
"outperforms" or "underperforms" Random Forest in any absolute sense -
section 3 states the real, more nuanced comparison instead. This
model has not been deliberately overfit: early stopping was active in
every experiment, and its effect is visible and discussed, not hidden.

## 6. Next steps for modeling (not started here)

- CNN and the quantum-inspired model remain from the project's
  original list.
- Threshold tuning (rather than the default 0.5 cutoff used here)
  could rebalance the DNN's precision/recall trade-off - a reasonable
  next step given ROC-AUC shows real ranking ability even where the
  default-threshold confusion matrix looks poor.
- As with Step 10, any conclusion about either model's real-world
  Dry-detection rate should be treated cautiously given only 4 test
  (and 4 validation) Dry examples exist.
