# MODEL AUDIT (Step 12)

**New analysis this audit:** `results/metrics/step12_audit_balanced_metrics_comparison.csv`
(majority-baseline, RF, and DNN, both splits, balanced accuracy + macro/weighted F1 - not previously computed).

## Orphaned artifact found and corrected

An untuned draft Random Forest script (`train_random_forest_potential.py`,
timestamped ~5 minutes before the official `train_random_forest_baseline.py`)
was found with its own model/metrics/prediction files still in
`models/random_forest/`, `results/metrics/`, `results/predictions/` -
never referenced by any report, but present and potentially confusing.
**Fixed:** moved to `*/​_superseded_step10_draft/` folders with an
explanatory README (nothing deleted, per audit instructions). The
draft's own numbers (validation Dry recall = 0.0, ROC-AUC = 0.852) are
consistent with an untuned model performing worse than the tuned
official one (Dry recall = 0.25, ROC-AUC = 0.889) - not a red flag,
just housekeeping.

## Random Forest (Step 10) - reproduced independently this audit

| Check | Result |
|---|---|
| Model reloads and re-predicts to match reported metrics exactly | **PASS** (ROC-AUC 0.9300, Dry recall 0.2500, confusion matrix [1,3,0,893] - bit-for-bit) |
| Preprocessing fit on train only | **PASS** (median match to train_samples.csv, not to combined data) |
| Hyperparameter search never touches test | **PASS** (code inspection: only X_val/y_val referenced in the search loop) |
| Uses class_weight, not resampling | **PASS** (`class_weight="balanced"` in `RandomForestClassifier`) |
| Random seed fixed | **PASS** (`RANDOM_STATE=42` throughout) |

## DNN (Step 11) - reproduced independently this audit

| Check | Result |
|---|---|
| Model reloads and re-predicts to match reported metrics exactly | **PASS** (ROC-AUC 0.7016, Dry recall 0.7500, confusion matrix [3,1,415,478] - exact) |
| Preprocessing fit on train only | **PASS** |
| EarlyStopping monitors validation only | **PASS** (`validation_data=(X_val, y_val)`; test first used post-training) |
| class_weight computed correctly | **PASS** (`compute_class_weight("balanced", ...)`, applied via `model.fit(class_weight=...)`) |
| Random seed fixed | **PASS** (`tf.keras.utils.set_random_seed(42)`) |
| Overfitting checked | Already discussed honestly in `reports/dnn_report.md` section 4 (modest gap between train/val loss, early stopping intervened at 21 epochs for the selected model) |

## Imbalance analysis - NEW this audit: is either model actually learning, or just exploiting imbalance?

| Model | Split | Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Majority baseline (always predict Perennial) | validation | 0.9949 | **0.5000** | 0.4987 | 0.9923 | - |
| Majority baseline | test | 0.9955 | **0.5000** | 0.4989 | 0.9933 | - |
| Random Forest | validation | 0.9936 | **0.6237** | 0.6412 | 0.9931 | 0.8890 |
| Random Forest | test | 0.9967 | **0.6250** | 0.6992 | 0.9957 | 0.9300 |
| DNN | validation | 0.3184 | **0.6574** | 0.2469 | 0.4765 | 0.8374 |
| DNN | test | 0.5362 | **0.6426** | 0.3555 | 0.6937 | 0.7016 |

**Both models score meaningfully above the 0.500 balanced-accuracy
majority-baseline** - confirming both are learning real signal, not
merely exploiting the 242:1 imbalance (a model that only ever predicts
Perennial would score exactly 0.500 balanced accuracy and ~0.499
macro-F1, as the baseline row shows).

**A genuinely interesting, previously-unreported nuance:** by balanced
accuracy alone, the DNN (0.643-0.657) edges out RF (0.624-0.625).
**But by macro-F1 - which also penalizes poor precision - RF (0.641-0.699)
clearly beats DNN (0.247-0.356).** This is because macro-F1 accounts
for the DNN's catastrophic precision (0.007) dragging down its
minority-class F1 score, while balanced accuracy (an average of
per-class recall only) does not. **This is a real methodological
lesson worth stating plainly: no single imbalance-aware metric tells
the whole story here - balanced accuracy and macro-F1 rank the two
models in opposite orders.** Neither number is wrong; they measure
different things.

## Verdict
**YELLOW.** Both models are honestly built, correctly avoid leakage,
and are independently reproducible from their saved artifacts - strong
marks. Held at YELLOW rather than GREEN because (a) the orphaned draft
artifacts needed cleanup (now fixed), and (b) the minority-class
sample size (4 test examples) means neither model's Dry-detection
performance is reliably estimated - already disclosed via the Step 10
Wilson CI, reinforced here with the balanced-accuracy/macro-F1
divergence as a second, independent signal of how sensitive these
conclusions are to metric choice.
