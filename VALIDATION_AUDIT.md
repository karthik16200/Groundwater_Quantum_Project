# VALIDATION AUDIT (Step 12)

## Split methodology - re-verified

`results/data/{train,validation,test}_samples.csv` implement a hybrid
strategy (`src/preprocessing/build_train_val_test_split.py`):
- **Majority class (Perennial, n=6,051):** spatial block split - a
  4x4 grid over the district, whole blocks assigned to train/val/test
  by cumulative sample count (seed=42).
- **Minority class (Dry, n=25):** stratified random split among
  themselves (since spatial holdout is meaningless for one small cluster).

**Re-verified this audit:** 6,076 total rows across the three files,
zero sample_id overlap (checked directly, not assumed). Split sizes:
train 4,400 / validation 779 / test 897.

## NEW spatial diagnostic run this audit: nearest-neighbor cross-split rate

Not computed in Step 9 - added here as a more direct leakage check
than the general autocorrelation measurement Step 9 already did.

For every well, its nearest neighbor's split was checked:

| Split | n | Nearest-neighbor SAME split | Nearest-neighbor CROSS split | Median NN distance |
|---|---|---|---|---|
| Train | 4,400 | 99.5% | 0.5% | 275m |
| Validation | 779 | 98.7% | 1.3% | 294m |
| Test | 897 | 98.9% | 1.1% | 375m |

**Majority class: spatial separation is excellent** - over 98.7% of
wells in every split have their nearest real neighbor in the *same*
split, confirming the spatial block assignment is doing its job.

**Minority (Dry) class: real, quantified leakage exists** - checked
individually for all 25 Dry wells: **8 of 25 (32%) have their nearest
neighbor in a *different* split**, at distances as close as 355-513m.
This was already flagged qualitatively in Step 9 ("this trades a small
amount of local leakage risk for the minority class") - **this audit
adds the actual number: 32%, not just "some."** This does not change
the split (spatially separating 25 points in one small cluster into
three groups is not achievable without discarding real data or
fabricating more, exactly as Step 9 concluded), but the quantification
belongs in the record.

## Preprocessing leakage - tested directly, not assumed

Both saved pipelines (`models/random_forest/rf_preprocessing_pipeline.joblib`,
`models/dnn/dnn_preprocessing_pipeline.joblib`) were reloaded this
audit and their learned `RobustScaler.center_` (median) values were
compared against:
1. A manual median computed from `results/data/train_samples.csv` alone - **exact match, all 9 features, both pipelines.**
2. A manual median computed from train+validation+test combined - **does not match** (confirms train-only fitting, not a coincidence).

**Verdict: zero preprocessing leakage, confirmed by reproducing the
fitted statistics independently, not by reading the code and trusting
it does what it says.**

## Model-selection leakage - checked

Random Forest: hyperparameter grid search loop
(`src/models/train_random_forest_baseline.py`) only references
`X_val`/`y_val` inside the search; `X_test`/`y_test` first appear
after `best_model` is already selected. DNN: identical pattern
(`EarlyStopping` monitors `val_auc` via `validation_data=(X_val,y_val)`;
`X_test` first used at line 189, after training completes). **No
model-selection leakage found in either script.**

## Reproducibility - tested by independent reload

Both `rf_potential_baseline.joblib` and `dnn_potential_best_model.keras`
were reloaded fresh this audit (a new Python process, not reusing
anything in memory from the original training run) and used to
re-predict on `test_samples.csv`. Results matched the originally
reported metrics **exactly** (ROC-AUC, Dry-class recall/precision,
confusion matrix cells, to at least 4 decimal places) for both models.
**This is strong, direct evidence against fabrication** - the saved
artifacts genuinely produce the numbers that were reported, verified
independently rather than trusted.

## Verdict
**YELLOW.** The split methodology, preprocessing, and model-selection
process are all sound and independently verified (would be GREEN on
their own). Held at YELLOW specifically because of the newly-quantified
32% minority-class cross-split adjacency - a real, unavoidable
limitation given only 25 Dry wells exist, not a processing error, but
significant enough that any future minority-class performance
comparison across splits should account for it explicitly. No fix is
proposed beyond what Step 9 already implemented, since none is
possible without discarding or fabricating data - the correct action
is to keep stating this limitation prominently, which this audit does.
