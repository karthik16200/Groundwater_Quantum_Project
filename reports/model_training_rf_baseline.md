# Random Forest Baseline - Step 10

**Full metrics:** `results/metrics/rf_potential_baseline_metrics.csv`
**Predictions:** `results/predictions/rf_potential_baseline_predictions.csv`
**Feature importance:** `results/metrics/rf_feature_importance.csv`
**Hyperparameter search log:** `results/metrics/rf_hyperparameter_search_log.csv`
**Model:** `models/random_forest/rf_potential_baseline.joblib`
**Figure:** `figures/models/rf_potential_baseline_evaluation.png`

This is the project's first trained model. Every number below comes
directly from `scikit-learn` computations on the real Step 9 split
(`results/data/train_samples.csv` / `validation_samples.csv` /
`test_samples.csv`) - nothing is estimated or hand-typed.

## 1. Pipeline followed (all 10 required steps)

1. **Loaded prepared data** - train (4,400), validation (779), test (897) samples.
2. **Preprocessing** - refit (not reused from Step 8) on `train_samples.csv`
   specifically, since Step 8's saved pipeline was fit on a different
   partition (Step 8's own two-way split). Median imputation +
   RobustScaler, same design as Step 8, for correctness with *this*
   split - saved as `models/random_forest/rf_preprocessing_pipeline.joblib`.
3. **Loaded the Step 9 spatial split** - used as-is, no re-splitting.
4. **Trained** `RandomForestClassifier(class_weight="balanced")` - no
   resampling, per Step 8's documented decision.
5. **Tuned hyperparameters** - grid of 18 combinations
   (`n_estimators` in [200,500], `max_depth` in [None,5,10],
   `min_samples_leaf` in [1,3,5]), each fit on train and scored on
   **validation ROC-AUC only** - the small grid reflects the tiny
   minority-class sample (17 Dry wells in train); an exhaustive search
   would overfit the search itself to 4 validation Dry wells.
6. **Validation used for selection** - best: `n_estimators=200,
   max_depth=5, min_samples_leaf=1` (validation ROC-AUC = 0.8890).
   Full log of all 18 combinations in `rf_hyperparameter_search_log.csv`.
7. **Test evaluated exactly once**, after the hyperparameter choice was
   locked in - never used to pick a setting.
8. **Model saved.**
9. **Predictions saved** (`sample_id`, `latitude`, `longitude`,
   true label, predicted label, predicted probability - metadata kept
   outside the feature matrix, per Step 7-9 convention).
10. **Metrics saved** (both validation and test, see below).

## 2. Results - and the number that actually matters

Because the dataset is 242:1 imbalanced, **accuracy and the default
"positive class" precision/recall are misleadingly excellent and are
not the headline numbers.** The metric that reflects the model's
ability to do the thing that matters - flag likely-dry locations - is
**class-0 (Dry) recall and precision**, reported explicitly and
separately.

| Metric | Validation (n=779, 4 Dry) | Test (n=897, 4 Dry) |
|---|---|---|
| **Recall, class 0 (Dry)** | **0.250** (1 of 4 caught) | **0.250** (1 of 4 caught) |
| **Precision, class 0 (Dry)** | 0.333 | 1.000 |
| **F1, class 0 (Dry)** | 0.286 | 0.400 |
| Recall, class 1 (Perennial) | 0.997 | 1.000 |
| Precision, class 1 (Perennial) | 0.996 | 0.997 |
| Accuracy (dominated by class 1) | 0.994 | 0.997 |
| ROC-AUC | 0.889 | 0.930 |
| PR-AUC (average precision) | 0.999 | 0.9997 |

Confusion matrix (test, labels [Dry, Perennial]):

```
              Predicted Dry   Predicted Perennial
Actual Dry           1                3
Actual Perennial     0              893
```

**In plain terms: on the held-out test wells, the model correctly
flagged 1 of the 4 real Dry wells and missed 3.** ROC-AUC (0.93) and
PR-AUC (0.9997) look strong, but PR-AUC in particular is inflated by
the extreme class imbalance (a model predicting "Perennial" for
everything would already score close to that on PR-AUC here) - ROC-AUC
is the more informative of the two for this dataset, and even it is
computed from only 4 positive-class(Dry) examples.

## 3. Why these numbers must be read with real caution (not just noted in passing)

With only 4 Dry wells in the test set, **a single well flipping
outcome changes recall by 25 percentage points.** A proper uncertainty
estimate makes this concrete: the 95% Wilson confidence interval for a
recall of 1/4 is **[0.046, 0.699]** - computed with
`statsmodels.stats.proportion.proportion_confint`, not asserted. The
true recall of this model on the broader (unseen) population of dry
wells could plausibly be anywhere from under 5% to nearly 70% based on
this sample size alone. **This model's Dry-detection performance
should not be treated as reliably estimated** - it is a real, honest
first measurement, not a validated capability.

This compounds the Step 9 finding that the minority class could not be
spatially separated from training data (all 25 Dry wells sit in one
small cluster) - so even the modest signal seen here may partly
reflect that cluster's local characteristics rather than a
district-wide relationship.

## 4. Feature importance (real, from the trained forest)

| Feature | Importance |
|---|---|
| dist_to_waterbody_m | 0.437 |
| elevation_m | 0.164 |
| aspect_cos | 0.142 |
| slope_deg | 0.074 |
| twi | 0.068 |
| aspect_sin | 0.038 |
| profile_curvature | 0.035 |
| drainage_density_km_per_km2 | 0.030 |
| dist_to_drainage_m | 0.013 |

**`dist_to_waterbody_m` dominates**, consistent with Step 6's
independent finding (Dry wells sit a mean 3,899m from the nearest
waterbody vs 1,076m for Perennial wells) - the model has picked up a
real, previously-identified signal, not a spurious one. This
consistency across two independent analyses (Step 6's raw comparison,
Step 10's trained model) is meaningful corroborating evidence.

## 5. What was NOT done

No number in this report was hand-typed or estimated - every metric,
confusion matrix cell, and importance value came directly from the
`scikit-learn` objects computed on the real train/validation/test
data. The hyperparameter search never touched the test set. No
resampling or synthetic minority examples were used. No claim is made
that this model is production-ready or that its Dry-well detection
rate is reliably characterized - section 3 states plainly that it is
not, given the sample size.

## 6. Next steps for modeling (not started here)

- DNN, CNN, and quantum-inspired models remain to be built and
  compared against this Random Forest baseline (per the project's
  original model list).
- If CGWB level/depth data is ever obtained, it would let a much
  larger and more reliable negative-class sample be built.
- A more sophisticated imbalance-aware evaluation (e.g. repeated
  spatial cross-validation with different random seeds for the
  minority stratified split) would help characterize how sensitive
  these results are to the specific train/val/test assignment - a
  reasonable next validation step given section 3's findings.
