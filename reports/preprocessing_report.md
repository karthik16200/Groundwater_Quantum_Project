# Preprocessing Pipeline Report - Step 8

> **Scope note (final):** groundwater vulnerability was later removed
> from the active project scope; the vulnerability preprocessing
> pipeline and its transformed datasets described below were moved to
> `archive/removed_vulnerability_scope/`. This report is preserved
> unchanged as a historical record; see `PROJECT_SCOPE_FINAL.md`.

**Full statistics:** `results/data/preprocessing_statistics.csv`
**Pipeline code:** `src/preprocessing/`
**Saved fitted pipelines:** `models/preprocessing/`

## 1. Train/test split methodology

### Groundwater potential dataset - hybrid spatial/stratified split

Step 7 discovered that PERENNIAL wells are spread along the district
perimeter while all 25 DRY wells cluster in one small NW area
(~9km x 19km). This creates a real tension:

- A **pure random split** would let a model learn "distance from
  boundary" as a shortcut, inflating apparent accuracy without real
  spatial generalization.
- A **pure spatial-block split** (tested first, logged in
  `logs/step8_spatial_split.log`) assigns whole geographic blocks to
  train/test - but because all 25 Dry wells sit in one cluster, this
  put **zero** Dry wells in the test set entirely. Not usable for
  evaluating the minority class at all.

**Resolution adopted:** a hybrid split -
- **Majority class (Perennial, n=6,051):** spatial block split (4x4
  grid over the district bounding box, 4 of 14 occupied blocks
  randomly assigned to test, seed=42) - preserves genuine spatial
  separation for the well-distributed majority class.
- **Minority class (Dry, n=25):** stratified random split among
  themselves only (80/20, seed=42) - spatial holdout isn't meaningful
  for a single tight cluster this small; it would only ever produce
  all-or-nothing. This trades a small amount of local spatial leakage
  for the minority class specifically, in exchange for having ANY
  real minority-class examples on both sides. Stated explicitly, not
  hidden.

**Result:** train = 3,214 rows (3,194 Perennial + 20 Dry), test =
2,862 rows (2,857 Perennial + 5 Dry).

### Groundwater vulnerability dataset - simple random split

No target exists for this dataset (Step 6), so there is no
label-leakage concern to guard against with spatial blocking. A
simple random 80/20 split (seed=42) was used: train = 18,775 rows,
test = 4,694 rows. The fitted pipeline is ready to reuse once a real
vulnerability target is obtained.

## 2. Pipeline architecture

Both datasets use the same `sklearn.pipeline.Pipeline` +
`sklearn.compose.ColumnTransformer` structure:

```
ColumnTransformer(
    numeric:     SimpleImputer(strategy="median") -> RobustScaler(),
    categorical: SimpleImputer(strategy="most_frequent") -> OneHotEncoder(handle_unknown="ignore"),
)
```

- **Numeric features (potential, 9):** elevation_m, slope_deg,
  profile_curvature, twi, drainage_density_km_per_km2,
  dist_to_drainage_m, dist_to_waterbody_m, aspect_sin, aspect_cos.
- **Numeric features (vulnerability, 10):** the same 9, plus
  well_density_per_km2 (valid here - see Step 7 for why it's excluded
  from the potential dataset specifically, to avoid target leakage).
- **Categorical features: none, for either dataset.** No soil,
  geology, or LULC data has been obtained yet (`MISSING_DATA.md`), so
  there are genuinely no categorical variables in the real feature
  set. The categorical branch is still wired into the
  `ColumnTransformer` with an empty column list, so adding a real
  categorical feature later needs no pipeline rewrite.
- **raw aspect_deg is dropped** from the feature matrix - its
  circular information is already captured by aspect_sin/aspect_cos
  (engineered in Step 7); including both would double-count it in
  incompatible representations.
- **latitude, longitude, and sample_id are never passed into the
  feature matrix.** They are carried alongside as separate columns in
  the output CSVs, exactly as instructed.

## 3. Why RobustScaler, not StandardScaler

Step 7's outlier check found real outliers in every feature (up to
~1.8% of rows for the potential dataset, ~3.1% for the vulnerability
grid) - genuine terrain values (steep hills, deep valleys), not data
errors, and the instructions explicitly forbid removing them.
`RobustScaler` centers on the median and scales by the interquartile
range, so these real extreme values influence the scale far less than
they would under `StandardScaler`'s mean/std - without deleting a
single observation. Confirmed post-transform: scaled train medians
are 0.0 (or -0.0) for every feature in both datasets (see the two
pipeline logs) - exactly as `RobustScaler` should produce.

## 4. Missing values, duplicates, NoData - re-verified, not re-fixed

Both pipeline scripts re-ran the missing-value and duplicate-
coordinate checks before fitting, as a safety net (not because Step 7
was expected to have missed anything): **0 duplicates, 0 missing
feature values** in both datasets, confirming Step 7's filtering held.
`SimpleImputer(strategy="median")` is still included in both
pipelines as a defensive measure for future data (e.g. if new samples
are added later with gaps), even though it has nothing to impute
today.

## 5. Class imbalance - NOT resampled, and why

The potential dataset's 242:1 (Perennial:Dry) imbalance is **not**
corrected here with a resampling technique like SMOTE. SMOTE
synthesizes new feature vectors by interpolating between existing
minority-class points - for 25 real Dry wells clustered in one small
area, this would manufacture fictitious groundwater observations that
don't correspond to any real well. That conflicts directly with this
project's explicit rule against fabricating groundwater data.
**Recommended handling, deferred to the model-training stage (not yet
started):** `class_weight="balanced"` (or equivalent) in whichever
classifier is eventually trained, which reweights the real 25 Dry
examples without inventing new ones.

## 6. Pipeline testing performed

Both scripts include an explicit reproducibility test: the fitted
pipeline is saved with `joblib.dump`, reloaded with `joblib.load`, and
used to `.transform()` the test set again. The reloaded output is
compared to the original with `np.allclose` - **both datasets passed
(`True`)**, confirming the saved pipeline objects are faithful,
reusable artifacts, not just in-memory objects that happen to work
once.

## 7. Outputs

| File | Contents |
|---|---|
| `models/preprocessing/potential_preprocessing_pipeline.joblib` | Fitted pipeline (potential dataset), fit on train only |
| `models/preprocessing/vulnerability_preprocessing_pipeline.joblib` | Fitted pipeline (vulnerability dataset), fit on train only |
| `data/processed/groundwater_potential_dataset_split.csv` | Full potential dataset + block/split assignment columns |
| `data/processed/groundwater_potential_train_transformed.csv` / `_test_transformed.csv` | Scaled features + sample_id/lat/lon/target, train and test |
| `data/processed/groundwater_vulnerability_train_transformed.csv` / `_test_transformed.csv` | Same, for the vulnerability dataset (target column present but empty) |
| `results/data/preprocessing_statistics.csv` | Raw vs. scaled descriptive statistics, both datasets, both splits (76 rows) |

## 8. What was NOT done

No synthetic samples were created (no SMOTE/oversampling). No real
observation was removed for being an outlier. No categorical encoding
was invented for data that doesn't exist. No test-set information was
used when fitting the imputer or scaler (`.fit()` was called only on
`X_train_raw` in both scripts - verified by code inspection, not just
assumed).
