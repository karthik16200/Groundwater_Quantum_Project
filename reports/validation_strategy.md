# Validation Strategy for Spatial Groundwater Data - Step 9

**Split files:** `results/data/train_samples.csv`, `validation_samples.csv`, `test_samples.csv`
**Split code:** `src/preprocessing/build_train_val_test_split.py`

## 1. Why random splitting is a real problem here, not a theoretical one

Spatial data violates the i.i.d. assumption that random train/test
splits depend on: nearby locations tend to be more similar than
distant ones (Tobler's First Law of Geography). If a randomly-split
test point sits 50m from a training point, the model can effectively
"look up" its neighbor's answer through shared local terrain rather
than learning a generalizable relationship - producing test accuracy
that looks great but doesn't reflect how the model would perform on a
genuinely new area.

**This was checked directly on this project's own data, not assumed:**

| Check | Nearest-neighbor wells | Random well pairs | Ratio |
|---|---|---|---|
| Target label agreement | **99.95%** | ~99.18% (expected if labels were spatially random) | slightly elevated |
| Elevation, mean absolute difference | 3.39 m | 151.12 m | **44.5x more similar** |
| Distance to waterbody, mean absolute difference | 214.5 m | 947.1 m | **4.4x more similar** |
| Slope, mean absolute difference | 0.625 deg | 0.779 deg | 1.2x |
| TWI, mean absolute difference | 1.968 | 2.072 | 1.1x |

Median nearest-neighbor well spacing is ~290 m. **A randomly-split
test well is, on average, feature-nearly-identical to some training
well** (especially in elevation and waterbody proximity) - a model
could score well on a random split by exploiting this local similarity
rather than by learning real controls on groundwater occurrence. This
is exactly the "overly optimistic results" the instructions warn
about, demonstrated with this project's real coordinates rather than
argued only in the abstract.

## 2. Four candidate strategies investigated

### 1. Random split
- **Mechanism:** shuffle all samples, split by fraction.
- **Verdict: rejected as primary strategy** - directly vulnerable to
  the leakage demonstrated in section 1. Would systematically
  overstate accuracy.

### 2. Spatial block split
- **Mechanism:** divide the study area into a grid; assign whole
  blocks to train/val/test, so no split boundary cuts through a dense
  neighborhood.
- **Tested directly (Step 8, logged in `logs/step8_spatial_split.log`):**
  a first attempt applied to ALL labeled wells put **all 25 real Dry
  wells into a single side**, because they occupy one small cluster
  in the district's NW corner. The other side had zero Dry examples -
  useless for evaluating the minority class.
- **Verdict:** correct in principle for the spatially-spread majority
  class; **fails outright** for the tightly-clustered minority class
  on its own.

### 3. Spatial cross-validation (k-fold spatial blocking)
- **Mechanism:** rotate which spatial block is held out across k
  folds, averaging performance - more robust than a single spatial
  split, standard practice for spatial model *selection*.
- **Verdict:** valuable for future hyperparameter tuning (and
  recommended there - see section 4), but doesn't solve the minority-
  cluster problem either: every fold that holds out the NW region
  would still have zero Dry examples in whichever fold contains it,
  and every other fold would have zero Dry examples to evaluate
  against. Not adopted as the primary held-out test mechanism for
  that reason, though it remains useful during model development.

### 4. Well-based validation
- **Mechanism (as usually defined):** group by well identity so
  repeated measurements from the same well never span train and test.
- **Checked against this data specifically:** each well in this
  dataset contributes exactly one observation (a single field-recorded
  status, no repeat visits or time series - confirmed in Step 6/7).
  With one record per well, grouping "by well" is mathematically
  identical to a random split at the well level - it does **not**
  address spatial autocorrelation between *different*, nearby wells
  at all.
- **Verdict: not applicable as a distinct strategy here** - it would
  collapse to option 1 and inherit the same leakage risk. Recorded
  as investigated and correctly rejected, not silently skipped.

## 3. Selected approach: hybrid spatial-block / stratified-random split

Given the majority class is well-distributed but the minority class
is a single tiny cluster, no single one of the four standard
strategies works cleanly on its own. The defensible resolution,
already prototyped in Step 8 and extended here to three-way:

- **Majority class (Perennial, n=6,051):** spatial block split. The
  district bounding box is divided into a 4x4 grid (14 occupied
  blocks); blocks are randomly assigned (seed=42) to train/validation/
  test so that **whole blocks**, not scattered points, land in each
  split - genuine spatial separation for 99.6% of the labeled data.
- **Minority class (Dry, n=25):** stratified random three-way split
  among themselves only (train/val/test), since spatial holdout for a
  single small cluster would just produce all-or-nothing across
  whichever split contains it - not usable for evaluation either way.
  This trades a small, explicitly-acknowledged amount of local
  leakage risk for the minority class specifically, in exchange for
  having any real Dry-well examples in all three splits at all.

**This is the same trade-off documented in Step 8**, extended from a
two-way to a three-way split here.

## 4. Final split

| Split | Total rows | Perennial | Dry |
|---|---|---|---|
| Train | 4,400 (72.4%) | 4,383 | 17 |
| Validation | 779 (12.8%) | 775 | 4 |
| Test | 897 (14.8%) | 893 | 4 |

Target ratios were 70/15/15; actual ratios differ slightly because
majority-class blocks can only be assigned as whole units (14 blocks
don't divide perfectly into thirds by count). Verified: **zero**
sample_id appears in more than one split file (6,076 total rows
across all three, all unique).

## 5. Guarantees for downstream use

- **Preprocessing:** per Step 8's design, any imputer/scaler must be
  `.fit()` on `train_samples.csv` only, then `.transform()`-ed onto
  validation and test - never the reverse. Step 8's pipeline code
  already follows this pattern and is directly reusable here by
  swapping in this step's three-way split.
- **Feature selection (not yet performed):** whenever a future step
  selects or weights features, it must use only `train_samples.csv`
  (or train+validation at most) - `test_samples.csv` must stay
  invisible until final evaluation.
- **Hyperparameter optimization (not yet performed):** `validation_samples.csv`
  exists specifically for this - tune on train, select
  hyperparameters by validation performance, and touch
  `test_samples.csv` only once, at the very end, for a final unbiased
  estimate.
- **Spatial separation:** achieved for the majority class via whole-
  block assignment. For the minority class, spatial separation is
  **not** achieved (stated plainly in section 2 and 3) - this is a
  genuine limitation of having only 25 real examples in one small
  area, not something a different split algorithm could fix without
  either discarding real data or fabricating additional Dry
  observations, both of which this project's rules prohibit.

## 6. What was NOT done

No sample was duplicated, fabricated, or moved between splits after
assignment to improve balance. No random split was used for the
majority class despite being simpler. No pretense that the minority-
class split achieves the same spatial rigor as the majority-class
split - the limitation is stated directly rather than glossed over.
