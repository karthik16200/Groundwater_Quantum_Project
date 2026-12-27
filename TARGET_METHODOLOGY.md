# TARGET METHODOLOGY (Step 13)

This supersedes nothing in `TARGET_AUDIT.md` (Step 12) - it extends
it with a genuinely new capability unlocked by a real dataset acquired
this step.

## What existed before this step (unchanged, still valid)

`target_well_status` (Steps 6, 10, 11): a binary encoding of the real,
field-recorded Survey of India `well_type` attribute (PERENNIAL=1,
DRY=0). **This is a well-status proxy, not a groundwater depth
measurement** - stated plainly since Step 6, re-confirmed by code
tracing in Step 12's `TARGET_AUDIT.md`. It remains fully intact,
unchanged, and is still the dataset behind the original RF and DNN
models (`models/random_forest/rf_potential_baseline.joblib`,
`models/dnn/dnn_potential_best_model.keras`).

## What's new this step: real groundwater depth measurements

**Verified this step: real CGWB (Central Ground Water Board) depth-to-
water-level measurements exist and were obtained** - 201 monitoring
stations in Anantapur District, 5,755 quarterly readings from May 1996
to January 2017, re-published on GitHub by a researcher who obtained
them directly from CGWB by email (see `data/external/cgwb_craigdsouza_original/PROVENANCE.md`
for the full chain). **100% of the 201 stations fall inside this
project's own verified Anantapur boundary polygon** - checked
directly, not assumed.

This is **the real groundwater depth/level data this project has
lacked since Step 2**. It is:
- **Units:** meters below ground level (standard CGWB depth-to-water convention).
- **Dates:** preserved exactly as quarterly labels (e.g. "May 1996"); no temporal information was discarded or altered.
- **Coordinates:** real lat/lon per station, verified inside the district.
- **Duplicates:** zero duplicate WLCODE (well code) values - checked directly.

### A genuine data-quality note (not silently fixed)
One reading (station W04599, August 2004) is **-0.7m** - physically
impossible for a simple depth-to-water reading in the stated
convention (a negative value would imply the water table above ground
level, i.e. artesian/flowing conditions, which is possible but unusual
and unverifiable from this data alone). **This value was kept, not
altered or removed** - flagging a single anomalous real observation is
not the same as it being wrong, and this project's rules prohibit
altering genuine observations. It is documented here and in
`DATA_INVENTORY.csv` so anyone using this data downstream knows to
treat that one point with appropriate caution.

## The new regression attempt - honest result, not spun

`data/processed/groundwater_depth_regression_dataset.csv` (201
stations x 9 real terrain/hydrology covariates, the same features
used throughout this project) was built and modeled with a Random
Forest regressor (`src/models/train_rf_regression_groundwater_depth.py`),
using the same train-only-fit preprocessing and validation-selected
hyperparameter discipline as every prior model in this project.

**Result: test R2 = -0.539 (n=23 test stations).** A negative R2 means
the model performs **worse than simply predicting the training mean**
for every test station. The mean-baseline comparison confirms this
isn't a fluke of the trained model specifically - the baseline itself
also scores negative R2 (-0.396) on this small test set, meaning the
real depth values are simply not well-explained by terrain covariates
alone at this sample size.

**This is reported plainly, not reframed as a partial success.** It
is a genuinely useful scientific finding: unlike the coarser Perennial/
Dry classification (where distance-to-waterbody showed real, useful
signal - Steps 6 and 10), **actual measured depth-to-water is not
well-predicted by terrain alone.** This makes physical sense: real
aquifer depth is controlled substantially by geology, aquifer
properties, and recharge (rainfall) - none of which this project has
real data for yet. Terrain shapes surface processes (runoff,
infiltration tendency) but does not by itself determine how deep the
water table sits in a given hydrogeological unit.

## Target status - the requested clear statement

- **Groundwater potential (well-status classification):** PROXY target
  (real, field-recorded well status - PERENNIAL/DRY - not a
  measurement of level or potential itself). Unchanged from Steps 6/12.
- **Groundwater depth (regression):** REAL, MEASURED target (CGWB
  depth-to-water, meters below ground level) - genuinely new this
  step. Currently **not usefully predictable** from the terrain-only
  feature set available (negative test R2) - this is a data-
  sufficiency finding, not a target-definition problem. The target
  itself is scientifically sound; the available predictors are not
  yet sufficient to model it well.

## What would change this
Adding real soil, geology, or rainfall data (still missing - see
`MISSING_DATA.md`) is the most likely way to give this regression
target enough real signal to model usefully. This is now the clearest,
most concrete next acquisition priority the project has ever had -
not a vague "more data would help" statement, but a specific,
demonstrated modeling failure that names exactly what's missing.

## Step 26 — station audit and temporal regression re-analysis

The long-format CGWB table was rechecked directly: **5,755 readings from
201 stations, May 1996–January 2017**, in the source-documented unit of
metres below ground level. There are zero missing depth/coordinate rows,
zero duplicate station-date records, and all 201 station locations are
inside the project boundary. There are 18 station records across 9
duplicate-coordinate groups. The single −0.7 m W04599 reading (Aug 2004)
remains in the primary data and is excluded only in a reported sensitivity.
Station time coverage is unbalanced: 19–129 stations/year, 1–81 readings
per station, and 141 stations' latest reading is earlier than 2015.

The existing temporally constrained **T_C post-monsoon target** remains a
reasonable exploratory target: each station's November observations in
1998–2016 are averaged if at least three such observations exist (160
stations). This does not imply every station shares the same November
years. Its 5-repeat, 5-fold 20 km spatial-block CV RF result is **R²
−0.028, MAE 4.738 m, RMSE 7.171 m**, compared with fold-specific training
mean R² −0.016. On the same 160 stations, latest-reading RF R² is −0.056;
the improvement from temporal harmonization is modest and remains below
the mean baseline. The station-held-out panel GroupKFold result also
failed to beat the mean baseline: static RF R² −0.349; static plus season
and year RF −0.164; Ridge with season/year −0.036; baseline −0.005.
Removing the single negative depth did not resolve these results.

Within-station/year paired readings show November averages 3.247 m
shallower than May on average (1,205 pairs from 172 stations). This is a
descriptive seasonal contrast and is not causal evidence. The target
analysis found that more training stations modestly improve the November
RF score (R² −0.118 at 50% training stations to −0.028 at full available
training), while it remains worse than the mean baseline. Missing
geology/lithology, soil and usable rainfall remain plausible explanatory
gaps, but their effects cannot be measured until real layers pass QA.
Limited sample size and model choice also contribute to uncertainty.

**Decision:** retain CGWB depth as a separate real measured target for
exploratory regression, not as a substitute for the SOI PERENNIAL/DRY
classification. Keep the existing groundwater-potential map explicitly
described as trained on a well-status proxy. Do not change the target
definition to improve scores. Full methods, tables, plots, station audit,
fold-level predictions and reproducible code are in
`STEP26_GROUNDWATER_TARGET_ANALYSIS.md`,
`src/analysis/step26_groundwater_target_analysis.py`, and
`outputs/metrics/step26_*` / `outputs/figures/step26_*`.
