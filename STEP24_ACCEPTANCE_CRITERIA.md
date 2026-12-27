# STEP 24 — ACCEPTANCE CRITERIA

These gates define when the proposed research extensions can support their stated claims. Passing a software check does not establish scientific validity; passing an experiment-specific gate does not automatically validate the final map.

## Project integrity and baseline

- Treat the supplied ZIP as an archived Step 23 checkpoint until a newer working checkout is identified. Never copy over newer user work.
- Preserve the original archive. Record hashes for the baseline dataset, feature stacks, models, metrics and maps before any planned modification.
- Baseline values must be read from saved result artifacts and retain their target, split, threshold, positive-class and fold definitions. Do not merge Step 13 one-split depth scores with later repeated spatial-CV values.
- No full experiment rerun is justified solely to make a report current. Rerun only where reproducibility or a new qualified input requires it.

## Data and target integrity

- Every new layer has an attributable source, source date/period, retrieval date, license/access terms, units, spatial reference, native resolution and processing history.
- Verify coverage of Anantapur, nodata/missingness, spatial alignment, plausible values and temporal correspondence before building features. Keep original downloads immutable and checksum them.
- Never invent observations or fill missing environmental layers with synthetic values. Synthetic tests, if any, must remain clearly isolated from scientific results.
- Preserve separate target semantics: well-status proxy classification versus measured CGWB depth regression. Do not label proxy predictions as measured potential, yield, depth or aquifer capacity.
- Never duplicate/oversample DRY observations into evaluation folds; no well or station may cross a train/test boundary. All time records for a station stay together.

## Step-specific gates

### Step 25 — Real data acquisition and qualification

Pass only when at least one genuine rainfall or geology/lithology dataset is obtained, provenance/license are documented, it covers the study area and target-relevant period, and its CRS/units/nodata/alignment pass recorded QA. If unavailable, record the attempt, keep the layer absent and do not claim Step 25 integration success.

### Step 26 — CGWB depth regression

Predeclare T_C target, folds, model families and primary metric before scoring. Keep station groups intact under repeated spatial blocking. Compare the existing-feature baseline, added-feature variants, train-mean baseline and location-only diagnostic. Claim predictive improvement only if skill versus train mean is positive, the paired repeated-fold uncertainty supports that result, and MAE/RMSE improve consistently. Otherwise report the negative or inconclusive result. No random row split may serve as primary validation.

### Step 27 — Proxy classification and spatial support

Document spatial fold feasibility and class counts before training. Preserve the 25 observed DRY cases exactly once per applicable held-out evaluation. Report coordinate-only and environment-only diagnostics. Make no district-wide generalization claim unless independent DRY clusters or independent regional labels support it. If no usable cluster holdout can retain both classes, mark the generalization test infeasible rather than relaxing the split after seeing scores.

### Step 28 — Waterbody dependence

Use identical locked outer folds for full and ablated models; all preprocessing stays inside training folds. Report paired fold/region differences and intervals. Treat the result as predictive sensitivity, not causation. Investigate feature provenance, temporal match and possible spatial proxies before changing the model.

### Step 29 — QIEA and random-search comparison

Pair optimizer seeds within each outer fold and use the same dataset, objective, nested validation folds, unique evaluation budget and final training protocol. Predeclare held-out PR-AUC as primary. Save every seed/configuration, failed run and actual evaluation count. Claim a robust QIEA benefit only if paired held-out PR-AUC differences show a predeclared practically meaningful improvement with uncertainty excluding no benefit. Otherwise report no evidence of improvement. QIEA remains a classical algorithm; no hardware, speedup or quantum-advantage claim is permitted.

### Step 30 — Uncertainty calibration

Keep calibration data separate from final spatial evaluation. Report spatially grouped Brier/log-loss and calibration diagnostics for classification; for depth intervals report empirical coverage and width. Evaluate bin sensitivity and class counts. Call predictions calibrated only if the untouched evaluation supports calibration and uncertainty is useful; otherwise label uncertainty as descriptive/un-calibrated. Do not infer pixel-level calibration from well-level ensemble spread.

### Step 31 — Independent map validation

Validation observations must be genuinely independent of training, tuning, feature selection, calibration and map selection, with source, date, location, and measurement method documented. Predeclare pixel extraction/ranking and comparison protocol. Report geographic coverage, support/extrapolation, spatial uncertainty intervals and limitations. Without adequate independent outcomes, the map remains an unvalidated model-derived potential ranking; do not call it validated or ground truth.

## Stop conditions

Stop or defer the dependent experiment if the required real data cannot be obtained or qualified; the target period cannot be aligned; there are no viable spatial folds with class support; the validation set has leaked into model selection; or independent observations are unavailable. Record the limitation and preserve the last valid baseline. No acceptance gate authorizes fabricating data or widening the project to groundwater vulnerability.
