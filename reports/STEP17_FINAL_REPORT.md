# STEP 17 FINAL REPORT — CNN Development and Validation for Groundwater Potential Mapping

**Scope of this report: CNN only.** No quantum-inspired component is used, trained, or referenced anywhere in this report or in the script that produced it (`src/models/step17_cnn_final.py`). Quantum-inspired optimization (QIEA) was implemented and evaluated in an earlier pass of this project and is treated as out of scope here — it belongs to Step 18, per this session's instructions.

## Objective

Train and validate a Convolutional Neural Network (CNN) for spatial groundwater-status/potential-related modelling of Anantapur District, using the leakage-safe 8-band raster stack, and report honest, once-only test-set performance.

## Input features (exactly 8, verified)

| # | Feature | Source |
|---|---|---|
| 1 | Elevation | SRTM 90 m DEM |
| 2 | Slope | DEM-derived |
| 3 | Aspect | DEM-derived (circular; see Data preparation) |
| 4 | Profile curvature | DEM-derived |
| 5 | TWI | DEM-derived |
| 6 | Drainage density | DEM-derived stream network |
| 7 | Distance to drainage | DEM-derived stream network |
| 8 | Distance to waterbody | India-WRIS waterbody polygons |

**File:** `gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif`. Verified this session: exactly 8 bands, EPSG:32643, 90 m resolution, 2064×1909, NoData = −9999, no missing/NaN/Inf values inside the valid mask, band order matches the table above (`tests/test_step17_cnn_final.py::test_8band_input_exactly_8_no_well_density`, `test_raster_alignment_crs_res_extent`, `test_no_missing_invalid_feature_values`). **`well_density_per_km2` is not a band in this stack and is not used anywhere in this CNN** — confirmed by three separate tests.

## Data preparation

- **Patch size:** 9×9 pixels (810 m × 810 m at 90 m resolution) — the size already established as the project's working CNN patch size.
- **Stride:** not applicable for training (patches are extracted individually, centred on each labelled well's pixel); for the full-district prediction map, every valid pixel gets its own centred patch (stride = 1 pixel).
- **Channel encoding:** aspect is a circular quantity (0°/360° are the same direction), so it is decomposed into `sin`/`cos` before scaling — 8 raster bands become 9 numeric model channels. This is a lossless, deterministic transform of the same 8-band data, not an extra feature. Ablation testing earlier in this project confirmed the model fails (predicts nothing but the majority class) if aspect is instead fed as raw linear degrees.
- **Normalization/feature scaling:** a robust (median/IQR) per-channel scaler, fit on the **training set only**, then applied to validation, test, and the full raster. NoData/off-raster pixels become 0 after scaling (the median in standardized space).
- **Target assignment:** each well's patch is labelled with that well's `target_value` (0 = PERENNIAL, 1 = DRY), taken from `data/processed/final_groundwater_features_v2.csv`.
- **NoData handling:** wells whose patch touches any NoData pixel are still usable (NoData → 0 after scaling), but wells with NoData at their own centre pixel are excluded upstream (none occur in this dataset — see `STEP16_FINAL_FEATURE_DATASET_REPORT.md`).
- **Random seed:** 42, fixed throughout (weight initialization, data shuffling, TensorFlow global seed via `set_seeds()`).

## Target

`target_well_status` — PERENNIAL/DRY, a **groundwater-status proxy**, not a direct groundwater-potential measurement. It is a Survey-of-India well-status field record, not a quantitative depth or yield value, and reflects the well's condition at the time it was surveyed. This CNN predicts that proxy; it does not predict a calibrated potential score. Full derivation and caveats: `reports/TARGET_DEFINITION.md`. **No DRY wells were invented, duplicated, or removed** — the CNN trains and is evaluated on exactly the 25 real DRY wells that exist in the project.

## Class imbalance

6,051 PERENNIAL vs. **25 DRY** (≈242:1). Handled by **class weighting only** (`sample_weight`, DRY weighted ×50 relative to PERENNIAL, derived from the training-fold ratio, capped at 50) — no oversampling, no synthetic minority examples, no duplication of real DRY wells. Evaluation uses balanced accuracy, macro-F1, DRY-class precision/recall/F1, ROC-AUC, and PR-AUC rather than plain accuracy (which is 98.2% here and uninformative given the imbalance — see Results).

## CNN architecture

A compact 2D CNN (`build_cnn` in `src/models/step17_common.py`), matching the architecture already established earlier in this project:

```
Input(9, 9, 9)                # 9x9 patch, 9 channels (8 layers, aspect -> sin/cos)
Conv2D(16, 3x3, relu)
Conv2D(32, 3x3, relu)
Flatten
Dense(32, relu)
Dropout(0.3)
Dense(1, sigmoid)             # P(DRY)
```

Optimizer: Adam, learning rate 1e-3. Loss: binary cross-entropy, sample-weighted by class.

## Training

- **Split (spatially aware, buffered — see Validation below):** Train n=3,228 (16 DRY), Validation n=705 (2 DRY), Test n=1,214 (4 DRY).
- **Epochs:** up to 100, with early stopping on validation loss (patience 10, best weights restored). Training stopped at **epoch 13**.
- **Batch size:** 128.
- **Class weights applied:** PERENNIAL = 1.0, DRY = 50.0.
- Model saved to `models/cnn/cnn_groundwater_potential_final.keras`; fitted scaler saved to `models/cnn/cnn_final_patch_scaler.joblib`.

## Validation (train/validation/test methodology)

A single, spatially-aware, buffered split, reusing the project's established spatial-CV machinery (`src/validation/spatial_cv.py`) rather than a naive random split:

1. **Test** = fold 0 of the project's 5-fold spatial-block CV (5 km blocks, 2 km buffer applied against training data) — a geographically coherent, buffered hold-out, touched exactly once, only after training and model selection were finished.
2. **Validation** = a further block-wise ~20% carve-out of fold 0's *training* pool (whole spatial blocks, not random rows), used only for early stopping — never used to fit weights, never used to compute the reported test metrics.
3. **Train** = everything remaining.

No block appears in more than one of the three sets (verified: `tests/test_step17_cnn_final.py::test_train_val_test_split_disjoint_and_test_never_used_for_fitting`). The test set was **not** re-drawn, filtered, or adjusted after seeing results.

**Honest caveat:** this single split has only 4 DRY wells in test and 2 in validation — thinner than the pooled 5-fold cross-validation used elsewhere in this project (`reports/STEP17_MODEL_COMPARISON.md`, which pools all 25 DRY wells across folds and is the more statistically defensible summary of CNN performance). This report's numbers are the once-only, literal train/validation/test result requested for Step 17; they should be read alongside, not instead of, the pooled CV table.

## Results (measured once on the held-out test set — not manipulated to improve the score)

| Metric | Value |
|---|---|
| Accuracy (uninformative here, reported for completeness) | 0.982 |
| **Balanced accuracy** | **0.617** |
| Macro-F1 | 0.537 |
| DRY precision | 0.050 |
| DRY recall | 0.250 |
| DRY F1 | 0.083 |
| ROC-AUC | 0.844 |
| PR-AUC (DRY) | 0.022 |

**Confusion matrix** (test set, n=1,214, 4 DRY):

| | Predicted PERENNIAL | Predicted DRY |
|---|---|---|
| **Actual PERENNIAL** | 1,191 | 19 |
| **Actual DRY** | 3 | 1 |

The model correctly flagged **1 of 4** held-out DRY wells, at the cost of 19 false alarms among 1,210 PERENNIAL wells. This is a **poor result on this particular split**, reported as measured — it is not adjusted, and the threshold (0.5) was fixed in advance, not tuned on the test set. With only 4 DRY wells in this split, a single well moving from correct to incorrect swings recall by 25 percentage points; this result should be read as noisy, not as a precise performance estimate (compare the pooled 5-fold CNN result in `reports/STEP17_MODEL_COMPARISON.md`: DRY recall 0.56 pooled across all 25 DRY wells and 5 different test folds, a more stable estimate than this single 4-well test).

## Map

`outputs/maps/Anantapur_CNN_Groundwater_Status.tif` — full-district CNN prediction (P(DRY) score, 0–1, EPSG:32643, 90 m, 2,347,844 valid pixels, verified range [0.0000, 0.9994]). Visualization: `outputs/maps/Anantapur_CNN_Groundwater_Status.png`. This map is generated by the single train/validation/test model above (not an ensemble, not the multi-model "final" map from the earlier broader Step 17 pass — that map used a DNN selected by a different, pre-declared cross-model rule; see `reports/STEP17_MODEL_COMPARISON.md` if comparing).

## Limitations

1. **Only 25 DRY wells exist project-wide**, and this split places just 4 in test and 2 in validation — any metric here has very wide, sample-size-driven uncertainty (a single well changes recall by 25 points).
2. **All 25 DRY wells are spatially clustered** (~19×9 km region); this split's test blocks sit near that cluster, so this result measures generalisation to nearby wells, not to an independently different region.
3. **PERENNIAL/DRY is a status proxy**, not a direct groundwater-potential measurement (see `reports/TARGET_DEFINITION.md`).
4. **Only 8 terrain/hydrology features are available** — rainfall, soil, geology/lithology, LULC, NDVI, and lineaments were never obtained (`MISSING_DATA.md`); geology and rainfall are plausibly the more important real controls in this hard-rock setting.
5. **This single-split result is noisier than the project's pooled 5-fold CV result** for the same CNN architecture (DRY recall 0.25 here vs. 0.56 pooled) — both are reported; neither should be read in isolation as "the" CNN performance.
6. The 0.5 decision threshold was not tuned; a different threshold would trade precision against recall but was fixed in advance to avoid test-set tuning.
7. No quantum-inspired component is part of this CNN or this report (by design, per Step 17's scope in this session).
