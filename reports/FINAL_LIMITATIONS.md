# FINAL SCIENTIFIC LIMITATIONS (Step 17)

Stated plainly, in the order requested. None of these are hidden elsewhere; each links to the report where it is derived in full.

## 1. Missing datasets

Rainfall, soil, geology/lithology, LULC, NDVI, and lineaments were never obtained. All six require either a blocked government portal, cloud object storage outside this sandbox's network allowlist, or (lineaments) a possibly login-gated national portal. No synthetic substitute was created for any of them; the groundwater-potential CNN and both baselines use terrain/hydrology features only. See `MISSING_DATA.md`, `STEP15_FINAL_GIS_INTEGRATION_REPORT.md`.

## 2. PERENNIAL/DRY proxy limitation

The classification target is a well-status field record (PERENNIAL/DRY), not a measured groundwater-potential value. It reflects a well's condition at survey time and says nothing about aquifer type, storage, or recharge rate. See `reports/TARGET_DEFINITION.md`.

## 3. Only 25 DRY observations

All quantitative classification results rest on 25 positive examples project-wide. Every reported metric's 95% CI is wide, and every model's CI overlaps every other model's — no confident ranking among Random Forest, DNN, CNN, and QI-CNN is possible at this sample size. See `reports/STEP17_MODEL_COMPARISON.md`.

## 4. DRY wells are spatially clustered, not scattered

All 25 DRY wells sit inside one ~19×9 km region (0.53% of the district). A location-only model (coordinates only, no terrain) achieves ROC-AUC 1.000 and PR-AUC 0.977 — far better than any terrain-based model — which shows the classification task is largely a regional-location problem as labelled, not evidence that any model has learned generalisable groundwater physics. The spatial cross-validation used here necessarily tests generalisation *within/around* this cluster, not across the district, because holding the whole cluster out would leave zero DRY training examples. See `reports/DATA_QUALITY_REPORT.md`, `reports/SPATIAL_VALIDATION_AUDIT.md`.

## 5. CGWB temporal inconsistency

70% of the 201 CGWB stations' "latest available reading" (the Step 13 target definition) pre-dates 2015, with individual latest dates ranging from 1996 to 2017 — the target mixes different hydrological eras across stations. A temporally consistent alternative (post-monsoon November mean, 1998–2016) was built and evaluated; it narrows but does not close the gap to a usable model. See `reports/CGWB_DEPTH_EXPERIMENT.md`.

## 6. CGWB regression performance limitation

Every terrain-based regression model, on every one of 5 target definitions tried, scores R² ≤ 0 (Step 13's original result, R² = −0.539, is reproduced, not hidden or revised away). A location-only diagnostic scores positive R² on the same stations, indicating the 8 available terrain layers do not capture real, existing spatial structure in groundwater depth — most plausibly because geology and rainfall (both absent, §1) are the layers that would explain it. See `reports/CGWB_DEPTH_EXPERIMENT.md`.

## 7. Spatial resolution limitations

All rasters are 90 m (SRTM native resolution). Profile curvature is nearly zero at this resolution across most of the district; drainage density and the drainage network itself are DEM-derived proxies, not surveyed hydrography. Fine-scale features relevant to individual wells (local fracture zones, small-scale lithological contacts) cannot be resolved at 90 m. See `STEP16_FINAL_FEATURE_DATASET_REPORT.md`.

## 8. Data-source limitations

- The drainage network is derived from the DEM, not from a surveyed stream layer.
- `dist_to_waterbody_m` dominates every model's signal (RF impurity importance 0.46 of ~1.0 total; ablating it collapses every model to predicting the majority class only) — a single feature carrying most of the classification signal is a fragile basis for a "potential" model, however physically plausible the mechanism (tanks as recharge sources) is.
- 9 pairs of distinct CGWB stations share identical recorded coordinates (kept, flagged to share CV folds).
- The waterbody, wells, and CGWB datasets were collected at different times by different agencies; no attempt was made to align their reference dates.

## 9. Model limitations

- **Random Forest:** essentially never flags DRY at the default threshold (recall 0.04) — its class-weighting scheme does not overcome a 242:1 imbalance well on its own.
- **DNN:** highest ROC-AUC variance across folds (CI 0.590–0.978); more false positives than RF, fewer than the CNNs.
- **CNN (fixed config) and QI-CNN:** highest DRY recall (0.56–0.60) but with more false positives (up to 168/6,051 PERENNIAL wells misflagged in the QI-CNN case); no clear winner between the fixed-config CNN and the QIEA-optimised one on pooled outer-fold PR-AUC (QI-CNN is actually lower: 0.076 vs. 0.106).
- **QIEA vs. random search:** QIEA found better inner-CV-scoring configurations than a budget-matched random search in 4 of 5 folds, but this did **not** translate into better pooled outer-fold performance (QI-CNN's pooled PR-AUC is the lowest of the four candidate model families). The most likely explanation is that with 25 DRY wells the inner-fold optimisation signal is too noisy for a better in-sample search to reliably generalise. Reported as a genuine negative/mixed finding for the quantum-inspired optimiser at this sample size.
- **Final map's uncertainty layer:** for the selected model (DNN), the shipped uncertainty raster is derived from a single trained model, not a multi-seed ensemble (a compute-time constraint in this sandboxed re-run, documented in `outputs/metrics/step17_final_map_info.json`). The CV-based bootstrap CIs in `reports/STEP17_MODEL_COMPARISON.md` are the more defensible uncertainty statement for this project.

## 10. Generalization limitations

- No model in this project has been tested against wells or stations outside Anantapur District; nothing here supports extrapolation to other districts or hydrogeological settings.
- Because of §4, even generalisation *within* Anantapur to a genuinely different, DRY-well-free sub-region has not been tested and cannot be, given the available labels.
- The final groundwater-potential map's five classes are **relative** (equal-area quintiles of the model's own score distribution across the district), not absolute categories calibrated against independent field verification — a "Very Low" pixel is low only relative to the rest of Anantapur under this model, not validated against, e.g., measured well yields at that location.
- All quantitative results reflect this project's specific, narrow feature set (8 terrain/hydrology layers derived at 90 m); adding the six missing layers (§1) would very likely change model rankings, feature importances, and the map itself.
