# Review 3 — Remaining Issues

This register separates must-fix gates for scientific claims from documented limits of the current dataset and implementation. “RED” means the stated claim or use must wait for the required evidence; it does not mean a missing result has been fabricated or that the Step 33 integration is incomplete.

## RED — must fix before the associated scientific claim

| Issue | Why it matters | Required resolution | Affected claims/outputs |
|---|---|---|---|
| No independent groundwater-potential reference data for map validation | The current classification target is PERENNIAL/DRY well status, not a direct measurement of groundwater potential. The CGWB depth series is a different outcome and did not produce useful regression skill with current covariates. | Obtain provenance-verified potential observations independent of the training labels, distributed across the district and relevant potential range; reserve spatially separate validation locations and document measurement date, units, method, coordinates, and exclusions. | Any claim that the Step 22 map is validated, accurate as groundwater potential, or suitable for operational decisions; future final-map performance estimates. |

There are no identified software test failures or unresolved data/target coding defects in the Step 33 audit. The RED item is an evidence gate for scientific validation claims.

## YELLOW — documented research limitations

| Issue | Current evidence | Next useful action |
|---|---|---|
| Very small, clustered DRY class | 25 DRY labels in 6,076 proxy records; only seven 5-km blocks contain DRY labels. This makes PR-AUC, calibration, spatial intervals, and fold comparisons highly variable. | Acquire additional authentic, spatially distributed labels under a documented sampling protocol; do not fabricate or synthetically oversample held-out observations. |
| Proxy target and spatial confounding | PERENNIAL/DRY describes well status. A location-only diagnostic achieved OOF AP 0.9772, showing severe location-target association. | Keep the proxy label explicit; test any later model against independent measurements and geographically separated samples. |
| Missing hydrogeological predictors | No usable rainfall, geology/lithology, soil, LULC, NDVI, or lineament layer entered the accepted feature set. The CHIRPS draft has 423/6,277 NoData point samples and is excluded. | Reacquire and quality-check each real source independently for provenance, CRS, dates, units, coverage, license, and compatibility before versioning a feature table. |
| CGWB provenance and temporal support | 5,755 readings from 201 stations (May 1996–January 2017) are available through a research republication credited as obtained by email from CGWB; the original agency package was not independently inspected. Records carry year/month labels, uneven station coverage, coordinate duplicates, and one retained negative depth. | Obtain or archive the primary CGWB export/email provenance where access allows; preserve the source values and station/date limitations. |
| Poor depth regression | November-target RF and HGB R² are negative and do not beat a mean baseline; current terrain/hydrology covariates omit aquifer, geology, recharge and temporal drivers. | Do not force depth prediction. Reassess only after verified, relevant predictors and adequate station/time coverage become available. |
| Geographic generalization | Performance varies with separation; several large-buffer folds have inadequate DRY support. Cluster holdout is infeasible because no DRY examples remain in training. | Keep folds and infeasible cases visible; revisit only after geographic sampling improves class support. |
| QIEA result is inconclusive | Only two complete optimizer seeds; QIEA vs random AP difference is +0.025 with a wide interval spanning meaningful negative and positive effects; mutation-off matches QIEA. | If scientifically justified, predeclare more full seeds and preserve budget, partitions, objective, and a fixed architecture control. Do not tune after viewing outer-fold results. |
| Calibration is poor | Every model has negative Brier skill relative to prevalence; spatial PR-AUC intervals are broad. | Use independent spatial calibration data only when available; report calibration diagnostics and keep probability labels qualified. |
| Temporal rainfall and forecasting are unsupported | CHIRPS is an annual climatology with zero date-specific matches to CGWB observations; no forecast model was fitted. | Obtain dated rainfall series with station/time alignment before evaluating association or forecasting; use chronological and station-disjoint evaluation. |
| Explanation is not physical causation | Global and within-block importance differ; model families disagree; clustered DRY locations can induce spurious location effects. | Describe model associations and test against independent hydrogeological evidence before physical interpretation. |
| Some spatial partitions are stress diagnostics, not deployable validation | Zero-buffer folds can have close neighbours/patch overlap; larger buffered designs and the cluster holdout expose support failure. | Base future headline claims on feasible predeclared geographic holdouts with adequate positive support. |
| Analysis-environment reproducibility and automated coverage | The existing suite passes 114 tests, but it does not directly execute every Step 24–32 analysis. Step 31 recorded a scikit-learn serialization warning (RF saved with 1.8.0, loaded with 1.9.1); predictions remained finite. | Pin the analysis environment for exact model explanation reproduction and add focused regression checks when these analysis scripts are next maintained. |

## GREEN — checks completed

- Existing Review 2 datasets, models, weights, predictions, rasters, and reports remain in place.
- No new accepted predictor or target change occurred in Steps 24–32; retraining was not scientifically indicated.
- The accepted feature table and proxy labels align exactly with the saved Review 2 OOF prediction cohort.
- The accepted 8-band 90 m EPSG:32643 stack and four final potential-map rasters match in CRS, transform, shape, and resolution.
- Buffered spatial audit outputs, inner-only Step 28 search, station-grouped depth analysis, and the Step 29 final-test exclusion are documented in their step reports and raw files.
- Dataset provenance distinguishes the acquired CGWB-republished depth series from the separate official India-WRIS portal export that was not obtained; the missing-data register reflects both facts.
- Full project test suite: **114 passed**.
