# CGWB GROUNDWATER-DEPTH EXPERIMENT (Step 17 — investigation of the Step 13 negative result)

**Status of the real CGWB depth-to-water observations: preserved, unmodified.** 5,755 readings, 201 stations, `data/groundwater/Anantapur_CGWB_WaterLevel_long.csv`. Nothing was deleted, and the poor Step 13 result (test R² = −0.539) is **not hidden or revised away** — it is reproduced and explained below.

## 1. Data audit (`src/models/cgwb_depth_experiment.py::audit`, full JSON in `outputs/metrics/step17_cgwb_depth_audit.json`)

| Check | Result |
|---|---|
| Rows / stations | 5,755 / 201 |
| Missing depth values | 0 |
| Duplicate (station, quarter) rows | 0 |
| Stations sharing identical coordinates with another station | 18 (9 pairs) |
| Negative depth readings | 1 (retained; a plausible flowing/artesian condition, not an error) |
| Invalid coordinates (outside district lat/lon range) | 0 |
| Date range | May 1996 – Jan 2017 |
| Months surveyed | January, May, August, November (quarterly, not monthly) |
| Stations with all 8 raster features available | 201 / 201 |
| **Stations whose "latest reading" pre-dates 2015** | **141 / 201 (70%)** |
| Stations surveyed per year | 19 (2017, partial) to 129 (2005–2007) — coverage is uneven over time |
| Share of raw depth variance that is *between* stations (spatially real signal) | 71.9% |
| Share that is *within-station over time* (temporal noise/trend) | 28.1% |
| Split-half reliability of station means (odd vs. even years, Spearman) | 0.970 — station identity is highly reproducible across time; the problem is not measurement noise |

## 2. Was the Step 13 "latest reading" target temporally inconsistent? — **Yes, confirmed**

70% of stations' "latest available reading" was taken before 2015, with individual latest dates ranging from 1996 to 2017. The target therefore mixed readings from very different years and, because water tables respond to inter-annual rainfall variation, effectively mixed different hydrological states into one nominal target. This is a genuine data-definition issue, independent of any model.

## 3. Temporally consistent alternative targets tried

| Target | Definition | n stations |
|---|---|---|
| `T_A_latest_reading` | Step 13's original target (kept as-is for comparability) | 201 |
| `T_B_premonsoon_May_mean_1998_2016` | Mean of May readings, 1998–2016, ≥3 readings required | 155 |
| **`T_C_postmonsoon_Nov_mean_1998_2016`** | Mean of November readings, 1998–2016, ≥3 readings required — **pre-declared primary target**, chosen for coverage and hydrological meaning (post-monsoon = year's recharge peak) *before* any CV score was seen | 160 |
| `T_D_all_readings_mean` | Mean of every reading, all seasons/years | 201 |
| `T_E_single_date_May_2006` | A single common calendar date (no cross-time averaging at all) | 119 |

## 4. Results — repeated (5×) spatial-block CV, 5 folds, 20 km blocks (`outputs/metrics/step17_cgwb_depth_cv_results.csv`)

| Target | Model | Pooled R² (mean ± sd) | MAE (m) | RMSE (m) |
|---|---|---|---|---|
| T_A (Step 13 target) | Random Forest | **−0.091 ± 0.014** | 5.11 | 7.71 |
| T_A | train-mean baseline | −0.017 | 4.91 | 7.45 |
| T_C (primary, pre-declared) | Random Forest | **−0.028 ± 0.036** | 4.74 | 7.17 |
| T_C | Ridge | −0.111 | 4.96 | 7.45 |
| T_C | train-mean baseline | −0.016 | 4.59 | 7.13 |
| T_C | RF + well_density (sensitivity) | −0.005 | 4.70 | 7.09 |
| T_D (all readings) | Random Forest | −0.020 | 5.30 | 7.25 |
| T_B (pre-monsoon) | Random Forest | −0.071 | 6.41 | 8.89 |
| T_E (single date) | Random Forest | −0.044 | 6.74 | 9.48 |

**Every terrain-based model, on every temporal target, scores at or below the train-mean baseline** (R² ≤ 0, "skill vs. train mean" ≤ 0 except the well-density sensitivity run at +0.012, within noise). Fixing the temporal-consistency issue (T_C vs. T_A) makes the negative R² slightly less negative (−0.028 vs. −0.091) but does **not** turn it positive. **The poor result reported in Step 13 is confirmed, not an artefact of the "latest reading" target choice.**

## 5. What *does* carry signal — the location-only diagnostic

A Random Forest given **only station coordinates** (no terrain features) scores **R² = +0.089 to +0.123** across every target definition — worse than a good model, but *positive*, unlike every terrain-feature model. This means: depth-to-water has real, learnable spatial structure (consistent with the 71.9% between-station variance share in §1), but the **8 available terrain/hydrology layers do not capture it**. Something spatially patterned and currently missing — most plausibly geology/lithology or rainfall, per the district's hard-rock hydrogeology — is doing the explanatory work that location alone is crudely standing in for.

## 6. Cause investigation, per the required checklist

| Candidate cause | Investigated | Verdict |
|---|---|---|
| Temporal mismatch in target | §2–4 (5 target definitions tried) | Confirmed as a real issue, but not the dominant cause — best fix only closes part of the gap |
| Insufficient features | Geology, rainfall, soil are absent (Step 15); location-only model outperforms terrain-only model | **Most likely dominant cause** |
| Small sample size (201, ~155–201 depending on target) | Repeated 5× CV used to average out fold-selection noise; sd of R² across repeats is 0.01–0.05, smaller than the gap to zero | Contributes to instability but is not why the mean is negative |
| Spatial variation | 71.9% between-station variance (§1); location-only model positive | Confirms real spatial signal exists — reinforces the missing-feature explanation |
| Target variability | Skew 2.5–3.6 depending on target; heavy-tailed (max 63–71 m vs. median ~7 m) | A contributing factor to error magnitude (MAE/RMSE), not to R² sign — the train-mean baseline sees the same skew |
| Model limitations | Ridge (linear) and RF (nonlinear) both fail similarly; log1p-transforming the target does not help (§4 rows not shown for brevity, all comparably negative) | Not a model-family issue — different model classes fail the same way |

## 7. Sensitivity check: adding well density

Adding `well_density_per_km2` (computed from an **independent** point network — Survey-of-India wells, not the CGWB stations) to target T_C gives R² = −0.005 ± 0.039 — still not positive, and not a meaningful improvement over −0.028. This is reported as a labelled sensitivity run only; **well density is not used in the primary depth model or in any groundwater-potential CNN.**

## 8. Honest conclusion

The negative R² is a genuine, reproduced finding, not fixed by correcting the temporal-consistency issue. The most defensible interpretation, supported by the location-only diagnostic, is that **terrain/hydrology alone is insufficient to explain real groundwater-depth variation in Anantapur** — geology, rainfall, and/or a longer, temporally-aligned monitoring record are needed, none of which exist in this project (Step 15). This is reported as a scientific limitation, not corrected by re-selecting a target definition to make the number look better; **T_C was pre-declared before its CV score was computed**, precisely to avoid that failure mode.
