# STEP 26 — GROUNDWATER TARGET AND TEMPORAL ANALYSIS

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Scope:** Groundwater potential mapping only.  
**Analysis status:** completed on the archived Step 23 review copy, 18 October 2026.

## Findings

The CGWB observations support a useful description of seasonal and year-to-year depth variation, but they do **not** support a reliable terrain-based depth regression or an independently validated groundwater-potential map. A temporally more consistent November target reduces some date mixing but does not make RF or Ridge outperform the fold-specific training-mean baseline. The project should keep measured depth regression separate from the SOI PERENNIAL/DRY well-status proxy classification; the latter remains a proxy outcome, not a direct groundwater-potential measurement.

Step 25 did not add a usable rainfall feature. Its CHIRPS draft failed point-coverage QA and is excluded. No new Step 25 covariate was used here.

## Data inspected and quality checks

Primary analysis input: `data/groundwater/Anantapur_CGWB_WaterLevel_long.csv` (SHA-256 `F4E8F16F159481AF7550ED6D6C8F71358AC97BEE3F83B1936CFDAC0F8DAE379E`). Feature input: `data/processed/groundwater_depth_regression_dataset.csv` (SHA-256 `1B42697DBB77AB9A1CD733AA2AFA2A1C3D3314EDB1DB2571C89DCCD0B517138D`). The model table contains 9 existing terrain/hydrology variables for each CGWB station.

The project provenance record says these are CGWB depth-to-water measurements in **metres below ground level (m bgl)**, with larger positive numbers meaning deeper water. The source is a government-sourced re-publication through `craigdsouza/cgwb`, whose provenance says the original data were obtained by email from CGWB and credits Tejasvi Hora. The primary CGWB email/source package was not independently inspected during this analysis.

| Audit item | Directly checked result |
|---|---:|
| Reading rows and stations | 5,755 readings at 201 stations |
| Time span | May 1996–January 2017 |
| Month labels present | January 1,529; May 1,424; August 1,351; November 1,451 |
| Missing depth and coordinate rows | 0 and 0 |
| Duplicate station-date rows | 0 |
| Station code duplicates in feature table | 0 |
| Stations with coordinate changes | 0 |
| Stations inside project boundary | 201/201 |
| Same-coordinate stations | 18 station records in 9 coordinate groups; retained as distinct codes, not silently deduplicated |
| Site types | 122 Bore Wells; 79 Dug Wells |
| Observations per station | minimum 1, median 17, maximum 81; 7 stations have only one reading |
| Survey coverage by year | 19–474 readings/year and 19–129 stations/year |
| Last-reading date by station | 1996–2017; 141/201 station “latest” readings predate 2015 |
| Negative depth | One retained record: W04599, Aug 2004, −0.7 m |

The negative record is preserved in the primary analysis because its value cannot be verified as an error from the available source. A separate sensitivity calculation excludes that one row; it does not change the conclusion. Duplicate coordinates are documented because co-located station codes may not be statistically independent, even though station-date records are unique.

## Seasonal and year-to-year variation

### Summary by survey month

| CGWB month | Seasonal label used for description | Readings | Mean m bgl | Median m bgl | SD m |
|---|---|---:|---:|---:|---:|
| January | Winter | 1,529 | 9.299 | 7.560 | 7.597 |
| May | Pre-monsoon | 1,424 | 11.183 | 9.520 | 7.944 |
| August | Monsoon | 1,351 | 9.690 | 8.220 | 7.158 |
| November | Post-monsoon | 1,451 | 7.859 | 6.660 | 6.613 |

The unpaired month summaries mix station and year composition. To reduce that problem, the analysis also compared observations within the same station and calendar year for 1998–2016. Among 1,205 paired station-year comparisons from 172 stations, November depth averaged 3.247 m shallower than May (median paired difference −2.210 m; interquartile range −5.300 to −0.040 m). For November versus August, the mean paired difference was −1.814 m (1,140 pairs; 173 stations). These are descriptive within-record seasonal differences; they do not establish rainfall effects or other causal relationships.

November station means were compared across 1998–2007 and 2008–2016 for the 43 stations with at least two readings in each period. Rank correlation was 0.832; the late-period mean was 0.230 m deeper on average (median paired difference +0.441 m). This suggests some persistence in station ranking but applies only to that 43-station subset.

Annual station coverage is not constant: it ranges from 19 to 129 stations/year. Some years lack a month in the source. Consequently the annual plot is descriptive and the year-to-year changes cannot be interpreted as a balanced panel trend.

![CGWB depth distribution by survey month](outputs/figures/step26_cgwb_monthly_depth_distribution.png)

![Annual median depth by survey month](outputs/figures/step26_cgwb_annual_season_depth.png)

The data summaries behind these plots are `outputs/metrics/step26_monthly_depth_summary.csv` and `outputs/metrics/step26_year_month_depth_summary.csv`.

## Target definitions kept separate

Five CGWB station-level regression targets were reconstructed directly from the long-format observations:

| Target | Definition | Stations |
|---|---|---:|
| `T_A_latest_reading` | Most recent actual reading per station, with its actual station-specific date | 201 |
| `T_D_all_readings_mean` | Mean over all available seasons and years | 201 |
| `T_B_premonsoon_May_mean_1998_2016` | Mean of May readings during 1998–2016, requiring at least 3 readings | 155 |
| `T_C_postmonsoon_Nov_mean_1998_2016` | Mean of November readings during 1998–2016, requiring at least 3 readings | 160 |
| `T_E_single_date_May_2006` | Actual May 2006 reading | 119 |

`T_C` was a pre-existing declared temporal target in the Step 17 experiment, based on season consistency and coverage rather than model score. It uses comparable post-monsoon months, but stations do not all contribute the same number or exact years of November observations. It is more temporally defined than `T_A` or `T_D`, not a fully balanced station-year panel.

PERENNIAL/DRY remains a separate classification target from SOI well-status records. No CGWB depths were converted into labels for that classifier, and no well-status labels were used as depth observations.

## Regression validation and actual results

### Station-level targets under spatial blocks

Five repeats of 5-fold 20 km spatial-block validation were run using 56 CGWB spatial blocks overall (target-specific cohorts had 51–56 blocks). All observations for a station are represented by one aggregated target row; co-located stations remain in the same 20 km block. RF used 150 trees and `min_samples_leaf=3`; Ridge used standard scaling and alpha 10. A fold-specific training-mean predictor and a location-only RF diagnostic were included. Target definitions and models were fixed before comparing their scores.

| Target | Stations | Mean baseline R² | Terrain RF R² (SD) | Ridge R² (SD) | Location-only RF R² (SD) | RF MAE m | RF RMSE m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Latest reading, mixed dates | 201 | −0.017 | −0.091 (0.014) | −0.079 (0.046) | 0.011 (0.045) | 5.112 | 7.714 |
| All-reading mean, mixed seasons | 201 | −0.016 | −0.020 (0.031) | −0.074 (0.038) | 0.082 (0.036) | 5.296 | 7.251 |
| May mean, 1998–2016 | 155 | −0.011 | −0.071 (0.058) | −0.146 (0.026) | 0.104 (0.013) | 6.414 | 8.894 |
| November mean, 1998–2016 | 160 | −0.016 | −0.028 (0.036) | −0.111 (0.051) | 0.089 (0.026) | 4.738 | 7.171 |
| Single May 2006 | 119 | −0.013 | −0.044 (0.033) | −0.115 (0.028) | 0.123 (0.028) | 6.738 | 9.478 |

For the post-monsoon target, the RF skill versus the fold-specific training mean is −0.012. The model is not better than the simple mean baseline. Location-only R² is positive but modest; this can reflect spatial structure or station geography and does not identify a physical groundwater control or support a district-wide prediction claim.

### Same-station test of temporal target consistency

To avoid a cohort-size confound, `T_A` and `T_C` were compared on the same 160 stations that have at least three November observations, using identical spatial blocks and repeat assignments. The latest and November targets have Spearman correlation 0.777. Latest depth exceeds the November mean by 1.194 m on average (median 0.930 m); 61.9% of latest readings are deeper than that station's November average.

On this matched cohort, terrain RF R² was −0.056 for latest and −0.028 for November. The November result improves modestly, but its mean baseline is −0.016 and RF skill is −0.012. Therefore mixed observation dates likely contribute to target noise, but temporal harmonization does not resolve the negative regression result.

### Repeated measurements with station-held-out validation

The full 5,755-row panel was separately evaluated with 5-fold `GroupKFold` using `WLCODE` as the group. Each station's entire time series stayed in a single fold; no repeated measurement from a test station appeared in training. These metrics are reading-weighted, with station-balanced MAE also reported.

| Model | Readings / stations | Pooled R² | MAE m | RMSE m | Station-balanced MAE m |
|---|---:|---:|---:|---:|---:|
| Training-mean baseline | 5,755 / 201 | −0.005 | 5.185 | 7.458 | 5.625 |
| RF, static terrain/hydrology | 5,755 / 201 | −0.349 | 6.259 | 8.641 | 6.196 |
| RF, static plus month and year | 5,755 / 201 | −0.164 | 5.732 | 8.028 | 5.917 |
| Ridge, static plus month and year | 5,755 / 201 | −0.036 | 5.306 | 7.573 | 5.516 |

Calendar terms improve the RF panel score but do not close the gap to the training-mean baseline. Ridge with calendar terms is much closer to the baseline and slightly better on station-balanced MAE, which indicates model choice matters; neither method provides positive held-out skill. This is station transfer with overlapping years across folds, not future-year forecasting. Station-grouped holdout can still place nearby distinct stations on opposite sides; the 20 km spatial-block scores above address geographic separation for aggregated targets.

### Sample-size sensitivity for the November target

Within the same 5-repeat spatial-block design, random station subsamples of each fold's training set were compared. This is a learning-curve diagnostic, not a claim that random additional stations represent new geographic coverage.

| Training fraction | Mean training stations/fold | RF R² (SD) | Mean-baseline R² (SD) | RF MAE m | Baseline MAE m |
|---:|---:|---:|---:|---:|---:|
| 50% | 64.2 | −0.118 (0.067) | −0.032 (0.026) | 4.926 | 4.596 |
| 75% | 96.4 | −0.066 (0.039) | −0.021 (0.018) | 4.860 | 4.616 |
| 100% | 128.0 | −0.028 (0.036) | −0.016 (0.018) | 4.738 | 4.589 |

More training stations improve RF performance, but it remains worse than the mean baseline at the full available training size. The available sample size is a limitation; this sensitivity does not show that collecting more of the same spatially biased stations alone would make the regression reliable.

## Interpreting the historical negative R²

The earlier Step 13 held-out split recorded RF R² −0.539 on 23 test stations and training-mean R² −0.396. That split has a small test set and target definition different from repeated spatial CV. The later Step 17 spatial validation for the latest-reading target yields RF R² −0.091; the more consistent November target yields RF R² −0.028. These are all negative, so the core conclusion is consistent even though the magnitude depends on split and target definition.

Evidence about candidate explanations:

| Candidate explanation | Step 26 evidence | Judgment |
|---|---|---|
| Missing explanatory variables | Terrain/hydrology RF has negative spatial-block R², while a location-only diagnostic is modestly positive for the November target (0.089). Step 25 confirms no accepted rainfall feature and geology/lithology and soil remain absent. | Missing hydrogeological covariates are plausible and important, but this analysis cannot quantify their causal contribution because the layers are not available. Location-only performance can reflect spatial structure and does not substitute for geology. |
| Inconsistent observation dates | Latest dates span 1996–2017; 141 stations' latest values predate 2015. Same-cohort latest versus November RF R² improves from −0.056 to −0.028. | Date mixing contributes to target inconsistency, but date harmonization alone does not produce useful regression skill. |
| Limited sample size | Only 201 stations overall and 160 in the November cohort; full-sample learning-curve RF remains at R² −0.028. | Sample size limits precision and model development. The modest learning-curve trend does not support accuracy claims or prove more stations alone will suffice. |
| Model limitations | RF static, Ridge, calendar-augmented models, and location-only diagnostic differ. Calendar terms improve RF panel R²; Ridge is closer to the baseline; terrain-only RF remains negative in spatial CV. | Model choice contributes, but no tested physical-feature model reliably beats the mean. Further tuning on this small dataset risks overfitting. |
| Record anomaly | Excluding the single −0.7 m observation changes panel RF R² from −0.349 to −0.354 (static) and from −0.164 to −0.234 (static+calendar); baseline stays about −0.005. | The single anomalous-looking value does not explain the poor result. Primary results retain the source observation. |

No temporal relationship is interpreted causally. No synthetic measurements, imputation or new labels were created. The analysis does not change any groundwater-potential classification target.

## Reproducible outputs

Run from the project root:

```powershell
python src/analysis/step26_groundwater_target_analysis.py
```

Script SHA-256: `04713C5CC74AD3BB38A2E50D4228517FF446CF385C916E896D81EA91C412BEAB`.

New numerical outputs are in `outputs/metrics/`:

- `step26_groundwater_target_audit.json`
- `step26_station_temporal_coverage.csv`
- `step26_monthly_depth_summary.csv`
- `step26_year_month_depth_summary.csv`
- `step26_paired_station_year_season_differences.csv`
- `step26_target_cohort_summary.csv`
- `step26_station_target_spatial_cv_metrics.csv` and `_oof.csv`
- `step26_same_station_cohort_latest_vs_november_cv_metrics.csv`
- `step26_postmonsoon_sample_size_sensitivity.csv`
- `step26_repeated_measurement_station_group_cv_metrics.csv` and `_oof.csv`
- copies of actual Step 17 target metrics: `step26_prior_step17_target_cv_results_copy.csv` and `step26_prior_spatial_cv_comparison.csv`

New plots are in `outputs/figures/step26_*`: monthly distribution, annual month-specific medians, and target/model comparison. `outputs/logs/step26_analysis_stdout.json` stores the run's printed numerical summary.

## Target decision and next research step

Retain CGWB depth as a separate real measured outcome for exploratory regression, with the station-grouped and spatial-block limitations stated above. Do not use it interchangeably with PERENNIAL/DRY, and do not change target definitions to select the best score. For the current groundwater-potential map, retain the explicitly limited well-status proxy interpretation. A credible depth model needs validated geology/lithology, rainfall, soil/aquifer and pumping/abstraction information, plus more independent stations and/or years; those data must pass Step 25 provenance and spatial-temporal QA before any rebuild.
