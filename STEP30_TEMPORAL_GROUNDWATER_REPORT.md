# STEP 30 — Temporal groundwater-level analysis

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Outcome analyzed:** CGWB depth-to-water observations only; the PERENNIAL/DRY well-status proxy remains a separate classification target.  
**Status:** Completed descriptive, seasonal, trend, spatial-dependence, data-quality and forecast-feasibility analyses. No forecasting model was fitted.

## Summary

The authentic CGWB time series contains 5,755 observed readings from 201 monitoring stations, from May 1996 through January 2017. The source stores four month/year labels (January, May, August and November), not exact sampling dates. Depth is reported in metres below ground level (m bgl): a larger positive value means a deeper water table.

Observed depths differ clearly by survey month. Within the same station and year, May depths were on average 3.247 m greater than November depths across 1,205 pairs; thus November readings generally show a shallower water table. This is a descriptive seasonal association and does not establish that rainfall caused the change.

Regional annual medians show no statistically significant trend after adjustment across the four survey months. November has the largest positive estimated slope (+0.109 m/year), but its nominal 95% Sen-slope interval includes zero and its adjusted trend p-value is 0.340. Coverage changes greatly over time, so these annual medians are not a balanced station panel. Station-level trend tests are also exploratory: only 58–59 station records per month meet the eight-year eligibility threshold, serial dependence is flagged for some series, and spatially neighboring stations are not independent.

The available CGWB observations and station geography can support a small, explicitly exploratory future-only forecasting pilot with station-location groups held apart: a data-availability maximum-flow check shows that quotas of 100 training, 30 validation and 40 test coordinate groups are feasible using year coverage alone. The forecast has not been run in Step 30. The design is recorded in **outputs/configs/step30_forecasting_experiment_design.json**; it predicts CGWB depth at held-out locations, not groundwater potential. The available rainfall raster is an annual climatology rather than time-matched rainfall, and no pumping or changing aquifer covariates are available.

## Source and quality audit

### Provenance

The analysis reads **data/groundwater/Anantapur_CGWB_WaterLevel_long.csv** directly. Its SHA-256 is **f4e8f16f159481af7550ed6d6c8f71358ac97bee3f83b1936cfdac0f8dae379e**. The project provenance record identifies the source as a CGWB dataset re-published by **craigdsouza/cgwb**; that repository says the records were obtained from CGWB by email and credits Tejasvi Hora. The original agency email or portal package was not independently inspected, so the provenance remains one step removed from CGWB.

Station coordinates are stored as latitude/longitude and were interpreted as EPSG:4326. All 201 stations fall within the project's Anantapur boundary. There are no within-station coordinate changes. Eighteen station IDs share coordinates in nine groups; the station records are retained, while coordinate groups are used for analyses that should not treat co-located IDs as independent locations.

### Direct checks

| Check | Observed result |
|---|---:|
| Readings / unique station IDs | 5,755 / 201 |
| Observation label range | May 1996–January 2017 |
| January / May / August / November rows | 1,529 / 1,424 / 1,351 / 1,451 |
| Missing raw fields, including coordinates and depth | 0 |
| Unparseable month/year labels | 0 |
| Duplicate complete rows | 0 |
| Duplicate station-month rows | 0 |
| Stations with changed coordinates | 0 |
| Station IDs inside district boundary | 201/201 |
| Site type | 122 bore wells; 79 dug wells |
| Readings per station, min / median / max | 1 / 17 / 81 |
| Distinct observed years per station, min / median / max | 1 / 6 / 21 |
| Stations with only one reading | 7 |
| Negative depth retained | W04599, August 2004, −0.7 m |

The negative observation is preserved because the available source does not establish that it is an error. The long table contains observed readings only: an absent station/month/year may mean no survey, a station not yet monitored, or a discontinued station. It is not possible to distinguish these cases or impute a missing measurement from this file. Source “quarter” labels provide month and year, not exact dates or a separate season field. The report uses January/winter, May/pre-monsoon, August/monsoon and November/post-monsoon as descriptive labels for those source months.

Station coverage is uneven. Across the included annual series, the number of reporting stations ranges from 19–123 in January, 33–119 in May, 34–120 in August and 34–119 in November. Median years observed per station are five for January and four for each other month. Only 18 January, 13 May, 18 August and 19 November station IDs appear in every included year, confirming that regional annual medians change station composition.

The script also verified that the 201 IDs in the stored station-summary CSV match the long table and that each stored latest depth matches the latest source observation.

## Descriptive and seasonal results

### Depth distribution by survey month

| Survey month | Readings | Stations | Mean (m bgl) | Median (m bgl) | SD (m) |
|---|---:|---:|---:|---:|---:|
| January | 1,529 | 197 | 9.299 | 7.560 | 7.597 |
| May | 1,424 | 190 | 11.183 | 9.520 | 7.944 |
| August | 1,351 | 189 | 9.690 | 8.220 | 7.158 |
| November | 1,451 | 192 | 7.859 | 6.660 | 6.613 |

These unpaired distributions have different station and year composition. The main seasonal comparison therefore pairs records at the same station and calendar year (1998–2016), then averages repeated pairs within station and coordinates before location-level inference. Difference direction is earlier month minus later month.

| Paired comparison | Station-year pairs | Stations | Mean paired difference (m) | Median paired difference (m) | Coordinate-group median (95% bootstrap CI, m) | Wilcoxon BH q |
|---|---:|---:|---:|---:|---:|---:|
| May − November | 1,205 | 172 | +3.247 | +2.210 | +3.198 (+2.838, +3.593) | 1.54e−28 |
| August − November | 1,140 | 173 | +1.814 | +1.075 | +1.545 (+1.313, +1.705) | 3.25e−26 |
| January − May | 1,138 | 170 | −1.602 | −1.425 | −1.385 (−1.642, −0.927) | 9.59e−7 |

The Wilcoxon tests operate on coordinate-group averages after station averaging; the confidence intervals use 4,000 bootstrap resamples of coordinate groups. The three Wilcoxon p-values are adjusted together by Benjamini–Hochberg. The Friedman repeated-season comparison uses 999 station-years with all four readings, representing 162 station IDs and 158 coordinate groups; the statistic is 189.22 (p = 8.98e−41). These tests describe recurring month differences in the sampled records. They do not identify rainfall, pumping or another cause.

![CGWB depth distributions by survey month](STEP30_TEMPORAL_GROUNDWATER_FIGURES/step30_monthly_depth_distributions.png)

![Annual month-specific medians with changing station composition](STEP30_TEMPORAL_GROUNDWATER_FIGURES/step30_annual_month_medians.png)

![Annual station coverage by survey month](STEP30_TEMPORAL_GROUNDWATER_FIGURES/step30_annual_station_coverage.png)

## Annual and station-level trends

Annual regional trends use the median of observed station readings for each survey month and year, retaining years with at least 20 stations. This threshold is fixed before testing. Trend estimates use 1996–2016 where available, Kendall tau-b (the Mann–Kendall rank statistic) with an asymptotic two-sided p-value, and Theil–Sen slope per calendar year with a nominal 95% slope interval. Regional trend p-values are adjusted across the four survey-month series. The intervals and p-values do not correct for serial dependence; the adjacent-year correlation is a diagnostic only.

| Month | Years | Median stations/year (range) | Kendall tau | MK p | Sen slope (m/year) | Nominal 95% slope CI | BH q across months | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| January | 20 | 69 (32–123) | 0.116 | 0.475 | +0.070 | (−0.104, +0.264) | 0.566 | No lag-1 flag |
| May | 21 | 63 (33–119) | 0.091 | 0.566 | +0.041 | (−0.113, +0.205) | 0.566 | No lag-1 flag |
| August | 19 | 64 (34–120) | 0.111 | 0.506 | +0.045 | (−0.132, +0.246) | 0.566 | Adjacent-year diagnostic flagged (rho 0.489; unadjusted p 0.046) |
| November | 21 | 65 (34–119) | 0.272 | 0.085 | +0.109 | (−0.020, +0.269) | 0.340 | No lag-1 flag |

No regional seasonal trend is significant after the four-series adjustment; every nominal slope interval includes zero. November's positive slope is a possible deepening tendency in this unbalanced sample, not evidence of a district-wide trend. Changing coverage, the small all-years station intersection, serial dependence and spatial correlation limit interpretation.

Separate station-season trend rows are included in **STEP30_TREND_RESULTS.csv**. A station/month series is eligible only with at least eight distinct calendar years spanning at least seven years; tests use calendar-year spacing despite intervening gaps. The number eligible is 59 in January, 58 in May, 58 in August and 58 in November. Within-month Benjamini–Hochberg adjustment yields q < 0.05 at 2, 7, 9 and 6 station records respectively. The adjacent-year check flags 5, 11, 7 and 10 eligible series respectively; its station-level p-values are unadjusted diagnostics. These per-station findings are exploratory, not independent district-wide confirmations.

![Station-level Sen slopes by survey month](STEP30_TEMPORAL_GROUNDWATER_FIGURES/step30_station_sen_slopes.png)

## Spatial variation and rainfall matching

Spatial summaries aggregate station IDs at identical coordinates, project locations to EPSG:32643, and use a symmetric union 8-nearest-neighbour graph. Two-sided permutation pseudo-p-values use 1,999 permutations; Benjamini–Hochberg adjustment covers the three spatial summaries.

| Measure | Coordinate groups | Moran I | Permutation p | BH q |
|---|---:|---:|---:|---:|
| All-season station mean depth | 192 | 0.115 | 0.0015 | 0.003 |
| November station mean depth | 186 | 0.112 | 0.0020 | 0.003 |
| November station Sen slope | 58 | −0.038 | 0.7145 | 0.7145 |

Observed depth levels are spatially clustered under this neighbourhood definition, while the eligible November slopes do not show evidence of spatial clustering. Moran inference remains exploratory: station density is uneven, the neighbourhood graph is a modeling choice, and the slope sample is small. These are station summaries, not an independent validation of the existing groundwater-potential map.

The available CHIRPS layer is one 1998–2016 mean-annual-rainfall climatology raster (EPSG:32643, 90 m aligned). Direct sampling returns valid raster values at 199/201 CGWB station coordinates, but it cannot be matched to individual observation dates: the number of date-specific station-year-month rainfall records available is zero. The Step 25 draft feature table also has 423 rainfall-NoData rows out of 6,277 and is not accepted as a model input. No rainfall–depth correlation, lag analysis or causal rainfall claim was made.

![Spatial distribution of November depth summaries and station trends](STEP30_TEMPORAL_GROUNDWATER_FIGURES/step30_spatial_variation.png)

## Forecast feasibility and separately gated experiment

Step 30 fits no forecasting model and reports no forecast metrics. The source can support only a small exploratory pilot, not a well-powered district-wide forecast: observations are irregular, covariates do not vary with time, and only 40 independent coordinate groups would be held out. A data-availability-only maximum-flow audit confirms that the following disjoint coordinate-group quotas are feasible:

| Cohort | Allowed years | Minimum observed rows per coordinate group | Candidate groups | Proposed groups |
|---|---|---:|---:|---:|
| Training | 1996–2008 | 4 | 166 | 100 |
| Validation | 2009–2012 | 2 | 117 | 30 |
| Test | 2013–2016 | 2 | 62 | 40 |

This feasibility audit uses only group identity, year and row counts; it does not inspect depth values or model scores and does not select the final partition. The saved design requires a deterministic, target-blind allocation frozen before fitting, with co-located station IDs kept together. Train/tune on the early training cohort, validate on the later validation cohort, then refit using training plus validation cohort observations through 2012 and evaluate once on disjoint test locations for 2013–2016. No test observations may influence feature selection, model selection or preprocessing.

The planned target is future CGWB depth at held-out locations, not groundwater potential. Reuse the nine static Step 26 terrain/hydrology predictors, add only survey-month and calendar terms, and compare a training global-mean baseline, a training month-specific climatology, a linear year-plus-season baseline, Step 26 Ridge and Step 26 Random Forest. Report MAE, RMSE and R² when defined, by quarter and overall; calculate paired performance uncertainty by resampling coordinate groups. No station-history persistence baseline is appropriate because test locations have no training history. No causal effect is estimated.

The pilot remains exploratory because the test contains only 40 location groups, survey counts are sparse, and rainfall, pumping and changing aquifer conditions are not available as date-matched predictors. Its results must not be presented as independent groundwater-potential map validation or generalization beyond Anantapur. The detailed design, feasibility counts, splits, metrics and limitations are in **outputs/configs/step30_forecasting_experiment_design.json**. The model experiment is a next-step decision, not part of the Step 30 run.

## Reproducibility and output files

Run from the project root with Python:

    python src/analysis/step30_temporal_groundwater_analysis.py

The analysis records the input hash, software versions, fixed random seed, bootstrap count and permutation count in **outputs/metrics/step30_temporal_groundwater_audit.json**. It preserves the source observations and all earlier model, map and prediction outputs. It does not retrain the Step 17–29 classification models or change the target methodology.

Primary deliverables:

- **STEP30_STATION_STATISTICS.csv** — one row per station with coordinates, site type, observation coverage, summary depths and month-specific statistics.
- **STEP30_TREND_RESULTS.csv** — four regional seasonal-median trend rows and station-season trend rows, including ineligible series, uncertainty and diagnostic fields.
- **STEP30_TEMPORAL_GROUNDWATER_FIGURES/** — six descriptive, seasonal-pair, coverage, trend and spatial plots.
- **src/analysis/step30_temporal_groundwater_analysis.py** — reproducible analysis runner.
- **outputs/configs/step30_forecasting_experiment_design.json** — forecast feasibility and preregisterable design; no forecast result.
- **outputs/metrics/step30_*** — annual and monthly summaries, paired seasonal differences, seasonal tests, spatial summaries and the complete audit JSON.

## Scientific interpretation

1. Month-specific depth distributions and paired station-year contrasts indicate seasonal variation in the observed CGWB records.
2. The unbalanced regional medians do not establish a significant annual trend after multiple-testing adjustment.
3. The station network has spatially clustered levels and sparse, uneven temporal coverage; trend estimates are not independent or fully balanced.
4. Available rainfall is spatially sampleable at most stations but is not date-specific, so it cannot support temporal rainfall matching or causal analysis.
5. Groundwater-depth regression remains distinct from PERENNIAL/DRY classification, and neither this report nor its plots independently validate the final potential map.
6. No synthetic observations, fabricated values, imputation, or groundwater-vulnerability outputs were introduced.

