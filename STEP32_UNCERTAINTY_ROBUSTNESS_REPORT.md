# Step 32 — Uncertainty and Robustness Analysis

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Status:** Complete. Existing predictions and saved models were audited; no target, feature, model weight, final map, or source dataset was changed.

## Executive summary

This analysis measures uncertainty in the existing **PERENNIAL/DRY well-status proxy** predictions. It does not establish uncertainty in directly measured groundwater potential. The four models' saved Step 17 out-of-fold (OOF) scores are not well calibrated: Brier skill against the observed-prevalence baseline is negative for every model, and the DNN has particularly large probability error. The estimated spatial-block-bootstrap PR-AUC intervals are very wide and overlap substantially. This is consistent with only 25 DRY wells distributed across seven 5-km blocks.

The models disagree at individual labelled wells (mean cross-model standard deviation of P(DRY) 0.0785; 95th percentile 0.2084). Existing full-district support diagnostics show that 49.2% of valid pixels are more than 5 km from any labelled well. These are different quantities: model disagreement measures score spread at observed points, while distance measures geographic data coverage. Neither is a calibrated probability of error.

Existing DNN seed-spread and RF tree-spread outputs were reused as internal ensemble diagnostics. New input perturbations show modest average score movement for the tested noise levels, but these are artificial stress tests against full-cohort fitted models. They do not establish held-out robustness. No verified rainfall, soil, geology/lithology, LULC, NDVI or lineament variables were available to test uncertainty from those absent inputs.

The final groundwater-potential map still has no independent validation. No model is declared reliable or preferred based on this uncertainty analysis.

## Data and evidence checks

The accepted feature table and the saved Step 17 OOF prediction table were aligned by exact sample ID and checked for matching labels and fold IDs. The analysis used 6,076 records: 6,051 PERENNIAL and 25 DRY. Reconstructed Step 17 partitions matched the persisted predictions: five folds, 5-km spatial blocks, and a 2-km training buffer. The 25 DRY observations occur in only seven 5-km blocks.

Performance and calibration metrics below use the existing spatial OOF predictions. They do not use the saved full-data models to score their training observations. Saved full-data models were loaded only for the explicitly in-sample input-sensitivity stress tests. The older final test split was not used.

## What each uncertainty method measures

| Method | What it measures and calculation | Assumptions | What it cannot measure |
|---|---|---|---|
| Spatial-fold variation | Variation of OOF ROC-AUC and DRY PR-AUC across the five existing buffered spatial folds | These folds represent plausible geographic holdouts under this one partition design | It is not a confidence interval; five folds are dependent and do not establish transfer to a new region |
| Spatial block bootstrap | 2,000 resamples of the 382 5-km blocks with replacement; recomputes ROC-AUC, PR-AUC, Brier score, Brier skill and ECE | Blocks approximate sampling clusters; the observed blocks represent the geography of interest | It does not include retraining variation, adjacent-block dependence, or missing hydrogeology; only seven blocks contain DRY labels, so tail intervals remain fragile |
| Calibration | Raw OOF scores compared with observed DRY rate using up to ten equal-frequency bins; Brier score, prevalence-reference Brier skill and ECE | OOF predictions represent held-out scores; bins use prediction values only and are fixed before bootstrap outcomes are summarized | ECE depends on binning; calibration to this well-status proxy is not calibration to groundwater potential. No post-hoc calibrator was fitted |
| Model disagreement | Per-well sample standard deviation and range across RF, DNN, CNN and QI-CNN OOF P(DRY) scores | The four saved model families are treated as distinct plausible specifications | Shared model bias, common missing variables, and error probability are not measured; disagreement is not a confidence score |
| Seed / forest spread | Existing DNN three-seed pixel SD and RF per-tree score SD | Variation among the available seeds or trees is informative about that ensemble's internal variability | DNN seed spread is based on only three seeds (two reconstructed in the prior analysis); RF trees are dependent. Neither is a calibrated interval |
| Geographic coverage | Distance from each valid district pixel to the nearest labelled well; also nearest retained training well for each OOF fold test point | Proximity is a useful first-order support diagnostic | A nearby PERENNIAL label does not provide DRY support; distance does not account for geology, pumping, target quality, or model error |
| Input perturbation | Mean and 95th-percentile absolute score changes after median replacement, Gaussian noise at 5%, 10%, or 25% of observed center-value IQR, or circular aspect rotations | These hypothetical perturbations are reasonable stress magnitudes for sensitivity screening | They are not measured layer-error distributions and do not estimate predictive accuracy under true measurement error or missing-data patterns |

## OOF calibration and model comparison

The class prevalence is **25 / 6,076 = 0.00411**. A constant-prevalence classifier therefore has Brier score near 0.00410. Brier skill is reported relative to that baseline; negative values mean the model's probability scores have larger Brier loss than the prevalence-only forecast.

| Model | ROC-AUC (95% block CI) | DRY PR-AUC (95% block CI) | Brier | Brier skill | ECE | Reliability bins |
|---|---:|---:|---:|---:|---:|---:|
| RF | 0.876 (0.752–0.987) | 0.0929 (0.0222–0.2449) | 0.00435 | −0.062 | 0.00372 | 3 |
| DNN | 0.792 (0.554–0.973) | 0.1122 (0.0095–0.4899) | 0.04095 | −8.994 | 0.14494 | 10 |
| CNN | 0.889 (0.732–0.975) | 0.1059 (0.0146–0.3078) | 0.01273 | −2.107 | 0.01966 | 10 |
| QI-CNN | 0.847 (0.651–0.978) | 0.0762 (0.0059–0.2568) | 0.02002 | −3.885 | 0.03986 | 10 |

The RF produced only three distinct equal-frequency score bins because its OOF scores have ties; this is reported rather than creating artificial distinctions. Across the four models, all PR-AUC intervals overlap widely. The DNN, CNN and QI-CNN probability scores are substantially worse than a prevalence-only score under Brier loss, despite their threshold-free ranking metrics. Raw model scores must not be read as calibrated confidence values.

The block-bootstrap intervals are conditional on the saved predictions. Of 2,000 replicates, 1,998–1,999 had both classes and yielded valid ROC/PR-AUC. With DRY outcomes in seven blocks, the intervals should be read as a warning about unstable evidence, not as precise district-wide uncertainty bounds.

![OOF calibration reliability plot](outputs/figures/step32_uncertainty_robustness/step32_calibration_reliability.png)

## Spatial-fold and repeated-run variation

The primary Step 17 five-fold metrics vary substantially:

| Model | ROC-AUC mean ± SD (range) | DRY PR-AUC mean ± SD (range) |
|---|---:|---:|
| RF | 0.868 ± 0.112 (0.755–0.989) | 0.190 ± 0.211 (0.042–0.543) |
| DNN | 0.823 ± 0.151 (0.662–0.998) | 0.145 ± 0.215 (0.025–0.525) |
| CNN | 0.920 ± 0.079 (0.786–0.977) | 0.215 ± 0.206 (0.042–0.488) |
| QI-CNN | 0.877 ± 0.146 (0.644–0.992) | 0.184 ± 0.210 (0.015–0.459) |

The previously completed Step 29 repeated 5-km/2-km design includes seeds 42 and 2027. Pooled over the five held-out folds for each repeat, the results were:

| Model | Seed 42 ROC / PR-AUC | Seed 2027 ROC / PR-AUC |
|---|---:|---:|
| RF | 0.880 / 0.121 | 0.876 / 0.200 |
| DNN | 0.803 / 0.152 | 0.850 / 0.157 |
| CNN | 0.886 / 0.113 | 0.815 / 0.173 |
| QI-CNN | 0.820 / 0.057 | 0.826 / 0.115 |

Both the fold assignments and model fits vary between these repeats, so this is combined partition-and-fit variation, not an isolated neural initialization effect. Step 28 also has only two complete predeclared seeds (2027, 31415); seed 27182 is incomplete and excluded. Across its five folds, mean PR-AUC ranged by seed from 0.366 to 0.202 for fixed CNN, 0.236 to 0.081 for QIEA, and 0.075 to 0.191 for random search. The ten QIEA selected configurations were all distinct (modal exact configuration fraction 0.10). These small repeat counts do not support a stable performance ranking.

![Spatial fold performance variation](outputs/figures/step32_uncertainty_robustness/step32_spatial_fold_variation.png)

## Model disagreement and internal ensemble spread

Across all 6,076 OOF locations, the standard deviation of the four models' P(DRY) scores had mean **0.0785**, median **0.0629**, 95th percentile **0.2084**, and maximum **0.4941**. **334 locations (5.5%)** had SD above 0.2. This is model disagreement, not probability that a prediction is wrong.

The disagreement raster stores values only in cells containing labelled wells. It records the mean if multiple observations fall in one cell and leaves all other cells NoData. No smoothing or interpolation was applied.

![Model disagreement at observed wells](outputs/figures/step32_uncertainty_robustness/step32_model_disagreement_oof.png)

The existing DNN three-seed pixel-spread raster has mean SD **0.0245**, median **0.00593**, 95th percentile **0.1207**, and maximum **0.4617**. In Step 21, seed 42 weights were persisted; seeds 43 and 44 were reconstructed for the previous raster analysis, so this is not a reproducible saved three-model ensemble without rerunning those fits. RF per-tree SD at wells has mean **0.0220**, 95th percentile **0.1263**, and maximum **0.4933**. These are internal ensemble-spread measures, not confidence intervals.

![Existing DNN seed spread raster](outputs/figures/step32_uncertainty_robustness/step32_dnn_seed_uncertainty_raster.png)

## Coverage and geographic extrapolation

The existing raster of distance to the nearest labelled well covers 2,347,844 valid pixels. Its median distance is **4.64 km**, 90th percentile **33.04 km**, 99th percentile **48.04 km**, and maximum **54.43 km**. **49.16%** of valid district pixels are more than 5 km from any labelled well. This distance counts all labelled wells and therefore overstates support for the clustered DRY class.

For each OOF location, distance was also calculated to the nearest observation retained in that fold's training data after the 2-km buffer. There are 5,719 OOF records within 5 km and 357 between 5 and 10 km; only **one DRY** record is in the latter group and none is beyond 10 km. Its one-positive subgroup ROC/PR metrics are not stable evidence of geographic generalization. The point-based distance analysis does not contradict the district raster: it describes sampled test wells, while the raster describes every valid pixel.

![OOF error by distance to training data](outputs/figures/step32_uncertainty_robustness/step32_extrapolation_error.png)

## Sensitivity to missing or noisy available inputs

Perturbations were applied to the saved Step 17 full-cohort models at the 6,076 observed well patches. Median replacement removes one feature across the entire local input patch. Continuous noise is shared across each patch per sample and uses the observed center-value IQR as its scale. Aspect perturbations are circular. Results are in-sample score-stability diagnostics only.

| Model | Mean absolute score change at 25% IQR noise | Mean absolute score change after single-feature median replacement |
|---|---:|---:|
| RF | 0.00161 | 0.00328 |
| DNN | 0.00381 | 0.01365 |
| CNN | 0.00196 | 0.00962 |
| QI-CNN | 0.00344 | 0.01463 |

These average effects can hide local score shifts; per-feature mean and 95th-percentile changes, rank correlations, top-5% overlap where calculated, noise level, and all ten perturbation replicates are saved in outputs/metrics/step32_input_perturbation.csv. QI-CNN does not use drainage density, so that feature is marked not applicable for it. Rainfall, soil, geology/lithology, LULC, NDVI and lineaments are absent from the saved model inputs; robustness to them cannot be estimated by perturbing this model.

![Input noise sensitivity](outputs/figures/step32_uncertainty_robustness/step32_input_noise_sensitivity.png)

## Reproducible outputs

The main script is src/analysis/step32_uncertainty_robustness.py; run from the project root:

    python src/analysis/step32_uncertainty_robustness.py

It verifies sample IDs, target labels, and spatial fold IDs before computation. The protocol, data hashes, bootstrap unit, seed, raster provenance and class counts are recorded in outputs/configs/step32_uncertainty_protocol.json.

Key deliverables:

- STEP32_UNCERTAINTY_METRICS.csv — machine-readable summary of calibration, block-bootstrap intervals, fold variation, disagreement, coverage, and perturbation results.
- outputs/metrics/step32_calibration_metrics.csv and step32_calibration_bins.csv — raw calibration statistics and cluster-bootstrap reliability points.
- outputs/metrics/step32_fold_metrics.csv and step32_fold_seed_variation.csv — actual fold and repeated-run results.
- outputs/metrics/step32_oof_extrapolation_bins.csv and step32_oof_extrapolation_wells.csv — train-only geographic support diagnostics.
- outputs/metrics/step32_input_perturbation.csv — raw per-model input stress results.
- outputs/predictions/step32_oof_uncertainty.csv — per-well OOF scores, disagreement, labels and coordinates.
- outputs/maps/step32/step32_oof_model_disagreement_at_wells.tif and step32_oof_well_count.tif — sparse, non-interpolated OOF rasters.
- outputs/maps/step32/step32_dnn_three_seed_score_sd.tif and step32_distance_to_nearest_labelled_well.tif — versioned copies of preserved Step 21 rasters, with source hashes in the protocol.
- outputs/figures/step32_uncertainty_robustness/ — calibration, disagreement, fold variation, extrapolation, input-sensitivity and raster figures.

## Scientific conclusion and limits

The available OOF score rankings carry broad uncertainty across spatial folds and blocks. Their raw values are not calibrated probabilities, and the DNN/CNN/QI-CNN probability errors exceed the simple prevalence reference under Brier loss. Only seven spatial blocks contain DRY labels, and the class is a geographically clustered well-status proxy rather than direct groundwater-potential truth. Coverage is poor over a substantial part of the district, and all distance measures are proxies for support.

The uncertainty analysis does not validate the final potential map, establish transfer to unobserved areas, measure shared model bias, or estimate uncertainty from missing aquifer and recharge layers. No synthetic groundwater measurements, vulnerability objectives, causal claims, or quantum-hardware claims are introduced. Further confidence requires more geographically distributed, independently measured groundwater-potential evidence and verified hydrogeological layers.
