# Step 31 — Hydrogeological Explainability

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Status:** Complete — explanations were computed for the saved Step 17 models; no model or feature layer was retrained or changed.

## Executive summary

This step explains the saved RF, DNN, CNN and classical QI-CNN scores for the existing **PERENNIAL/DRY well-status proxy**. The model output is P(DRY); the map's potential score is 1 − P(DRY). Neither quantity is a direct measurement of aquifer potential.

Distance to a mapped waterbody is the most consistently influential available input across the four models. Its importance drops substantially when permutations are constrained to the existing 5-km spatial blocks, yet it remains among the leading variables. The models also disagree: RF/CNN rely on aspect/slope, DNN and QI-CNN elevate profile curvature, and QI-CNN was configured without drainage density. The previous held-out RF importance similarly ranks distance to waterbody first, but its fold-to-fold standard deviation is large.

The most important diagnostic is spatial: the existing Step 17 location-only RF has held-out spatial OOF PR-AUC **0.9772** (ROC-AUC **0.9999**), while the four environmental models have OOF PR-AUC **0.0762–0.1122**. Together with only **25 DRY** labels, this indicates that the proxy is strongly associated with where the labels occur. It makes explanations of the environmental models vulnerable to geographic confounding. Feature importance here describes fitted-model association and sensitivity; it does not demonstrate hydrogeological causation.

No verified rainfall, soil, geology/lithology, LULC, NDVI or lineament feature is present in the accepted final feature table. Consequently, this run cannot explain the effects of several key recharge and aquifer controls. No independent validation of the final groundwater-potential map was added.

## Verified data and saved models

The analysis loaded the accepted data/processed/final_groundwater_features_v2.csv, verified its sample IDs and y_dry labels against the saved Step 17 OOF prediction file, and checked each model's expected input shape. The cohort contains **6,076** labelled locations: **6,051 PERENNIAL, 25 DRY**. The feature table SHA-256 and model file hashes are recorded in outputs/configs/step31_explainability_protocol.json.

| Model | Saved input | Explanation coverage and methods |
|---|---|---|
| RF | Nine center-point channels | TreeSHAP on all 6,076 wells; global and within-block permutations; center-point PDP and two-way response diagnostics |
| DNN | Nine scaled center-point channels | Permutation SHAP on a 256-point sample containing all 25 DRY cases; global and within-block permutations; center-point PDP and two-way response diagnostics |
| CNN | 9 × 9 patches, nine channels | Whole-patch-channel permutation and occlusion; integrated gradients on a 256-point sample containing all DRY cases; center-only PDP/interactions |
| QI-CNN | Saved 11 × 11 patch and QIEA-selected channel mask | Whole-patch-channel permutation and occlusion; integrated gradients on the same 256-point explanation cohort; center-only PDP/interactions. The selected mask excludes drainage density. |

Aspect's sine and cosine encodings were perturbed and summarized together as aspect_deg in Step 31. CNN and QI-CNN patch-channel perturbations moved complete feature patches between sample locations; individual pixels were not shuffled. Partial-dependence backgrounds used 256 spatially distributed wells, of which 3 were DRY. Continuous grids use the observed 5th–95th percentiles; aspect uses a circular 0°–330° grid.

All four saved Step 17 final models were fitted using the complete labelled cohort. Therefore Step 31's final-model permutation drops and PDPs are **in-sample model diagnostics**, not held-out importance or validation scores. The script also reuses the previously saved RF fold-specific permutation results; those are the only held-out feature-importance values available across these models.

## Existing performance context

These values are read from the existing Step 17 files and are included to distinguish model explanation from generalization. They were not re-estimated by Step 31.

| Existing OOF model | DRY PR-AUC | ROC-AUC |
|---|---:|---:|
| RF | 0.0929 | 0.8762 |
| DNN | 0.1122 | 0.7924 |
| CNN | 0.1059 | 0.8886 |
| QI-CNN | 0.0762 | 0.8467 |
| Location-only RF diagnostic | **0.9772** | **0.9999** |

For comparison, the DRY prevalence baseline is 25/6,076 = **0.0041**. The location-only result is a diagnostic of the spatial label pattern, not a deployable groundwater-potential model. It shows that location can almost perfectly identify the proxy labels under the existing OOF partitions, so environmental attributions cannot be read as isolated physical effects.

The saved models' fitted-cohort PR-AUCs were RF **1.000**, DNN **0.465**, CNN **0.683**, and QI-CNN **0.599**. These are reported only as fit diagnostics; they are not comparable to the OOF scores and are not evidence of generalization. This run used Python **3.11.9**, TensorFlow **2.21.0**, and scikit-learn **1.9.1**. The RF emitted a scikit-learn persistence warning: it was serialized under scikit-learn **1.8.0** and loaded here under **1.9.1**. It loaded and returned finite, in-range predictions, but its outputs should be reproduced under the saved environment before treating exact RF explanations as definitive.

## Feature-importance results

### Spatially constrained permutation

The table below reports the mean drop in fitted-cohort DRY average precision after five permutations **within 5-km blocks**, with the repeat standard deviation. It preserves the broad block identity while disrupting within-block feature alignment. It is a sensitivity diagnostic only; it does not make the final models held-out.

| Model | Highest within-block permutation effects (mean AP drop ± repeat SD) |
|---|---|
| RF | Distance to waterbody **0.137 ± 0.011**; aspect **0.065 ± 0.021**; slope **0.054 ± 0.010**; elevation **0.044 ± 0.023** |
| DNN | Profile curvature **0.167 ± 0.046**; distance to waterbody **0.110 ± 0.014**; drainage density **0.107 ± 0.016**; slope **0.098 ± 0.038** |
| CNN | Distance to waterbody **0.132 ± 0.017**; slope **0.122 ± 0.037**; profile curvature **0.120 ± 0.037**; TWI **0.097 ± 0.034** |
| QI-CNN | Profile curvature **0.125 ± 0.009**; distance to waterbody **0.068 ± 0.046**; TWI **0.051 ± 0.022**; aspect **0.035 ± 0.013** |

Globally shuffled distance-to-waterbody AP drops were RF **0.877**, DNN **0.446**, CNN **0.636** and QI-CNN **0.574**. Those drops were much smaller under within-block shuffling, showing that a large part of its global signal is tied to spatially organized feature-label relationships. Its remaining within-block importance means it is still associated with fitted scores locally; it does not establish a physical effect.

The existing Step 17 held-out RF permutation result averages **0.177 ± 0.197** AP drop for distance to waterbody and **0.084 ± 0.155** for elevation across five folds. Large fold variation cautions against a stable district-wide ranking. No corresponding fold-specific explanation or saved fold model weights were available for DNN, CNN or QI-CNN.

### SHAP and patch-model interpretation

Mean absolute output attribution is model- and method-specific, so values below are not treated as a common scale or a significance test.

| Model and method | Leading grouped attributions (absolute change in P(DRY)) |
|---|---|
| RF TreeSHAP | Distance to waterbody 0.188; elevation 0.118; aspect 0.073 |
| DNN Permutation SHAP | Distance to waterbody 0.041; elevation 0.026; aspect 0.016 |
| CNN integrated gradients | Distance to waterbody 0.234; elevation 0.162; TWI 0.131 |
| QI-CNN integrated gradients | Distance to waterbody 0.326; elevation 0.289; profile curvature 0.195; TWI 0.181 |

Integrated-gradient repeat/sample variation is large relative to several mean values. CNN and QI-CNN also have full-channel occlusion results in the feature table. They explain sensitivity of their saved patch models, not the physical contribution of a variable to recharge or aquifer storage.

### Partial dependence and interactions

RF and DNN center-point response curves generally increase predicted P(DRY) toward larger distances from mapped waterbodies. This is consistent across those two tabular models but is not a controlled physical effect. The CNN and QI-CNN center-only curves are nearly flat for several inputs even though their whole-patch permutation and attribution results are nonzero: the PDP changed only the patch center, leaving the surrounding context fixed.

Two-way non-additivity was examined for distance-to-waterbody × elevation, distance-to-waterbody × TWI, and elevation × TWI. A cell was plotted only when at least five of the 256 background locations supported it; **67 of 75 cells per model** met that threshold. Mean absolute non-additivity on supported cells was RF **0.0072**, DNN **0.0171**, CNN **0.0001**, and QI-CNN **0.0001** in P(DRY) units. The latter two near-zero values concern center-only interventions and do not rule out interactions among patch context or unsupported combinations.

## Hydrogeological interpretation and limits

CGWB's Ananthapuramu aquifer-mapping report and the APSAC district survey describe hard-rock aquifers in which weathering and fractures provide important secondary porosity. Prior Anantapur groundwater-potential work also considers rainfall, geology, soil, land cover, lineaments, drainage and topography. The accepted model inputs here include terrain derivatives, drainage measures and surface-waterbody distance, but do not include verified geology/lithology, soil, rainfall, land cover, vegetation or lineament layers. Thus the current model cannot test whether weathered/fractured aquifer structure or recharge conditions explain its predictions.

Slope, TWI, curvature and drainage measures can represent surface routing or topographic convergence, but their model-specific rankings and response curves are not stable enough to support a single hydrogeological story. Distance to a mapped surface waterbody is not a measurement of groundwater connection, recharge, pumping, aquifer transmissivity or seasonal water availability. The high location-only OOF result and clustered DRY labels are especially important confounders: nearby labels can share geography and mapping context even when the geological mechanism is unknown.

The labels remain a well-status proxy. The map and explanatory values are not independently validated against aquifer tests, sustained yield, recharge measurements or an independent groundwater-potential inventory. No spatial interpolation of explanations was performed; maps plot values only at sampled labelled wells (all 6,076 for RF and 256 for each neural model, including every DRY label). The model probabilities are not established as calibrated probabilities of true groundwater potential. No causal statement, synthetic observation, vulnerability output, quantum-hardware claim or quantum advantage is made.

## Reproducibility and files

From the project root, run:

    python src/validation/step31_hydrogeological_explainability.py

The analysis is deterministic under seed 3107. It loads the saved models and scalers without fitting or modifying them. The script checks feature-table/OOF row alignment, target direction, model input shapes, and prediction validity before producing outputs.

- STEP31_FEATURE_IMPORTANCE.csv — raw grouped permutation, SHAP, integrated-gradient, occlusion, held-out RF reference and feature-availability rows.
- STEP31_EXPLAINABILITY_FIGURES/ — SHAP, permutation, partial-dependence, interaction, patch-attribution, spatial and location-effect figures.
- outputs/predictions/step31_local_attributions.csv — point-level grouped RF/DNN SHAP and CNN/QI-CNN integrated-gradient values; point maps are not interpolated.
- outputs/metrics/step31_partial_dependence.csv and step31_interaction_grid.csv — response and supported-cell values.
- outputs/metrics/step31_existing_oof_context.csv — the previously saved Step 17 OOF comparison, including location-only diagnostic.
- outputs/metrics/step31_model_input_audit.json and outputs/configs/step31_explainability_protocol.json — hashes, input masks, class counts, method parameters and limitations.
- src/validation/step31_hydrogeological_explainability.py — reproducible runner.

## Scientific references

- Central Ground Water Board, [Aquifer Mapping and Management Plans for Sustainable Ground Water Resources in Ananthapuramu District](https://cgwb.gov.in/cgwbpnm/public/publication-detail/1361) (2025; [report PDF](https://www.cgwb.gov.in/cgwbpnm/public/uploads/documents/17401264911864076626file.pdf)).
- Andhra Pradesh Space Applications Centre, [Ananthapuramu District Survey Report](https://apsac.ap.gov.in/wp-content/uploads/2025/09/DSR-Reports/ananthapur.pdf), geological and groundwater-prospect context.
- Rajasekhar et al., [Identification of groundwater potential zones in southern India using geospatial and decision-making approaches](https://link.springer.com/article/10.1007/s13201-022-01603-9), *Applied Water Science* (2022), a northern Anantapur study using rainfall, soil, geology, land cover, lineament and terrain layers. Its mapped results are context, not validation of this project.

