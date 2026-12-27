# STEP 22 — FINAL GROUNDWATER-POTENTIAL MAP

**This is a groundwater POTENTIAL map only. No groundwater vulnerability map, index, or layer exists anywhere in this project.** (Enforced by `tests/test_step22_final_map.py::test_no_vulnerability_map_or_label` and the project-wide scope tests.)

## 1. Model used

**DNN**, selected by the pre-declared rule established in Step 17 (highest pooled out-of-fold PR-AUC among Random Forest, DNN, CNN, and the Quantum-Inspired CNN) and re-confirmed unchanged through Steps 18–21 (pooled PR-AUC: DNN 0.112, random-search-CNN control 0.115, CNN 0.106, RF 0.093, QI-CNN 0.076 — DNN is the highest of the four named candidate families). The final model was refit on all 6,076 labelled wells after model selection; no retraining happened in this step.

**Training target:** PERENNIAL/DRY well-status proxy (6,051 PERENNIAL, 25 DRY) — **not** a direct groundwater-potential measurement (`reports/TARGET_DEFINITION.md`).

## 2. Outputs created

### GeoTIFF rasters (`gis/outputs/`, copies of the verified Step 17/18 outputs)

| File | Content | NoData |
|---|---|---|
| `Anantapur_Groundwater_Potential_Final.tif` | **Continuous** prediction: potential index = 1 − P(DRY), range [0, 1] | −9999 |
| `Anantapur_Groundwater_Potential_Classes.tif` | **Classified** into 5 relative classes (Very Low … Very High) | 0 |
| `Anantapur_Groundwater_Potential_Uncertainty.tif` | 3-seed DNN ensemble standard deviation | −9999 |
| `Anantapur_Extrapolation_Distance_to_Nearest_Well.tif` | Distance (m) from every pixel to the nearest labelled well — included as the data-sparsity companion to the uncertainty raster (Step 21, Part B4) | −9999 |

### Vector / GIS-ready outputs

| File | Content |
|---|---|
| `gis/outputs/Anantapur_Groundwater_Potential_Classes.gpkg` | The 5 classes, **vectorized** from the classified raster (dissolved by class), with per-class area in km² |
| `results/predictions/Anantapur_Validation_Points.gpkg` (+ `.csv`) | **Validation/error points** — see §4 for why this is a point vector, not an interpolated raster |

### Metadata

`gis/outputs/Anantapur_Groundwater_Potential_Metadata.json` (also copied to `results/maps/`) — model, datasets, CRS, resolution, date, processing steps, classification methodology, and limitations, machine-readable.

## 3. Verification (checked directly this step, all three rasters)

| Check | Result |
|---|---|
| CRS | EPSG:32643 (UTM 43N) — all 3 rasters |
| Resolution | 90 m — all 3 |
| Grid size | 2,064 × 1,909 — all 3, matches `common_grid_spec.json` exactly |
| NoData | −9999 (continuous, uncertainty); 0 (classified) — correctly distinct since 0 is a valid class ID elsewhere |
| Pixel alignment | Identical bounds/transform across all 3 — verified by direct coordinate comparison |
| Value range | Continuous: [0.0015, 1.0]; Classes: {1,2,3,4,5}; Uncertainty: [0, 0.462] — all within expected bounds, no NaN/Inf |
| **Study boundary clip** | Valid-pixel footprint = 19,017.5 km² vs. district boundary polygon = 19,246.5 km² (ratio **0.988**) — confirms the raster is genuinely clipped to the real district boundary, not just a rectangular bounding box. The small 1.2% gap is DEM-edge NoData in the terrain-derived layers (slope/aspect/curvature lose their outermost ring of pixels), not an unclipped extent. |

All checks pass; full detail in `gis/outputs/Anantapur_Groundwater_Potential_Metadata.json` → `raster_verification`.

## 4. Classification methodology (scientifically justified, not chosen to look good)

**Method:** equal-area quintiles of the model's own potential-index score distribution across all 2,347,844 valid district pixels. Class breaks are the 20th/40th/60th/80th percentiles of the actual score distribution — a mathematical definition, not a manually picked set of "nice" numbers.

| Class | Area (km²) | Share |
|---|---|---|
| 1 — Very Low | 3,803.5 | 20.0% |
| 2 — Low | 3,803.4 | 20.0% |
| 3 — Moderate | 3,801.8 | 20.0% |
| 4 — High | 3,759.2 | 19.8% |
| 5 — Very High | 3,849.6 | 20.3% |

Each class is within 0.5 percentage points of exactly 20% of the district's area — confirming the quintile method was applied correctly and was not adjusted to produce a particular visual pattern.

**Important, repeated caveat (unchanged from Step 17/18):** these classes are **relative** to this model's own score distribution across Anantapur District. A "Very Low" pixel is low *relative to the rest of the district under this model* — it is not an independently calibrated absolute category (e.g., not validated against measured well yields or an external potential standard). No arbitrary thresholds were chosen "to make the map look good"; the quintile method was fixed before the class areas above were computed.

## 5. Validation/error output — point vector, not an interpolated raster (a deliberate choice)

A **validation/error raster** was considered but **rejected as scientifically inappropriate** for this project: the only ground truth available is 6,076 discrete well points (25 DRY), and interpolating their binary prediction errors into a continuous surface would imply a false spatial precision the data cannot support — exactly the kind of fabricated-looking output this project's standing rules prohibit. Instead, **`results/predictions/Anantapur_Validation_Points.gpkg`** provides the exact, uninterpolated validation record for all 6,076 wells:

| Field | Meaning |
|---|---|
| `actual_dry` | Ground truth (0=PERENNIAL, 1=DRY) |
| `predicted_p_dry` | Pooled out-of-fold DNN prediction (the well's own test-fold score — never trained on this well) |
| `absolute_error` | \|actual − predicted\| |
| `correct_at_0.5_threshold` | Whether the 0.5-threshold decision matched the label |
| `fold` | Which of the 5 spatial CV folds scored this well |

**Summary statistics (computed directly from this file, not estimated):**
- Mean absolute error: **0.150**; median: **0.124**
- Accuracy at the 0.5 threshold: **98.16%** (consistent with the DNN's pooled confusion matrix from Step 17/20: (5,957+7)/6,076 = 98.15% — cross-checks correctly)
- **This 98% figure is the same accuracy metric this project has repeatedly flagged as uninformative given the 242:1 class imbalance** — see `STEP20_FINAL_MODEL_EVALUATION.md` §2 for the DRY-specific metrics (recall 0.28, precision 0.069) that actually characterize this model's minority-class behaviour.

## 6. Map metadata contents

`gis/outputs/Anantapur_Groundwater_Potential_Metadata.json` includes, per the Step 22 requirements:

- **Model:** DNN, selection rule, pooled PR-AUC by candidate model, training target and its proxy status
- **Datasets:** the 8-band feature stack, explicit confirmation well density is excluded, explicit list of the 6 layers never obtained
- **CRS / resolution / grid size / NoData:** as in §3
- **Date:** generated this step
- **Processing:** the full chain from feature-stack construction through this step's verification, as an ordered list
- **Limitations:** 7 items, including the proxy target, the 25-well sample size and its spatial clustering, the 49.2% extrapolation share of the district, the 6 missing layers, the lack of statistical separation between candidate models, the relative (not absolute) nature of the classes, and the explicit groundwater-potential-only scope

## 7. Files, by location

```
gis/outputs/
  Anantapur_Groundwater_Potential_Final.tif          (continuous)
  Anantapur_Groundwater_Potential_Classes.tif         (classified raster)
  Anantapur_Groundwater_Potential_Classes.gpkg        (classified, vectorized)
  Anantapur_Groundwater_Potential_Uncertainty.tif     (uncertainty)
  Anantapur_Extrapolation_Distance_to_Nearest_Well.tif (data-sparsity companion)
  Anantapur_Groundwater_Potential_Metadata.json

results/maps/
  Anantapur_Groundwater_Potential_Final.png           (visualization)
  Anantapur_Groundwater_Potential_Metadata.json        (copy)

results/predictions/
  Anantapur_Validation_Points.gpkg / .csv              (point-level validation/error)
```

The original Step 17/18/21 files under `outputs/maps/`, `outputs/figures/`, and `outputs/predictions/` are **unchanged and not duplicated away** — `gis/outputs/`, `results/maps/`, and `results/predictions/` are the newly-organized, GIS-consumer-ready delivery locations requested for Step 22, built from (not replacing) that existing, already-validated work.

## 8. No vulnerability content

Confirmed by direct test (`test_no_vulnerability_map_or_label`): no file in `gis/outputs/` has "vulnerab" in its name, and the metadata contains no affirmative vulnerability-map claim — only the required scope disclaimer ("groundwater POTENTIAL only").

## 9. Limitations carried forward (not re-litigated, see source reports)

Proxy target, 25 clustered DRY wells, 49.2% of the district beyond 5 km of any labelled well, 6 missing feature layers, overlapping model-comparison confidence intervals, relative (not absolute) classes — full detail in `reports/FINAL_LIMITATIONS.md` and `STEP21_EXPLAINABILITY_UNCERTAINTY_SENSITIVITY.md`.
