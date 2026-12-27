# STEP 16 — FINAL FEATURE DATASET REPORT

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential
**Study area:** Anantapur District, Andhra Pradesh, India
**Scope:** groundwater potential only. No vulnerability feature, target, or index exists in this dataset (enforced by a test).

No model was trained in this step. No existing data was deleted. Nothing was fabricated: layers that were never obtained (rainfall, soil, geology, LULC, NDVI, lineaments) have **no column** in the dataset.

## 1. What was built

| Output | Path |
|---|---|
| Final feature table | `data/processed/final_groundwater_features_v2.csv` |
| Multi-band raster stack (CNN-ready, 9 bands) | `gis/derived/Anantapur_FeatureStack_UTM43N.tif` |
| Reproducible build script | `src/features/build_final_feature_dataset.py` |
| Feature dictionary | `results/data/step16_feature_dictionary.csv` |
| Feature statistics | `results/data/step16_feature_statistics.csv` |
| Correlation matrices (Spearman) | `results/data/step16_correlation_wellstatus_spearman.csv`, `..._depth_spearman.csv` |
| Tests | `tests/test_step16_feature_dataset.py` |

The previous Step 13 file (`final_features_v2.csv`) was **kept**. The rebuilt table reproduces it exactly: all 6,277 sample IDs match, feature differences are floating-point noise (≤3e-14), and target values differ by 0.0. The build script did not exist before; this step makes the table reproducible.

**A bug caught during the build:** my first version picked each station's "latest" reading by sorting the quarter *string* ("Nov 2008" sorts after "Aug 2016"), which gave wrong targets (max difference vs Step 13 = 19.75 m). It was found by the Step 13 cross-check, fixed by parsing quarters as dates, and re-verified to 0.0 difference.

## 2. Observations and features

- **Observations: 6,277**, in two target groups that share one feature schema:
  - `well_status_proxy`: 6,076 (PERENNIAL = 6,051, DRY = 25)
  - `measured_depth_to_water_m`: 201 CGWB stations
- **Columns: 22.** Feature columns (11): `elevation_m`, `slope_deg`, `aspect_deg`, `profile_curvature`, `twi`, `drainage_density_km_per_km2`, `dist_to_drainage_m`, `dist_to_waterbody_m`, `aspect_sin`, `aspect_cos`, `well_density_per_km2`. Identifier/target/metadata columns: `sample_id`, `latitude`, `longitude`, `target_type`, `target_value`, `target_label`, `source_dataset`, `n_observations`, `mean_depth_to_water_m`, `latest_depth_to_water_m`, `latest_quarter`.
- **Modelling features actually usable:** 9 for well status (aspect_deg is reference-only; models use sin/cos; well_density excluded), 10 for depth (well_density added).
- **Data types:** all features float64; `sample_id`, `target_type`, `target_label`, `source_dataset`, `latest_quarter` are strings; `target_value` is float64 (0/1 for well status, metres for depth). No categorical feature exists yet, so there are no categorical-encoding issues to check.

## 3. Feature dictionary (relevance, source, units, type, leakage)

| Feature | Status | Source | Units | Type | Why relevant | Leakage assessment |
|---|---|---|---|---|---|---|
| elevation_m | included | SRTM 90 m DEM | m | continuous | recharge vs discharge position, flow direction | none |
| slope_deg | included | DEM-derived | degrees | continuous | steep = runoff, gentle = infiltration | none |
| aspect_deg | included (reference) | DEM-derived | degrees, circular | continuous | weak direct role | circular; do not feed as linear |
| aspect_sin, aspect_cos | included | from aspect_deg | −1..1 | continuous | linear-safe aspect | none by construction; `aspect_cos` AUC 0.70 on 25 dry wells is likely regional confounding |
| profile_curvature | included | DEM-derived | 1/m | continuous | flow convergence/acceleration | none; tiny, heavy-tailed values need scaling |
| twi | included | DEM-derived | unitless | continuous | water accumulation tendency | none; correlated with slope by construction |
| drainage_density_km_per_km2 | included | DEM-derived network (a **proxy**, not a surveyed stream layer) | km/km² | continuous | dense drainage ⇒ lower infiltration | none to wells; depends on stream threshold |
| dist_to_drainage_m | included | DEM-derived network | m | continuous | proximity to streams | none to wells |
| dist_to_waterbody_m | included | India-WRIS polygons | m | continuous | tanks are artificial recharge sources | independent of wells, but see §7 |
| well_density_per_km2 | depth rows only | Survey-of-India well points | wells/km² | continuous | exploitation/abundance proxy | **high** for well status (excluded); lower for CGWB stations |
| rainfall, soil, geology/lithology, LULC, NDVI, lineament density, distance to lineaments | **not included — never obtained** | see `MISSING_DATA.md` | — | — | all scientifically relevant | n/a |

## 4. Quality checks

| Check | Result |
|---|---|
| Missing values in the 10 shared features | **0** in all 6,277 rows |
| `well_density_per_km2` missing | 6,076 — *deliberate* (leakage exclusion), not data loss |
| `n_observations`, `mean_/latest_depth`, `latest_quarter` missing | 6,076 — only defined for CGWB rows |
| Infinite values | 0 |
| Residual NoData (−9999) | 0 |
| Duplicate `sample_id` | 0 |
| Duplicate coordinates | 0 among well-status rows; **18 rows (9 pairs) among CGWB stations** — distinct WLCODEs reported at identical coordinates. Kept (they are different stations), but they must stay in the same fold in spatial CV |
| Constant features | none |
| Points landing in the same 90 m cell | wells: 22 of 6,076 share a cell; CGWB: 9 of 201 |
| Spatial alignment | 9-band stack: EPSG:32643, 90 m, 2064×1909, NoData −9999; matches the common grid |
| Outliers (|z|>4, well set) | slope 48, curvature 44, TWI 14, drainage density 7, dist-to-drainage 29, dist-to-waterbody 47. **Retained**: these are physically real terrain/proximity extremes, not errors. Robust scaling is needed downstream |
| Negative depths | 0 (the −0.7 m reading flagged in Step 13 is in the raw time series, not in station latest values) |

## 5. Correlation analysis (Spearman)

- **Well-status subset (9 features):** the only pair with |ρ| ≥ 0.5 is slope–TWI (−0.60).
- **CGWB subset (10 features):** slope–TWI (−0.79) and drainage density–distance to drainage (−0.64).
- Nothing reaches |ρ| ≥ 0.9. **No feature was removed for correlation.** Slope–TWI collinearity is structural (TWI is computed from slope) and is documented rather than acted on; tree models are unaffected, and the DNN handles it with regularisation.
- Correlation with measured depth is weak for every feature (largest: `well_density` 0.19, `elevation` 0.16).

## 6. Distributions and spatial coverage

Per-feature statistics for each target group are in `results/data/step16_feature_statistics.csv`.
Key ranges (well-status set): elevation 221–824 m; slope 0.01–27.8°; TWI 6.3–20.7; distance to drainage 0–2,167 m; distance to waterbody 0–7,895 m.

Spatial coverage: well points span lat 13.69–15.22, lon 76.78–78.45; CGWB stations span lat 13.70–15.19, lon 76.82–78.41 — both cover essentially the whole district extent. Well points fall in 6,054 distinct 90 m cells; CGWB stations in 192. The stack has 2,374,436 valid pixels.

## 7. Leakage analysis

1. **Well density (well-status target): HIGH risk → excluded** (the labelled wells are the points that build the layer). Enforced by a test.
2. **Well density (depth target):** CGWB stations are a separate network, so direct self-inclusion does not apply; residual risk that both networks sit in the same hydrogeologic settings. Kept, flagged.
3. **Distance to waterbody vs PERENNIAL/DRY:** single-feature AUC is 0.084 (i.e., 0.916 with reversed sign). All 25 DRY wells are ≥270 m from a mapped waterbody (mean 3.9 km) versus a mean of 1.1 km for PERENNIAL wells. The layer is independently sourced, and tanks recharging nearby wells is physically sensible — so this is **not** classed as leakage. But with only 25 dry wells this signal may partly reflect where dry wells happen to be, and it will dominate any feature-importance result. It should be treated as a high-influence feature, not evidence of causation.
4. **Well-status target is a proxy** (surveyor-recorded PERENNIAL/DRY), not a measurement; see `TARGET_METHODOLOGY.md`.
5. **Depth target timing:** the "latest reading" is not from a common date. Latest quarters range from 1996 to 2017, and **141 of 201 stations have their latest reading before 2015**. The target therefore mixes different eras across stations. This is a genuine limitation of the depth target as built (it matches the Step 13 definition, deliberately, to preserve comparability). A fixed-period target (e.g. a common season/year mean) should be considered before any final depth model.

## 8. Target availability

| Target | n | Notes |
|---|---|---|
| PERENNIAL/DRY proxy | 6,076 | 25 DRY (0.4%) — extreme imbalance; accuracy is meaningless, use balanced/PR metrics |
| Measured depth to water | 201 | 0.56–69.9 m, skew 3.57; 3 stations >30 m; mixed reading dates (see §7.5) |

## 9. Limitations

- The dataset contains **terrain and hydrology features only**. Rainfall, soil, geology/lithology, LULC, NDVI, and lineaments are absent. Geology and rainfall are probably the dominant controls in hard-rock Anantapur, so this feature set is unlikely to be sufficient for a scientifically strong potential model — consistent with the negative depth-regression R² in Step 13.
- The drainage layer is DEM-derived, not surveyed.
- Only 25 DRY wells and 201 depth stations.
- 90 m resolution smooths local terrain; profile curvature is nearly zero everywhere at this scale.
- The dataset makes no claim about model performance; none was measured here.

## 10. Step 16 status: **GREEN** (with a stated qualification)

GREEN under the criterion set for this step: the final feature dataset **has been created and validated** (73/73 tests pass, exact reproduction of the Step 13 table, no missing/infinite/NoData values, alignment verified). The qualification: "final" means *final for the layers that exist*. Scientific completeness remains limited by the six missing layers, which are recorded, not papered over.

## 11. Exact next step

**Step 17: build the genuine spatial CNN** using `Anantapur_FeatureStack_UTM43N.tif` (multi-channel patches around labelled points, spatial-block split; patch size chosen from the 90 m resolution). Two design points to settle first: (a) the CNN cannot use `well_density` as a channel for the well-status target (leakage), so channels must be selected per target; (b) with 25 DRY wells the CNN's result on the classification target will be extremely uncertain and must be reported with that caveat. The quantum-inspired optimization follows. In parallel, obtaining any of the missing layers (lineaments first, per the Step 15 lead) would improve the science more than any modelling change.
