# FINAL DATA DICTIONARY (Step 17)

Scope: groundwater potential only. Every feature below is either (a) used in the groundwater-potential CNN/RF/DNN, (b) used only in the separate CGWB depth experiment, or (c) the target. No vulnerability feature exists anywhere in this project's active scope.

## A. Groundwater-potential CNN features — exactly 8 raster bands

| Feature | Meaning | Unit | Source | Resolution | Used in CNN? | Notes |
|---|---|---|---|---|---|---|
| elevation_m | Ground surface elevation | m a.s.l. | SRTM 90 m DEM | 90 m | **Yes** | Band 1 |
| slope_deg | Terrain steepness | degrees | DEM-derived | 90 m | **Yes** | Band 2 |
| aspect_deg | Slope-facing direction | degrees (0–360, circular) | DEM-derived | 90 m | **Yes** | Band 3; models re-encode as sin/cos (9 numeric channels from 8 bands) |
| profile_curvature | Terrain convexity/concavity along slope | 1/m | DEM-derived | 90 m | **Yes** | Band 4 |
| twi | Topographic Wetness Index | unitless (ln(a/tanβ)) | DEM-derived | 90 m | **Yes** | Band 5 |
| drainage_density_km_per_km2 | Local stream-length density | km/km² | DEM-derived stream network (proxy, not surveyed) | 90 m | **Yes** | Band 6 |
| dist_to_drainage_m | Distance to nearest DEM-derived stream | m | DEM-derived | 90 m | **Yes** | Band 7 |
| dist_to_waterbody_m | Distance to nearest India-WRIS waterbody polygon | m | India-WRIS | 90 m | **Yes** | Band 8; strongest single predictor of the target (see leakage note below) |

**File:** `gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif`, EPSG:32643, 90 m, 2064×1909, NoData −9999, band descriptions embedded. Verified band-for-band identical to source rasters (`reports/CNN_FEATURE_STACK_AUDIT.md`).

## B. Independent groundwater-depth experiment features — separate list

Same 8 layers as above (A), **plus**:

| Feature | Meaning | Unit | Source | Used in depth experiment? | Notes |
|---|---|---|---|---|---|
| well_density_per_km2 | Local density of Survey-of-India well points | wells/km² | Survey of India well points | Sensitivity run only | CGWB stations are an independent monitoring network from the wells used to build this layer, so direct self-inclusion leakage does not apply — but it is **never** used in the primary depth model, only a labelled sensitivity check (`reports/CGWB_DEPTH_EXPERIMENT.md`, §7). **Never** used in the groundwater-potential CNN/RF/DNN. |

## C. Target

| Target | Definition | Type | n | Notes |
|---|---|---|---|---|
| `target_well_status` (PERENNIAL/DRY proxy) | Survey of India well-status field record | Binary classification (DRY=1 minority) | 6,076 (25 DRY, 6,051 PERENNIAL) | **Proxy**, not a direct potential/depth measurement — see `reports/TARGET_DEFINITION.md` |
| `measured_depth_to_water_m` (several temporal definitions) | Real CGWB depth-to-water readings | Continuous regression | 155–201 depending on temporal definition | See `reports/CGWB_DEPTH_EXPERIMENT.md` for all 5 definitions tried |

## D. Not included anywhere — layers never obtained

| Layer | Status |
|---|---|
| Rainfall | Not obtained (IMD portal blocked from sandbox) |
| Soil | Not obtained (SoilGrids/NBSS&LUP blocked) |
| Geology/lithology | Not obtained (GSI Bhukosh blocked) — likely the single most valuable missing layer given hard-rock hydrogeology |
| LULC | Not obtained (Bhuvan/ESA WorldCover blocked) |
| NDVI | Not obtained (requires imagery on cloud storage outside sandbox allowlist) |
| Lineament density / distance to lineaments | Not obtained; one concrete government-sourced lead identified (`aikosh.indiaai.gov.in`, GSI/NGDR) but not downloadable from this sandbox |

None of these six layers has a column anywhere in this project's active feature tables or rasters. No synthetic substitute was created for any of them.

## Leakage note (applies to A and B)

`well_density_per_km2` is excluded from the groundwater-potential CNN, RF, and DNN because the PERENNIAL/DRY target is derived from the same well points that generate that density layer — using it there would let the model see label-generating information. `dist_to_waterbody_m` is retained in the 8-band CNN stack: it is independently sourced (India-WRIS, not the wells) and is not mechanically leakage, but it is flagged in every model-comparison report as an unusually strong single predictor (single-feature AUC 0.916 reversed) that should be treated with caution given only 25 DRY wells (see `reports/DATA_QUALITY_REPORT.md`).
