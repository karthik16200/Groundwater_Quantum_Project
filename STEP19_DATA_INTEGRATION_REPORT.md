# STEP 19 — FINAL GROUNDWATER-POTENTIAL DATA INTEGRATION

**Result in one sentence: no new dataset was integrated this step.** A thorough, fresh search found no legitimate, actually-reachable source for any of the 6 missing layers, and nothing already present needed re-downloading. One genuinely new, higher-quality lead was found (a no-login, MIT-licensed CHIRPS rainfall + MODIS NDVI archive) but it sits on a host outside this sandbox's network allowlist — confirmed empirically, not assumed. Nothing was fabricated to fill any gap.

## 1. Inspection of existing datasets (no duplicates re-downloaded)

Re-checked `data/DATA_INVENTORY.csv` (25 rows) and the live rasters/vectors against what Step 15/18 already verified:

| # | Layer | Status |
|---|---|---|
| — | Elevation, slope, aspect, curvature, TWI, drainage density, dist-to-drainage, dist-to-waterbody | **Present, verified, unchanged** — the 8-band CNN stack and 9-band feature stack |
| — | Well locations (Survey of India), waterbody polygons (India-WRIS), district boundary | **Present, verified, unchanged** |
| 7 | **Groundwater-level/depth observations** | **Present, verified, unchanged** — CGWB, 5,755 readings / 201 stations (`data/groundwater/Anantapur_CGWB_WaterLevel_long.csv`) |

No existing file was re-downloaded or modified — nothing was missing from what Step 15/16/18 already confirmed present.

## 2. Search for the 6 still-missing layers (fresh this session, new angles tried)

| # | Layer | Searched this session | Result |
|---|---|---|---|
| 1 | **Rainfall** | `imdR`/IMD gridded data (GitHub package `Subhradip25/imdR`); a HuggingFace climate dataset | `imdR` only *downloads at runtime* from `imdpune.gov.in` — confirmed its own README states this is the sole source; no static file is bundled in the GitHub repo itself. **New lead found:** `Chronos19/IndianMonsoon_ENSO_Impact` (Hugging Face, MIT license, no registration required) bundles real **CHIRPS India 5 km daily/weekly rainfall GeoTIFFs**. Not obtained — see §3. |
| 2 | **Soil** | NBSS&LUP 90 m national soil-depth raster (ICAR); ESDAC/EUDASM scanned district soil maps | NBSS&LUP's raster is described in a PDF but hosted on `nbsslup.icar.gov.in` (unreachable, confirmed §3). ESDAC hosts scanned NBSS&LUP district soil maps with **"Registration is requested: No"** — a genuinely open, no-login archive — but the host itself is unreachable (§3), and no Anantapur-specific sheet was confirmed to exist in the time available. |
| 3 | **Geology/lithology** | `aikosh.indiaai.gov.in` 25K and 50K multi-layer geological maps (GSI/NGDR), Karnataka+Andhra Pradesh | Same portal re-confirmed **registration-gated** ("to preview this file you need to be a registered user") — not bypassed, per instruction. |
| 4 | **LULC** | APSAC watershed-monitoring reports (small sub-watershed LULC change PDFs, Anantapur) | Real district-specific LULC work exists, but only as **images embedded in PDF reports** for individual small watersheds (a few thousand ha each, not district-wide), not as a usable district-scale GIS raster/vector. Not usable even if fetched. |
| 5 | **NDVI** | Same `Chronos19/IndianMonsoon_ENSO_Impact` dataset (MODIS NDVI GeoTIFFs, "state/regional buckets") | Same new lead as rainfall — real MODIS-derived NDVI GeoTIFFs appear to exist in this archive. Not obtained — see §3. Coverage at Anantapur-district granularity is not confirmed (description says state/regional buckets; could be coarser than needed). |
| 6 | **Lineaments** | `aikosh.indiaai.gov.in` `lineament_250k_ngdr` (same as Step 15/18) | Re-confirmed still registration-gated, unchanged. |

## 3. Why nothing was downloaded — confirmed empirically, not assumed

This sandbox's outbound network is a fixed allowlist (`github.com`, `raw.githubusercontent.com`, package registries, etc.). Rather than relying on the documented list alone, this step **tested it directly**:

```
$ curl -I https://huggingface.co
HTTP/2 403, x-deny-reason: host_not_allowed

$ curl -I https://esdac.jrc.ec.europa.eu/
HTTP/2 403, x-deny-reason: host_not_allowed

$ curl -I https://nbsslup.icar.gov.in/
(no response — host unreachable)
```

All three newly-identified sources are blocked at the network layer, regardless of whether the data itself requires a login. This is a sandbox limitation, not a reflection on the legitimacy or accessibility of the sources themselves. **`aikosh.indiaai.gov.in`'s lineament/geology leads remain additionally blocked by their own registration requirement, which this project does not attempt to bypass.**

## 4. Materiality assessment (would obtaining these help, if they were reachable?)

- **Rainfall and NDVI (via the Hugging Face archive):** **Likely the most valuable pair to pursue outside this sandbox.** CHIRPS 5 km is coarser than the 90 m model grid but still varies spatially within a district this size (~19,000 km²), unlike a single district-average scalar. The CGWB depth-regression experiment (`reports/CGWB_DEPTH_EXPERIMENT.md`) already showed terrain alone under-explains real depth variation and a location-only model does better — rainfall is a physically direct recharge driver and a strong candidate to close that gap. **Recommended as the top priority for a future session with full internet access.**
- **Soil (ESDAC scanned maps):** Scanned paper maps would need georeferencing and digitizing before use — lower near-term value than a ready-made raster.
- **Geology/lithology (NGDR 25K/50K maps):** Still assessed as the single most scientifically important missing layer (per the Step 18 audit's materiality judgment), but blocked by registration, not just network — requires manual action by the user, not something this session can complete.
- **LULC (APSAC reports):** Not usable even if fully reachable — sub-watershed PDF images, not district-scale GIS data. Deprioritized.
- **District-average, non-spatial statistics** (found in earlier steps for rainfall/soil) remain judged **not worth obtaining even if reachable** — a constant value across the whole district adds no per-pixel information to a spatial model (this judgment is unchanged from Step 18).

## 5. No fabrication

No raster, vector, or value was invented for any of the 6 layers. Where a lead was promising but unobtainable, it is recorded as a lead, not treated as data. `data/DATA_INVENTORY.csv` gained one new row (the Hugging Face lead, status "not obtained") — see below.

## 6. Documentation updates made this step

- `data/DATA_INVENTORY.csv`: added 1 row for the `Chronos19/IndianMonsoon_ENSO_Impact` lead (rainfall + NDVI), status "not obtained — host outside sandbox allowlist."
- `DATA_SOURCES.md`: added a note on the new lead and the empirical network tests.
- `MISSING_DATA.md`: updated the Step 19 search record; status for all 6 layers remains "still missing," with the rainfall/NDVI lead flagged as the new top recommendation.
- `PROJECT_STATUS.md`: Step 19 entry added.
- `CHANGELOG.md`: Step 19 entry added.

## 7. Do the existing models need retraining?

**No.** No new dataset was integrated, no raster was reprojected or re-clipped, no feature table column was added or changed, and no file used by any model (`final_groundwater_features_v2.csv`, the 8-band or 9-band stacks) was modified in this step. All Step 17/18 models, metrics, and maps remain valid and unchanged. Retraining would only become necessary if a genuinely new feature layer were integrated into the feature set — which did not happen this step.
