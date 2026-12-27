# STEP 25 — REAL GROUNDWATER-POTENTIAL DATA IMPROVEMENT

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential  
**Study area:** Anantapur District, Andhra Pradesh, India  
**Scope:** Groundwater potential mapping only.  
**Status, 18 October 2026:** **data-quality gate open; no feature-set change accepted.**

## Preserved project state

The available project is the extracted Step 23 audit archive review copy. The supplied ZIP remains unchanged. Existing models, predictions, maps, metrics and source data were not overwritten.

The key baseline artifacts were re-hashed before and after this work. They are unchanged:

| Artifact | SHA-256 |
|---|---|
| `data/processed/final_groundwater_features_v2.csv` | `10df0abf3ad33ad4b25ba447ec8eda878721319449e31013ebc448291d6c0da1` |
| `gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif` | `124221e2d8009a49074f92b11f1bf0cf22ca2a481f3f00c1ddde18873b03e2fb` |
| `outputs/metrics/step17_model_comparison.csv` | `03334e9b0e8ae184858b9b522ccdef5ea67591d63554ae6c58f939cbcbb146e6` |
| `outputs/metrics/step17_cgwb_depth_cv_results.csv` | `268cd90f39359efd0450ae5be231d7cfd6487a2688439b8daa9416a302c00411` |

`final_groundwater_features_v2.csv` and the 8-band leakage-safe CNN stack remain the only accepted model inputs. No model was retrained, so no accuracy improvement is claimed.

## Rainfall acquisition and quality decision

### Actual source retrieval

The first-priority source was the public [CHIRPS v3 product page](https://www.chc.ucsb.edu/data/chirps3), using the final monthly COG directory:

`https://data.chc.ucsb.edu/products/CHIRPS/v3.0/monthly/global/cogs/`

The first pass range-read an Anantapur-window subset from 228 monthly COGs covering January 1998 through December 2016. Every exact source URL is retained in `data/external/chirps_v3/STEP25_CHIRPS_PROVENANCE.json`.

| Required check | Verified evidence |
|---|---|
| Provider and provenance | Climate Hazards Center, University of California Santa Barbara; the CHIRPS documentation credits the USGS EROS and FEWS NET collaboration. |
| Geographic coverage | The retrieved WGS84 source window is 76.750004–78.450004° E and 13.699999–15.249999° N, enclosing Anantapur. |
| Date and temporal compatibility | 19 complete calendar years, 1998–2016. Monthly millimetre totals were summed within years and averaged across annual totals. This overlaps the CGWB record, but SOI PERENNIAL/DRY survey dates are unknown. It is therefore a climatological covariate, not contemporaneous validation evidence for that proxy. |
| Native CRS, resolution and units | EPSG:4326, 0.05° (about 5.5 km), millimetres accumulated per monthly time step; proposed output unit is mean annual mm/year. |
| Licence and provenance | CHIRPS documentation describes open/public-domain use with citation or attribution. The release-specific notice must be rechecked before redistribution because the remote source files were range-read rather than retained locally. |
| Correct resampling rule | Bilinear for the continuous precipitation surface. Mask to the district after reprojection. A 90 m aligned grid does not add information beyond the native approximately 5.5 km grid. |

### First-pass validation failed

The following files are preserved as auditable **drafts**, not accepted inputs:

| Draft artifact | SHA-256 | QA result |
|---|---|---|
| `data/processed/Anantapur_CHIRPSv3_mean_annual_precipitation_1998_2016_native.tif` | `abd3f228ff9513cdac36bf757d1ac0aef85d003947039af69215a4b624316027` | EPSG:4326, 34 × 31 cells, 0.05°, NoData −9999; 642 valid cells; 422.897–781.603 mm/year. |
| `gis/derived/Anantapur_CHIRPSv3_mean_annual_precipitation_1998_2016_UTM43N.tif` | `317baef1699d3a8236e2bbf6a5e49eadbf773299b0f88823d2edf2cddb3914bb` | Matches the DEM grid exactly: EPSG:32643, 2,064 × 1,909, 90 m, NoData −9999; 2,363,882 valid pixels; 422.897–781.140 mm/year, mean 612.577 mm/year. |
| `data/processed/final_groundwater_features_v3_rainfall_boundary_masked_draft.csv` | `2de5cff195aa3501cbe4908aedb92ac8656dd9c1cc8cf601bf2f743ca8da11bd` | Explicitly rejected as a modelling table. |

The first extraction applied the district mask on the native source grid before reprojection. This removed neighbouring CHIRPS cells required at the district edge. Sampling the aligned draft at every existing observation found **423 NoData values out of 6,277 rows**: **421 of 6,076 well-status records** and **2 of 201 CGWB depth records**.

**Decision:** no rainfall column was added to the accepted feature set. The draft is not used by RF, DNN, CNN, QI-CNN, the random-search control, CGWB regression, uncertainty outputs or the final map. No artificial fill, fabricated rainfall value or spatial interpolation was used to hide the coverage error.

### Corrected, guarded workflow

`src/features/step25_integrate_chirps_rainfall.py` now:

1. keeps a source bounding window with neighbouring cells;
2. checks every monthly file's expected one-band EPSG:4326 grid;
3. forms complete annual totals and the 19-year mean;
4. bilinearly reprojects to the common 90 m EPSG:32643 grid;
5. applies the Anantapur mask after reprojection; and
6. refuses to write `final_groundwater_features_v3_rainfall.csv` if any existing observation samples NoData.

The corrective run could not resolve `data.chc.ucsb.edu` in this environment, and the local GDAL HTTP driver crashed during remote access. That is an acquisition-environment failure, not evidence that the incomplete draft is acceptable. Re-run the script on a workstation where the CHIRPS host resolves.

## Other real-data sources: verified status

| Priority | Layer | Source checked | Actual coverage/date/resolution/CRS/units/licence status | Result |
|---:|---|---|---|---|
| 1 | Geology/lithology | [NGDR login](https://geodataindia.gov.in/NGDR/login); [CGWB Ananthapuramu aquifer-mapping publication](https://cgwb.gov.in/cgwbpnm/public/publication-detail/1361) | NGDR presents account, OTP and CAPTCHA access. The publication is an authoritative reference, but no project GIS file, Anantapur coverage, scale, date, CRS, attributes or terms could be inspected after authentication. | Still missing. |
| 2 | Soil | [SoilGrids OGC service](https://maps.isric.org/index.html) | WCS capabilities identify global soil-property coverages at roughly 250 m. An Anantapur `GetCoverage` response, property-specific units/depth interval, CRS and licence metadata were not obtained because requests returned HTTP 502/503. | Still missing. |
| 3 | LULC | [Bhuvan thematic portal](https://bhuvan-app1.nrsc.gov.in/thematic/thematic/index.php) | Public documentation identifies national 1:50,000 LULC products for 2005–06, 2011–12 and 2015–16 and annual 1:250,000 products through 2018–19. Anantapur coverage, class legend, CRS, product terms and a source file must still be confirmed in the portal. | Still missing. |
| 4 | NDVI | [Copernicus Data Space Browser](https://dataspace.copernicus.eu/browser/) | Sentinel data discovery is available; account access is required for the full download workflow. No season, scenes, cloud treatment, resolution, CRS, reflectance scale or licence were selected because the well-status labels have no survey date. | Still missing. |
| 5 | Lineaments | [NGDR login](https://geodataindia.gov.in/NGDR/login); Bhuvan vector WMS `https://bhuvan-vec2.nrsc.gov.in/bhuvan/wms` | A prior project lead names a GSI/NGDR Andhra Pradesh lineament dataset, but no source vector, Anantapur coverage, scale, date, CRS, schema or terms has been inspected. NGDR access requires account/OTP/CAPTCHA. | Still missing. |

No login, CAPTCHA, OTP, manual portal process or terms gate was bypassed.

## Manual continuation steps

### Geology/lithology and lineaments

1. Open `https://geodataindia.gov.in/NGDR/login`, register or sign in, and complete the OTP/CAPTCHA yourself.
2. Search separately for **geology/lithology** and **lineament**. Restrict the result to Andhra Pradesh and then Anantapur/Ananthapuramu.
3. Before download, save metadata showing publisher, title, edition/date, scale or resolution, CRS, licence, class definitions and attribute schema.
4. Keep the original package under `data/external/gsi_ngdr_original/`. Validate non-empty boundary coverage and geometry before transforming a copy to EPSG:32643.
5. Rasterise lithology or LULC with nearest-neighbour resampling. Derive lineament density/distance only from the validated source vector; never from target wells.

### Soil

1. Use `https://maps.isric.org/index.html`, select a named property and depth interval relevant to infiltration or storage, and record provider units before any conversion.
2. Request an Anantapur-bounding WCS coverage in the service's documented CRS. Keep the raw response and metadata.
3. Validate geometry, spatial coverage, NoData, units and terms. Reproject continuous soil properties bilinearly; use nearest neighbour for categorical classes.

### LULC and NDVI

1. In Bhuvan, choose a dated LULC product, complete any required account/request process and save its original class legend and metadata. Use nearest-neighbour resampling for classes.
2. Recover SOI status survey dates before choosing NDVI dates. In Copernicus Browser, select Sentinel-2 Level-2A scenes in a predeclared season, record tile/date/cloud metadata, make a cloud-masked seasonal median, calculate NDVI from valid B8 and B4 pixels, and validate the range −1 to 1 before bilinear reprojection.

### Rainfall

1. On a host where `data.chc.ucsb.edu` resolves, run `python src/features/step25_integrate_chirps_rainfall.py` from the project root.
2. Accept the `_v2` rasters and `final_groundwater_features_v3_rainfall.csv` only when all **6,277** existing rows have valid rainfall values.
3. For an IMD alternative, start at `https://www.imdpune.gov.in/cmpg/Realtimedata/Rainfall/Rain_Download.html` and document period, grid resolution, units, CRS, terms and analysis method before comparison with CHIRPS.

## Effects of any accepted future feature change

An accepted layer requires a new versioned feature table and an explicitly named leakage-safe raster stack. The present weights and maps cannot be relabelled as using it. Rebuild and evaluate, under the same no-leakage spatial protocol:

| Affected evidence | Existing implementation/output |
|---|---|
| Feature table and stack | `src/features/build_final_feature_dataset.py`, `src/features/build_cnn_8band_stack.py` |
| RF and DNN | `src/models/step17_run_cv.py`, `src/models/step17_common.py`, OOF predictions and metrics |
| CNN, QI-CNN and random-search control | `src/models/step17_cnn_final.py`, `src/models/step17_run_qi_cnn.py`, configurations, weights and OOF metrics |
| CGWB depth regression | `src/models/cgwb_depth_experiment.py` and its separate repeated spatial-CV output |
| Sensitivity, uncertainty and maps | `src/validation/step21_sensitivity.py`, `src/validation/step21_uncertainty.py`, `src/visualization/step17_final_map.py`, Step 22 GIS outputs |

## Exact Step 25 starting point

Run the corrected CHIRPS script on a network-enabled workstation and accept output only if its complete-coverage gate succeeds. Then obtain an authenticated NGDR geology/lithology package with saved metadata. Only after both data-QA decisions should a Step 26 feature-set rebuild be scheduled.
