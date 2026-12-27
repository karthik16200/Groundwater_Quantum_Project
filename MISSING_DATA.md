# MISSING DATA

This file is the single source of truth for "what real data do we NOT
have yet." Nothing in this project claims a result depends on any
item still listed here as missing. Full source-by-source detail is in
`data/DATA_INVENTORY.csv` and `reports/dataset_acquisition_report.md`.

## Obtained and verified

- [x] Anantapur District boundary — DataMeet/Survey of India/Census 2011 derived (`gis/boundaries/`)
- [x] Elevation / DEM — CGIAR-CSI SRTM 90m (`gis/rasters/Anantapur_DEM_SRTM90m.tif`, `..._UTM44N.tif`)
- [x] Slope — derived from the DEM above (`gis/rasters/Anantapur_Slope_degrees.tif`)
- [x] Well locations (point) — Survey of India, 14,538 points (`data/groundwater/Anantapur_SOI_Wells.geojson`)
- [x] Tube-well locations (point) — Survey of India, 9,830 points (`data/groundwater/Anantapur_SOI_Tube_Wells.geojson`)
- [x] Surface water bodies (tanks/ponds/lakes) — India-WRIS, 1,972 polygons (`gis/vectors/Anantapur_WRIS_Waterbodies.geojson`)
- [x] Population (district total, 2011 Census) — Census of India PCA, 4,081,148 persons, 968,160 households, official area 19,130 km2 (`data/processed/Anantapur_Census2011_PCA_Total.csv`)

Note: the well/tube-well layers are **locations only** (from Survey of
India topographic sheets) - not CGWB water-level/depth measurements;
they support a well-density feature, not the target variable. The
population figure is a single **district-level** total, not yet a
gridded density surface.

## Additional evidence and qualification (Steps 13, 25 and 30)

The project contains 5,755 depth-to-water readings from 201 stations, May 1996–January 2017, in metres below ground level. The source is a research re-publication whose provenance says its author received the data from CGWB by email; the original agency email/package was not independently inspected. This panel is used only for separate measured-depth regression and temporal analysis, not as truth labels for the potential map.

Step 25 retrieved real CHIRPS v3 monthly source windows and created a draft mean-rainfall raster/table. Coverage QA found 423 NoData rows of 6,277 sample rows, so that draft is retained for provenance but is excluded from the accepted feature table, all models and the final map. Step 30 confirms the climatology cannot be time-matched to individual CGWB readings. It does not count as an accepted rainfall predictor.

The independently measured groundwater-potential inventory needed to validate the district map remains missing. Do not substitute the PERENNIAL/DRY well-status proxy or the depth time series for that independent validation target.
## Investigated with a genuine negative result

- [ ] Drainage network - `SOI_Drains.geojsonl.7z` (Survey of India,
  same GitHub source as the wells above) was downloaded and checked
  spatially against the district boundary: **zero** of its 16,791
  pan-India features fall inside Anantapur District. This SOI
  digitization does not cover this district. Not substituted with a
  fabricated layer. Fallback: derive drainage density from the DEM
  (flow accumulation, e.g. via `richdem` or GRASS `r.watershed`) -
  now feasible since a real DEM has been obtained.

## Still missing - network-blocked from this sandbox

Confirmed HTTP 403 (blocked) when tested directly from this sandbox:
`bhukosh.gsi.gov.in`, `indiawris.gov.in`, `data.gov.in`,
`opentopography.org`, `cgwb.gov.in`, `mausam.imd.gov.in`,
`bhuvan.nrsc.gov.in`, `earthexplorer.usgs.gov`, `srtm.csi.cgiar.org`,
`power.larc.nasa.gov`, `soilgrids.org`, `worldclim.org`,
`land.copernicus.eu`, `*.github.io` (e.g. `yashveeeeeeer.github.io`).
This sandbox can only reach software-package registries and GitHub's
own first-party infrastructure (`github.com`, `raw.githubusercontent.com`,
`codeload.github.com`, `api.github.com`, `release-assets.githubusercontent.com`)
- a fixed network configuration, not a judgment about the sources.
Several real government datasets (boundary, DEM, wells, waterbodies,
census) turned out to be legitimately re-hosted on `github.com` by
community projects (DataMeet, ramSeraph/indianopenmaps, pigshell) with
clear attribution, which is how the items above were actually obtained
despite the block on the primary portals.

- [ ] Rainfall data (IMD gridded) - IMD's own portal is blocked; a
  GitHub-hosted mirror was not located in this pass (worth another
  search attempt before assuming it must come from the user's machine)
- [ ] Soil map (NBSS&LUP or SoilGrids)
- [ ] Geology / lithology map (GSI Bhukosh)
- [ ] Land Use / Land Cover (Bhuvan)
- [ ] Lineament map (GSI Bhukosh; may need manual digitization as fallback)
- [ ] Satellite imagery for NDVI derivation (Sentinel-2 / Landsat)
- [ ] Additional official India-WRIS/WIMS groundwater-level export: the portal route was not obtained in this environment. This is distinct from the 5,755-reading, 201-station CGWB-republished depth series already present and analyzed under Steps 13, 26 and 30. The existing series supports a separate depth-regression and temporal-analysis task; it is not a direct groundwater-potential label or independent validation of the map.
- [ ] Gridded/sub-district population density (have district total only; WorldPop or Census sub-district tables would refine this)
- [ ] Agricultural land (Bhuvan LULC agriculture class, or Ministry of Agriculture statistics)
- [ ] Industrial areas (APPCB - not yet tested for reachability; may be difficult even with normal internet access)
- [ ] Waste/pollution source locations (APPCB / Urban Local Bodies - same caveat)

## Geometry note from Step 2 - RESOLVED in Step 3 validation

The DataMeet boundary polygon for Anantapur showed an apparent
interior gap when plotted against the DEM. Step 3 validation checked
this directly: the polygon has **zero interior rings** (confirmed via
`shapely` - `len(geometry.interiors) == 0`), so it is not a
topological hole/digitization defect. Querying the source pan-India
district layer at the gap's coordinates identifies it as **Tumkur
District, Karnataka** - i.e. the "gap" is real geography: a
neighbouring state's district legitimately notches into Anantapur's
true (concave) shape. No action needed.

## How this will be resolved

1. Everything still listed above needs to happen on a machine with
   normal internet access - most likely yours. `data/DATA_INVENTORY.csv`
   has the exact URL, expected format, resolution, and license for each
   item obtained so far, and candidate sources for what remains.
2. Priority order: obtain independently measured, geographically distributed groundwater-potential validation observations first. Then qualify rainfall, geology/lithology and soil, followed by LULC, NDVI and lineaments, using the Step 25 provenance and coverage gates. The existing CGWB depth panel remains a separate regression/temporal target and is not independent map validation. Agriculture/industrial/pollution and a
   gridded population surface were vulnerability-side items and are no
   longer part of this project's scope (see `PROJECT_SCOPE_FINAL.md`);
   they are not needed for groundwater-potential mapping and are not
   listed as priorities here.
3. Downloaded files get placed in `data/raw/` or `data/external/` per
   the existing convention and logged in `data/DATA_INVENTORY.csv`
   with the real source and date.
4. If a specific dataset genuinely cannot be obtained after a real
   attempt (as already happened with drainage), it stays listed here
   as missing and is either dropped from the feature set (documented
   in `PROJECT_STATUS.md` -> Scientific Decisions) or a scientifically
   justified substitute is used and named explicitly - never a
   fabricated stand-in.

## Step 12 audit confirmation

Re-searched the entire project recursively (every CSV/XLSX/SHP/GPKG/
GeoJSON/TIFF/JSON file) rather than trusting this file. **All items
listed above as missing are confirmed still missing** - no dataset
was found elsewhere in the project that this file had failed to
record. No redownload was performed for anything already present
(drainage was re-classified, not redownloaded - see DATA_INVENTORY.csv
Notes for that row). Full audit trail: PROJECT_SCIENTIFIC_AUDIT.md.

## Step 13 acquisition: Groundwater level/depth - RESOLVED (partially)

Real CGWB depth-to-water-level data was found and integrated this
step (201 real monitoring stations in Anantapur, 5,755 quarterly
readings, 1996-2017), re-published on GitHub by a researcher who
obtained it directly from CGWB by email (the primary CGWB/India-WRIS
portals themselves remain blocked from this sandbox - this is a
legitimate secondary republication, not a workaround of any access
control). See `data/DATA_INVENTORY.csv` and `TARGET_METHODOLOGY.md`
for full detail, including the honest (negative) regression result
this unlocked.

**Still missing after this acquisition attempt:** rainfall, soil,
geology/lithology, LULC, NDVI, lineaments, groundwater contamination/
quality, agricultural land, industrial/pollution sources, gridded
population density. A renewed GitHub-hosted-mirror search this step
found real soil (FAO-UNESCO DSMW) and LULC (ESA WorldCover) references
in the `yashveeeeeeer/india-geodata` catalog, but confirmed those
specific two items are **hosted externally** by that repo (links out
to the original blocked provider, not re-published on GitHub itself) -
so they remain genuinely unobtainable from this sandbox. A real,
gridded 2020 WorldPop population-density file was also located in
that same catalog (~370MB, under its "Remote Sensing" release) but was
not downloaded this step due to time/priority trade-offs against the
much higher-value CGWB acquisition - flagged here as a concrete,
findable target for a future session rather than left unlisted.

## Step 15 re-verification and renewed search

Every dataset listed above as "Obtained and verified" was re-opened
directly this step (`rasterio`/`geopandas`, not documentation review)
and confirmed present, valid, and correctly aligned - see
`STEP15_FINAL_GIS_INTEGRATION_REPORT.md` for the full check.

A renewed search for the six still-missing layers (rainfall, soil,
geology, LULC, NDVI, lineaments) found no new GitHub-hosted static
mirror for rainfall, soil, geology, LULC, or NDVI - only tools that
fetch live from already-blocked portals, or tabular/non-spatial
statistics not usable as a raster/vector feature. **One new concrete
lead for lineaments:** "Lineament Features of Karnataka and Andhra
Pradesh" (`aikosh.indiaai.gov.in`, GSI/NGDR-derived,
`lineament_250k_ngdr`, ~1:250,000). Not obtained this step -
`aikosh.indiaai.gov.in` is outside this sandbox's network allowlist,
and the portal's own listing indicates a registered-user login may be
needed regardless. Logged in `data/DATA_INVENTORY.csv`.

**Still missing after Step 15, unchanged:** rainfall, soil,
geology/lithology, LULC, NDVI, lineaments (lineaments now has a named
candidate source to try first on a machine with full internet access).

## Step 19 renewed search

Re-searched all 6 missing layers with new angles. No existing file was
re-downloaded (nothing needed it). Found one genuinely better lead than
any prior step: `Chronos19/IndianMonsoon_ENSO_Impact` (Hugging Face,
MIT, no login) bundles real CHIRPS rainfall and MODIS NDVI GeoTIFFs for
India. **Not obtained** - `huggingface.co` is outside this sandbox's
network allowlist, confirmed by a direct `curl` test (403
`host_not_allowed`), not assumed. An ESDAC archive of no-registration
scanned NBSS&LUP soil maps was also found, same network block applies.
The `aikosh.indiaai.gov.in` geology/lineament leads (Steps 15/18) remain
registration-gated, unchanged - not bypassed.

**Materiality judgment (Step 19):** the rainfall+NDVI lead is now the
single highest-priority item to pursue on a machine with full internet
access - more valuable than the registration-gated geology/lineament
leads, since it requires no account, only network access this sandbox
lacks. LULC remains deprioritized: the only Anantapur-specific material
found (APSAC watershed reports) is sub-watershed-scale PDF imagery, not
usable district-wide GIS data even if fully reachable.

**Still missing after Step 19, unchanged:** rainfall, soil,
geology/lithology, LULC, NDVI, lineaments. Full search record:
`STEP19_DATA_INTEGRATION_REPORT.md`.


## Step 25 current data status (supersedes the older Step 19 six-layer status)

- **Rainfall: still missing as a model-ready feature.** A genuine CHIRPS v3 1998-2016 retrieval produced a preserved draft, but 423 of 6,277 feature rows are NoData because its first native clip occurred before reprojection. The draft is excluded; `final_groundwater_features_v2.csv` remains the final feature table. The corrective retrieval script has a complete-coverage gate and must be rerun when the CHIRPS host is reachable. IMD gridded rainfall was not downloaded. The SOI PERENNIAL/DRY survey dates are unknown, so even an accepted long-term CHIRPS layer is not contemporaneous validation evidence for that proxy.
- **Geology/lithology: still missing.** GSI/NGDR requests a registered account, OTP and CAPTCHA; manual acquisition required.
- **Soil: still missing.** SoilGrids WCS was available for metadata inspection, but regional GetCoverage requests returned HTTP 502/503 during Step 25; no raster was obtained.
- **LULC: still missing.** Bhuvan Get Data offers dated products; district-specific downloadable coverage and terms need confirmation through the portal.
- **NDVI: still missing.** Requires a temporally justified Sentinel-2/Landsat composite and cloud handling; no target-consistent observation period is available for the SOI status labels.
- **Lineaments: still missing.** GSI/NGDR registered account/OTP/CAPTCHA access required.

No missing layer was fabricated. See `STEP25_DATA_IMPROVEMENT_REPORT.md` for verified source metadata, access URLs, manual steps and processing limits.

## Step 30 — temporal rainfall matching
The available CHIRPS product in this project is a single 1998–2016 mean-annual climatology raster, not a year/month time series. It has valid point samples at 199 of the 201 CGWB station coordinates, but zero rainfall records matched to individual CGWB observation dates. It was not used for temporal correlation, forecasting, or causal analysis. The rejected Step 25 feature-table draft still contains 423 NoData rows and remains excluded from modelling. A valid temporal analysis requires actual date-specific rainfall series, source provenance and time/location alignment.


