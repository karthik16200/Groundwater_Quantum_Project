# Dataset Acquisition Report - Step 2

**Study area:** Anantapur District, Andhra Pradesh, India
**Full row-by-row detail:** `data/DATA_INVENTORY.csv`
**Current gap list:** `MISSING_DATA.md`

## 1. What this step actually did

Rather than only listing websites, this step attempted **real
downloads** wherever the sandbox's network configuration allowed it,
verified every source's publisher/description/coverage/format/CRS/
license before using it, and validated each downloaded dataset
spatially (or, for tabular data, cross-referentially) against
independently-sourced layers already in the project. Nothing below is
simulated, estimated, or fabricated - every number in this report
comes from a file that was actually opened, computed, and inspected.

## 2. Network constraint (re-confirmed again this pass)

This sandbox can only reach a fixed allow-list of domains: software
registries and GitHub's own first-party infrastructure (`github.com`,
`raw.githubusercontent.com`, `codeload.github.com`, `api.github.com`,
`release-assets.githubusercontent.com`). Direct tests against the
official Indian government / international science portals below all
returned **HTTP 403 (blocked)**, including GitHub Pages sites
(`*.github.io`), which are a *different* domain from `github.com`
itself and are NOT on the allow-list:

`bhukosh.gsi.gov.in`, `indiawris.gov.in`, `data.gov.in`,
`opentopography.org`, `cgwb.gov.in`, `mausam.imd.gov.in`,
`bhuvan.nrsc.gov.in`, `earthexplorer.usgs.gov`, `srtm.csi.cgiar.org`,
`power.larc.nasa.gov`, `soilgrids.org`, `worldclim.org`,
`land.copernicus.eu`, `yashveeeeeeer.github.io`

This means the *primary* official channels for rainfall, soil,
geology, LULC, NDVI-source imagery, and CGWB groundwater-level data
still cannot be reached from inside this environment. Those datasets
remain correctly listed as missing in `MISSING_DATA.md`.

**What GitHub's own infrastructure made possible this pass:** several
legitimate, government-sourced datasets are re-hosted as raw files or
release assets directly on `github.com`/`raw.githubusercontent.com`,
which the sandbox CAN reach:

- A pan-India Census-2011 district boundary shapefile (DataMeet)
- Original CGIAR-CSI SRTM elevation tiles, stored as tracked files in
  a public repository (`dilawar/map-india-center`)
- Survey of India well/tube-well/drainage point-and-line layers and
  India-WRIS surface waterbody polygons, republished with attribution
  (`ramSeraph/indian_water_features`)
- Scraped, government-sourced Census 2011 Primary Census Abstract
  tables (`pigshell/india-census-2011`, MIT licensed)

Where such a republished layer traces back to an official source with
honored attribution/license terms, it was used as a real, verifiable
substitute channel for the same underlying government data - not a
"random website with downloadable files."

## 3. Datasets actually obtained and verified (7)

| # | Dataset | Real source | What was verified |
|---|---|---|---|
| 1 | Anantapur District Boundary | DataMeet Community, derived from Survey of India / Census 2011 (`datameet/maps`) | Extracted the single Anantapur record (censuscode 553), area = **19,274.6 km2** vs. official **19,130 km2** (0.75% difference, confirmed independently this pass via the Census PCA file's own Area field - see #7) |
| 2 | SOI Wells (points) | Survey of India, via `ramSeraph/indian_water_features` | 14,538 points; **14,499 / 14,538 (99.7%)** fall inside the boundary polygon (re-verified this pass with an independent `within()` spatial test) |
| 3 | SOI Tube Wells (points) | Survey of India, same release | 9,830 points; **9,810 / 9,830 (99.8%)** inside the boundary (re-verified) |
| 4 | WRIS Surface Waterbodies | India-WRIS / NWIC, same GitHub project | 1,972 polygons, ~63,020 ha (~3.3% of the district) |
| 5 | **Elevation / DEM (new this pass)** | CGIAR-CSI SRTM 90 m, raw tiles from `dilawar/map-india-center` | 2 tiles (`srtm_52_09.zip`, `srtm_52_10.zip`) fetched as individual git blobs (52 MB total, not a full repo clone), verified as valid ZIP/GeoTIFF, mosaicked, clipped to the boundary: **210-1097 m elevation, mean 483 m** - consistent with the Deccan Plateau terrain and known hill ranges in this district |
| 6 | **Slope (new this pass, derived)** | Computed from #5 | `numpy.gradient` on the UTM 44N-reprojected DEM: **0-42.5 deg, mean 2.48 deg, median 1.15 deg** - a mostly flat plateau with steep hill edges, matching the DEM visually (see `figures/gis/Anantapur_DEM_and_Slope.png`) |
| 7 | **Population, 2011 Census (new this pass)** | Census of India Primary Census Abstract, via `pigshell/india-census-2011` | District code 553 (State 28) matches the boundary layer's own census code, cross-confirming both sources. **Total population 4,081,148** (M 2,064,495 / F 2,016,653), **968,160 households**. The file's own Area field = **19,130.00 km2**, independently confirming the official-area figure already flagged as a discrepancy against the community boundary polygon. District-average density computed as **213.3 persons/km2** |

All spatial layers continue to cross-validate against each other at
>98% agreement despite coming from unrelated projects/organizations -
strong evidence the underlying coordinates and attribution are sound.

## 4. A genuine negative result (carried over, still valid)

`SOI_Drains.geojsonl.7z` was downloaded and inspected (16,791 pan-India
line features); an independent spatial intersection against the
Anantapur boundary polygon found **zero** features actually inside
the district. Recorded as a real, verified gap, not fabricated.
Documented fallback: derive drainage density from the DEM (flow
accumulation) - now feasible since a real DEM has been obtained this
pass.

## 5. A QA item worth flagging

Plotting the DEM against the boundary polygon shows the boundary has
a small interior gap ("hole"). It does not change the validity of the
>98% inside-boundary spatial checks already performed, but it should
be inspected and, if it is a digitization artifact rather than a real
enclave, cleaned before final cartographic output. Logged in
`MISSING_DATA.md` as a QA item, not a data gap.

## 6. Datasets still not obtainable from this sandbox (10)

Elevation, slope, and population moved from "missing" to "obtained"
this pass. What remains genuinely blocked by network configuration:
rainfall (IMD), soil (NBSS&LUP/SoilGrids), geology/lithology (GSI
Bhukosh), LULC (Bhuvan), lineaments (GSI Bhukosh), NDVI-source imagery
(Sentinel-2/Landsat), **groundwater level/depth (CGWB/India-WRIS -
the target variable, most critical remaining gap)**, gridded/
sub-district population density (have district total only),
agricultural land, and industrial/pollution source locations. Full
detail and candidate sources for each are in `data/DATA_INVENTORY.csv`.

## 7. What changed in the project this pass

- `gis/rasters/Anantapur_DEM_SRTM90m.tif` (WGS84) and
  `Anantapur_DEM_SRTM90m_UTM44N.tif` (UTM 44N) - new
- `gis/rasters/Anantapur_Slope_degrees.tif` - new
- `figures/gis/Anantapur_DEM_and_Slope.png` - new
- `data/external/srtm_cgiar_original/` - original SRTM zip tiles, unmodified, with SHA-256 checksums
- `data/processed/Anantapur_Census2011_PCA_Total.csv` - new
- `data/external/pigshell_census2011_original/` - original pan-India census CSVs, unmodified, with SHA-256 checksums
- `data/DATA_INVENTORY.csv` - updated (18 rows: 7 obtained, 1 investigated-negative, 10 missing)
- `MISSING_DATA.md`, `PROJECT_STATUS.md` - updated
- Removed a duplicate boundary extraction (`Anantapur_District_2011Census.*`) that was redundant with the existing `Anantapur_District_Boundary.*`

## 8. Next step

Model training has **not** begun (per instructions). The next step is
either (a) continuing acquisition on a machine with full internet
access for the remaining 10 datasets - starting with groundwater
level/depth as the target variable, since rainfall/soil/geology/LULC
now depend on portals this sandbox cannot reach - or (b) beginning
feature engineering / exploratory analysis with the 7 real layers now
in hand. Your call.
