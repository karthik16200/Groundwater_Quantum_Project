# DATA SOURCES

Status: **updated through Step 25** — a CHIRPS v3 rainfall draft was retrieved but failed coverage QA and is excluded from the feature set. The other listed sources remain candidates until data are actually obtained and validated. Links and portal conditions must be re-verified at acquisition time.

| Parameter | Candidate Source(s) | Typical Format | Notes |
|---|---|---|---|
| District boundary | Survey of India / Bhuvan (NRSC/ISRO) / GADM (fallback) | Shapefile | GADM is not an official Indian government source — flag if used |
| Elevation (DEM) | Bhoonidhi (NRSC) CartoDEM, or SRTM 30m (USGS/CGIAR) | GeoTIFF | CartoDEM is India-specific and higher resolution where available |
| Slope | Derived from DEM | GeoTIFF (derived) | Computed in `src/gis/`, not downloaded directly |
| Rainfall | IMD gridded rainfall data, or CHIRPS | NetCDF / GeoTIFF | IMD is the authoritative source for India |
| Soil | NBSS&LUP soil maps, FAO Harmonized World Soil Database, or SoilGrids | Shapefile / GeoTIFF | Prefer NBSS&LUP for India-specific classification if accessible |
| Geology / Lithology | Bhukosh (GSI - Geological Survey of India) | Shapefile | Authoritative for India |
| Land Use / Land Cover | Bhuvan LULC (NRSC), or ESA WorldCover / Sentinel-2 derived | GeoTIFF | Bhuvan preferred for India-specific classification |
| Drainage network | Bhuvan, or derived from DEM (flow accumulation) | Shapefile / derived | Derived version used to cross-check the official layer if both available |
| Lineaments | Bhukosh (GSI), or manually digitized from satellite/geological maps | Shapefile | May require manual digitization — flag effort required |
| NDVI | Derived from Sentinel-2 (Copernicus) or Landsat (USGS EarthExplorer) imagery | GeoTIFF (derived) | Requires imagery download first |
| Groundwater level/depth | India-WRIS / CGWB (Central Ground Water Board) | CSV / Shapefile | Authoritative for India; this is the target/label data, must be real observations |
| Population density | WorldPop, or Census of India | GeoTIFF / CSV | Census of India preferred for India-specific accuracy |
| Industrial / pollution sources | State Pollution Control Board (APPCB for Andhra Pradesh), if publicly available | CSV / point data | May be difficult to obtain publicly; document as missing if unavailable rather than fabricating |
| Distance from drainage/lineaments/pollution sources | Derived (GIS distance/buffer analysis) | GeoTIFF (derived) | Computed once base layers exist |

## Access Constraint Recorded in Step 1

This sandbox execution environment can only reach software-package
registries (PyPI, npm, GitHub, Ubuntu package mirrors, etc.), not the
data portals above (Bhuvan, USGS EarthExplorer, SoilGrids, WorldClim,
Copernicus Land Monitoring all returned HTTP 403 when tested). Actual
downloading of the datasets in this table will need to happen on a
machine with normal internet access — see `MISSING_DATA.md` for the
plan.

## Step 3 validation status

Every dataset above marked as obtained in `data/DATA_INVENTORY.csv`
has been opened and validated (not just metadata-checked) as of
Step 3. Full results: `results/data/data_validation.csv` and
`reports/data_validation_report.md`. Summary: 0 invalid, 0 datasets
requiring manual action, 2 non-blocking warnings (both explained -
see the report), boundary geometry "hole" investigated and confirmed
as real neighbouring-district geography rather than a defect.

## Step 12 audit note

The "Drainage network" entry's status was corrected in
`data/DATA_INVENTORY.csv` this audit: the real SOI vector's confirmed
zero-coverage result (a genuine finding, not a gap) is unchanged, but
the DEM-derived proxy that has been in active use since Step 5 was
previously not reflected in that row's "Downloaded" field. Fixed -
see `PROJECT_SCIENTIFIC_AUDIT.md` Step 2 for detail. All original
source archives now have SHA-256 checksums recorded (3 of 4 folders
were missing them prior to this audit - generated and added).

## Step 13 addition: real CGWB groundwater depth data

Added `data/external/cgwb_craigdsouza_original/` (source:
github.com/craigdsouza/cgwb, itself sourced from CGWB by email per
that repo's own documentation - see `PROVENANCE.md` in that folder for
the full chain). 201 real monitoring stations in Anantapur, 5,755
quarterly depth-to-water readings, 1996-2017. This is the first real
groundwater level/depth data this project has ever had.

## Step 15 addition: lineament data lead (not yet obtained)

Identified via web search: "Lineament Features of Karnataka and Andhra
Pradesh," hosted on `aikosh.indiaai.gov.in` (India AI data portal),
sourced from GSI/NGDR (National Geoscience Data Repository) structural
lineament mapping, filename pattern `lineament_250k_ngdr` (~1:250,000
scale), explicitly covering Andhra Pradesh. **Not downloaded**: this
host is outside the sandbox's network allowlist (only `github.com` and
package-registry domains are reachable), and the portal's own file
listing states a preview requires a registered user, so full open
access is not guaranteed even from a normal internet connection.
Recorded in `data/DATA_INVENTORY.csv` as the strongest concrete lead
found to date for the lineament layer. See
`STEP15_FINAL_GIS_INTEGRATION_REPORT.md` for the full search record
across all six still-missing layers (rainfall, soil, geology, LULC,
NDVI, lineaments).

## Step 19 addition: rainfall + NDVI lead (not obtained) and empirical network test

Identified via web search: `Chronos19/IndianMonsoon_ENSO_Impact`
(Hugging Face, MIT license), which bundles real CHIRPS India 5 km
rainfall GeoTIFFs and MODIS-derived NDVI GeoTIFFs ("state/regional
buckets"), 1.17 GB total, 124 downloads/month — a genuinely open,
no-registration archive, unlike the Step 15/18 `aikosh.indiaai.gov.in`
leads. **Not obtained**: `huggingface.co` is outside this sandbox's
network allowlist. This was confirmed empirically this step rather than
assumed:

```
curl -I https://huggingface.co           -> 403 host_not_allowed
curl -I https://esdac.jrc.ec.europa.eu/  -> 403 host_not_allowed
curl -I https://nbsslup.icar.gov.in/     -> unreachable
```

`esdac.jrc.ec.europa.eu` (European Soil Data Centre) also surfaced a
no-registration archive of scanned NBSS&LUP district soil maps
(EUDASM) for India, including other Indian districts — same network
block applies; an Anantapur-specific sheet was not confirmed to exist
in the time available. See `STEP19_DATA_INTEGRATION_REPORT.md` for the
full search record and materiality assessment across all 6 missing
layers.


## Step 25 rainfall retrieval and quality gate

Anantapur-window values were retrieved from the CHIRPS v3 final monthly global COG archive (Climate Hazards Center, UCSB, with USGS EROS/FEWS NET collaboration): https://data.chc.ucsb.edu/products/CHIRPS/v3.0/monthly/global/cogs/. The first pass made a 1998-2016 mean of monthly precipitation totals. It was correctly aligned to the shared EPSG:32643 90 m grid, but the native clip was made too early. As a result, 423 of 6,277 existing feature rows sample NoData. The raw draft, its source URLs and the failed-coverage evidence are preserved in `data/external/chirps_v3/STEP25_CHIRPS_PROVENANCE.json` and `STEP25_DATA_IMPROVEMENT_REPORT.md`; no versioned feature table was accepted and no model input changed.

The corrective script `src/features/step25_integrate_chirps_rainfall.py` reads an expanded CHIRPS source window, clips only after reprojection and rejects incomplete point coverage. Its retry attempt could not resolve the public CHIRPS host in this execution environment, so it did not produce an output. GSI geology/lithology and lineament acquisition remains manual: NGDR/Bhukosh requires sign-up and OTP/CAPTCHA verification. Bhuvan data-download modules can require a registered account and purpose/MOU request. Those requirements were not bypassed. SoilGrids regional WCS requests returned transient HTTP 502/503 responses, so no soil raster was integrated. Exact URLs and continuation steps are in `STEP25_DATA_IMPROVEMENT_REPORT.md`.
