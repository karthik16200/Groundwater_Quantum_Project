# Data Validation Report - Step 3

**Study area:** Anantapur District, Andhra Pradesh, India
**Full per-dataset detail:** `results/data/data_validation.csv`
**Coverage figure:** `figures/gis/data_coverage.png`

## 1. What this step actually did

Every dataset currently marked "Downloaded: Yes" in
`data/DATA_INVENTORY.csv` was **opened and read** (not just checked
for existence) using `rasterio` (rasters) and `geopandas`/`pandas`
(vectors/tabular), and real statistics were computed from the actual
pixel/feature/row data. Validation code lives in `src/validation/`
(`validate_rasters.py`, `validate_vectors.py`, `validate_groundwater.py`)
so it can be re-run identically once more datasets are added.

## 2. Raster validation results

| File | CRS | Size | Resolution | Min | Max | Mean | Std | % NoData | Status |
|---|---|---|---|---|---|---|---|---|---|
| Anantapur_DEM_SRTM90m.tif | EPSG:4326 | 2054x1859 | ~0.00083 deg (~90m) | 210 m | 1097 m | 483.1 m | 127.4 | 39.2% | VALID |
| Anantapur_DEM_SRTM90m_UTM44N.tif | EPSG:32644 | 2081x1937 | 90 m | 211 m | 1091 m | 483.3 m | 127.3 | 41.0% | VALID |
| Anantapur_Slope_degrees.tif | EPSG:32644 | 2081x1937 | 90 m | 0 deg | 42.48 deg | 2.48 deg | 3.97 | 41.3% | VALID (warning) |

**No corrupted or empty rasters.** All three opened cleanly, have a
sensible CRS, and their value ranges are plausible for this terrain
(a semi-arid plateau district with scattered hill ranges reaching
just over 1000 m).

**% NoData (~39-41%) is expected, not a defect:** each raster is
stored as a rectangular array clipped to the district boundary: pixels
outside the (concave, irregularly-shaped) polygon but inside its
bounding rectangle are legitimately NoData. This was checked against
the boundary geometry (see section 4) rather than assumed.

**Slope warning explained:** 6,329 pixels (0.3% of valid pixels) have
a z-score > 6. This is expected for a slope layer, which is
right-skewed by nature (most of a plateau is nearly flat; a small
fraction of pixels sit on steep hill edges reaching up to 42.5 deg).
This is a real statistical property of real terrain, not a data
error - confirmed by cross-checking against the DEM figure, where the
same locations correspond visually to the district's actual hill
ranges.

## 3. Vector validation results

| File | Geometry | Features | CRS | Invalid geoms | Duplicate geoms | Status |
|---|---|---|---|---|---|---|
| Anantapur_District_Boundary.shp | Polygon | 1 | EPSG:4326 | 0 | 0 | VALID |
| Anantapur_SOI_Wells.geojson | Point | 14,538 | EPSG:4326 | 0 | 0 | VALID |
| Anantapur_SOI_Tube_Wells.geojson | Point | 9,830 | EPSG:4326 | 0 | 0 | VALID |
| Anantapur_WRIS_Waterbodies.geojson | Polygon | 1,972 | EPSG:4326 | 0 | 0 | VALID |

**Zero invalid or duplicate geometries found across all four vector
layers.** No geometry repair or deduplication was necessary this pass
(the "automatic correction" step in section 6 explains what this
means in practice).

**Missing attributes found (not geometry problems, just sparse
fields):** `svy_date` is 100% empty in both well layers (see section
4); the WRIS waterbody layer has several optional fields
(`wbname`, `wims_station_code`, `river_uid`, `river_name`, etc.) empty
for 96-98% of features - expected, since most tanks/ponds are
unnamed/unmonitored in the source data, not an error.

## 4. Groundwater-specific validation

**Important scope note:** the only groundwater-related datasets
currently in the project are **well/tube-well LOCATIONS** digitized
from Survey of India topographic sheets. There is **no real CGWB/
India-WRIS water-level or depth time series** in the project yet
(see `MISSING_DATA.md`). The checklist items "units," "impossible
groundwater values," and "temporal distribution" require a
level/depth/date field that does not exist in this data - reported
here as **not applicable**, not fabricated.

| Layer | Features | Invalid coords | Duplicate coords | Nearest-neighbour distance (median) | svy_date filled |
|---|---|---|---|---|---|
| SOI Wells | 14,538 | 0 | 0 | ~316 m | 0% |
| SOI Tube Wells | 9,830 | 0 | 0 | ~290 m | 0% |

- **Coordinates:** all points fall within a plausible India-wide
  envelope; none at (0,0) or otherwise invalid.
- **Duplicates:** zero exact-coordinate duplicates in either layer.
- **Spatial distribution:** median nearest-neighbour spacing of
  ~290-320 m is consistent with a dense, real topographic-sheet
  well census (not randomly scattered, not a uniform synthetic grid).
- **Dates:** the `svy_date` field exists in the schema but is empty
  for every single feature in both layers - the *original survey
  date was never actually populated by the source*, not lost by this
  project's processing.

## 5. Tabular (Census population) validation

`data/processed/Anantapur_Census2011_PCA_Total.csv` (1 row, 91
columns): all numeric fields parsed successfully; **TOT_M + TOT_F ==
TOT_P exactly** (2,064,495 + 2,016,653 = 4,081,148) and **M_LIT +
F_LIT == P_LIT exactly** - internal consistency checks that a
corrupted or mis-scraped row would very likely fail. No impossible
values (e.g. literate population does not exceed total population).

## 6. Boundary geometry - a Step 2 concern resolved, not a defect

Step 2 flagged an apparent "hole" in the district boundary as a QA
item. This step checked it directly: `shapely` reports the polygon
has **zero interior rings**, so it is not a topological hole or
digitization artifact. Querying the source pan-India district layer
at that location identifies it as **Tumkur District, Karnataka** - a
neighbouring state's district that legitimately notches into
Anantapur's real (concave) shape. This is genuine geography, visible
in the coverage figure below. No correction needed; the Step 2 note
is now resolved.

## 7. Automatic correction performed

Per the "never alter raw files, create processed copies" rule:

- **Geometry repair / deduplication:** not needed - zero invalid or
  duplicate geometries were found in any vector layer, so nothing was
  changed.
- **Metadata normalization performed:** the Census PCA CSV stores all
  fields as text (including numeric columns). A properly-typed
  processed copy was created at
  `data/processed/Anantapur_Census2011_PCA_Total_typed.csv` (numeric
  columns cast to numeric dtypes) for direct use in later analysis
  code, without touching the original scraped file or the first
  extracted copy.
- **Redownload of corrupted files:** not needed - no corrupted files
  were found.

## 8. Coverage figure

`figures/gis/data_coverage.png` overlays the DEM, district boundary,
waterbodies, wells, and tube wells on one map - generated from the
actual files, not illustrative/mock data. It visually confirms: dense,
spatially-realistic well coverage across the district; waterbodies
concentrated in low-lying areas as expected; and the Tumkur notch
discussed in section 6.

## 9. Summary

### VALID DATA
- Anantapur_DEM_SRTM90m.tif
- Anantapur_DEM_SRTM90m_UTM44N.tif
- Anantapur_District_Boundary.shp
- Anantapur_SOI_Wells.geojson
- Anantapur_SOI_Tube_Wells.geojson
- Anantapur_WRIS_Waterbodies.geojson
- Anantapur_Census2011_PCA_Total.csv (+ new typed copy)

### VALID DATA WITH WARNINGS (non-blocking, explained above)
- Anantapur_Slope_degrees.tif - statistically-expected outlier tail on a right-skewed terrain variable
- Anantapur_SOI_Wells.geojson / Anantapur_SOI_Tube_Wells.geojson - `svy_date` field present but 100% empty in the source; no level/depth/date data exists in these layers at all

### INVALID DATA
- None found.

### MISSING DATA
- Unchanged from Step 2 / `MISSING_DATA.md`: rainfall, soil, geology/lithology, LULC, lineaments, NDVI-source imagery, **CGWB groundwater level/depth (target variable)**, gridded/sub-district population density, agricultural land, industrial/pollution source locations.

### DATA REQUIRING MANUAL ACTION
- None outstanding. The one open QA item from Step 2 (the boundary "hole") was investigated and resolved in this step - no manual GIS cleanup is required.
