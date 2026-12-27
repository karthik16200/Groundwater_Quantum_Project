# STEP 15 — FINAL GIS DATA INTEGRATION REPORT

**Project:** Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential
**Study Area:** Anantapur District, Andhra Pradesh, India
**Scope:** Groundwater potential only (see `PROJECT_SCOPE_FINAL.md`) — no
vulnerability layer, index, or model is created or referenced as active
scope in this step.

This step did **not** delete, retrain, or restart anything. It re-verified
every existing GIS dataset directly (not from documentation alone),
searched in good faith for the datasets still missing, and recorded the
honest outcome of that search. **No CNN training and no model retraining
was performed in this step, per instructions.**

---

## 1. Existing datasets (re-verified this step, not assumed from prior docs)

### Rasters — `gis/derived/` (the 9 pixel-aligned potential-model features)

| Layer | File | CRS | Res. | Dimensions | NoData | Valid px / total |
|---|---|---|---|---|---|---|
| Elevation (DEM) | `Anantapur_DEM_90m_UTM43N.tif` | EPSG:32643 | 90 m | 2064×1909 | -9999 | 2,374,436 / 3,940,176 |
| Slope | `Anantapur_Slope_degrees_UTM43N.tif` | EPSG:32643 | 90 m | 2064×1909 | -9999 | 2,361,081 / 3,940,176 |
| Aspect | `Anantapur_Aspect_degrees_UTM43N.tif` | EPSG:32643 | 90 m | 2064×1909 | -9999 | 2,361,081 / 3,940,176 |
| Profile curvature | `Anantapur_ProfileCurvature_UTM43N.tif` | EPSG:32643 | 90 m | 2064×1909 | -9999 | 2,347,844 / 3,940,176 |
| TWI | `Anantapur_TWI_UTM43N.tif` | EPSG:32643 | 90 m | 2064×1909 | -9999 | 2,374,436 / 3,940,176 |
| Drainage density | `Anantapur_DrainageDensity_UTM43N.tif` | EPSG:32643 | 90 m | 2064×1909 | -9999 | 2,374,436 / 3,940,176 |
| Distance to drainage | `Anantapur_DistanceToDrainage_UTM43N.tif` | EPSG:32643 | 90 m | 2064×1909 | -9999 | 2,374,436 / 3,940,176 |
| Distance to waterbody | `Anantapur_DistanceToWaterbody_UTM43N.tif` | EPSG:32643 | 90 m | 2064×1909 | -9999 | 2,374,436 / 3,940,176 |
| Well density | `Anantapur_WellDensity_UTM43N.tif` | EPSG:32643 | 90 m | 2064×1909 | -9999 | 2,374,436 / 3,940,176 |

Also present: `Anantapur_DrainageNetwork_DEMderived_UTM43N.tif` (binary
stream mask, same grid — the raw network that `DrainageDensity` and
`DistanceToDrainage` are computed from) and two legacy/raw rasters in
`gis/rasters/` (`Anantapur_DEM_SRTM90m.tif` in EPSG:4326 and its
EPSG:32644 reprojection + slope — the pre-Step-5 originals, superseded
by the EPSG:32643 versions above but kept for provenance, not deleted).

**Verified directly with `rasterio` this step** (not assumed): all 9
feature rasters share **identical** CRS (EPSG:32643), resolution (90 m),
bounds, and dimensions (2064×1909) — checked pixel-for-pixel against
`gis/derived/common_grid_spec.json`. **Result: 9/9 pass.** This is the
same alignment a spatial CNN patch-extraction step will depend on
(Step 16), confirmed again rather than re-assumed from Step 12.

Value ranges are physically plausible for this terrain (elevation
212–1095 m, slope 0–40.5°, TWI 3.35–24.96, etc.) — no obviously invalid
values found.

### Vectors — `gis/vectors/`, `gis/derived/`, `gis/boundaries/`

| Layer | File | CRS | Features | Invalid geoms | Duplicate geoms |
|---|---|---|---|---|---|
| District boundary | `Anantapur_Boundary_UTM43N.gpkg` | EPSG:32643 | 1 | 0 | 0 |
| District boundary (WGS84 originals) | `Anantapur_District_Boundary.geojson`, `anantapur_boundary.gpkg` | EPSG:4326 | 1 | 0 | 0 |
| Wells (points) | `Anantapur_Wells_UTM43N_clipped.gpkg` | EPSG:32643 | 14,499 | 0 | 0 |
| Tube wells (points) | `Anantapur_TubeWells_UTM43N_clipped.gpkg` | EPSG:32643 | 9,810 | 0 | 0 |
| Waterbodies (polygons, clipped) | `Anantapur_Waterbodies_UTM43N_clipped.gpkg` | EPSG:32643 | 1,956 | 0 | 0 |
| Waterbodies (polygons, WGS84 original) | `Anantapur_WRIS_Waterbodies.geojson` | EPSG:4326 | 1,972 | 0 | 0 |

**Verified directly with `geopandas`/`shapely` this step:** every vector
layer has **zero invalid geometries and zero duplicate geometries**.
Field names inspected and consistent with prior audits (no schema
drift). The small difference in waterbody count (1,972 original vs.
1,956 clipped) reflects deliberate clipping to the district boundary,
not data loss.

### Tabular / point observations

| Dataset | File | Rows | Stations | Units | Temporal coverage |
|---|---|---|---|---|---|
| CGWB depth-to-water | `data/groundwater/Anantapur_CGWB_WaterLevel_long.csv` | 5,755 | 201 (`WLCODE`) | meters below ground level | May 1996 – Nov 2016 (quarterly) |

**Well-coordinates vs. groundwater-level observations — verified
distinct this step, as required:** the CGWB file's `LAT`/`LON`/`WLCODE`
columns identify **where** each monitoring station is; `quarter` and
`depth_to_water_m` are the **actual repeated measurements** taken at
that station over time (one station has many quarterly rows). This is
not the same object as the Survey-of-India `Wells`/`TubeWells` point
layers above, which record well **locations only** (no water-level
readings) and support the `well_density` feature, not the target.
`SITE_TYPE` values confirmed as `Dug Well` / `Bore Well` (station type,
not the PERENNIAL/DRY proxy target used elsewhere — a separate,
already-documented target; see `TARGET_METHODOLOGY.md`). Depth values
range from -0.7 m (a previously flagged, retained anomalous reading) to
71.01 m — original units and temporal information preserved unchanged
from Step 13; nothing was recomputed or altered this step.

### Population (context only, not a potential-model feature)

`data/processed/Anantapur_Census2011_PCA_Total.csv` — single
district-level total (4,081,148 persons), unchanged. Not part of the
groundwater-potential feature set (it was retained from the removed
vulnerability branch's data inventory, not the active model).

---

## 2. Newly obtained datasets this step

**None obtained.** One new **candidate source was identified** by
web search (see §3); it was not downloaded because it is not reachable
from this sandbox's network allowlist (see below), consistent with
every prior step's honestly-documented network limitation. No dataset
already present was re-downloaded, since none needed it.

---

## 3. Missing datasets — search attempted, honest result

This sandbox's outbound network is restricted to a fixed allowlist:
`github.com`, `raw.githubusercontent.com`, `codeload.github.com`,
`api.github.com`, `release-assets.githubusercontent.com`, and
package registries (`pypi.org`, `npmjs.com`, etc.). It cannot reach
`bhuvan.nrsc.gov.in`, `cgwb.gov.in`, `indiawris.gov.in`,
`bhukosh.gsi.gov.in`, `mausam.imd.gov.in`, `soilgrids.org`,
`aikosh.indiaai.gov.in`, `dataful.in`, or any cloud object storage
(e.g. AWS S3, where ESA WorldCover / Sentinel-2 COGs are hosted) — this
is a fixed environment configuration, not a judgment about the sources,
and it is unchanged since Step 1.

A real (non-container) web search was run this step for each missing
layer, looking specifically for a **GitHub-hosted static mirror**
(the same pattern that successfully produced the boundary, DEM, wells,
waterbodies, census, and CGWB depth data in earlier steps):

| Layer | Result |
|---|---|
| **Rainfall (IMD gridded)** | Only found: R/Python *tools* (`imdlib`, `imdR`) that download live from `imdpune.gov.in` at runtime — not a static pre-downloaded file on GitHub. `imdpune.gov.in` is itself blocked from this sandbox, so these tools cannot function here either. **Still missing.** |
| **Soil** | Found tabular, non-spatial soil-health statistics (`dataful.in`, ICAR/Ministry of Agriculture village-wise nutrient tables) and a district-level soil-moisture dataset (`aikosh.indiaai.gov.in`) — neither is a soil-type/permeability raster or vector suitable for a DRASTIC-style infiltration feature, and both hosts are unreachable from this sandbox regardless. **Still missing**, no change from Step 13's finding that SoilGrids/FAO-UNESCO DSMW are hosted externally. |
| **Geology/lithology** | No GitHub-hosted mirror found. GSI's own Bhukosh portal remains the primary source and remains blocked. **Still missing.** |
| **LULC** | No GitHub-hosted raster mirror found (one GitHub repo cited Bhuvan LULC as a data source but does not itself host the raster — it downloads from Bhuvan at runtime, which is blocked). **Still missing.** |
| **NDVI** | Requires Sentinel-2/Landsat imagery; no such imagery or a precomputed NDVI raster for this district was found hosted on GitHub itself (imagery of this size is normally distributed via cloud object storage, not git repositories, and that storage is outside this sandbox's allowlist). **Still missing.** |
| **Lineaments** | **One genuine, specific, government-sourced candidate found:** "Lineament Features of Karnataka and Andhra Pradesh" (`aikosh.indiaai.gov.in`, GSI/NGDR-derived, filename pattern `lineament_250k_ngdr`, ~1:250,000 scale) — explicitly covers Andhra Pradesh. **Not obtained**: the host is not on this sandbox's allowlist, and the portal's own listing indicates a registered-user login may be needed even with normal internet access. Logged in `data/DATA_INVENTORY.csv` as the strongest concrete lead to date for this layer. |

No fabricated substitute was created for any of these. Nothing here
changes any currently-reported model result.

---

## 4–7. Dataset sources / CRS / resolution / temporal coverage

Full per-dataset detail (source, URL, year, resolution, format, CRS,
license, processing notes) is maintained in `data/DATA_INVENTORY.csv`
(now 21 rows — the 20 from prior steps plus the Step 15 lineament-lead
row) and narrated in `DATA_SOURCES.md`. This report does not duplicate
that table; §1 above summarizes the CRS/resolution/temporal facts that
were **directly re-verified** this step, as distinct from facts merely
carried over from documentation.

---

## 8. Processing performed this step

- Installed `rasterio`, `geopandas`, `shapely`, `pyproj`, `fiona`
  (not previously in the sandbox) to perform direct verification rather
  than trusting prior written audits alone.
- Opened and inspected **all 13** raster files (CRS, bounds, resolution,
  dimensions, band count, dtype, NoData, min/max/mean of valid pixels).
- Opened and inspected **all 6** vector files (CRS, geometry validity,
  duplicate check, bounds, attribute schema).
- Directly re-verified the CGWB depth-to-water CSV's structure: station
  count, site types, depth range, temporal range, and the well-location
  vs. water-level-observation distinction.
- Ran a targeted web search for each of the 6 still-missing layers
  (rainfall, soil, geology, LULC, NDVI, lineaments), looking specifically
  for GitHub-hosted static data (the pattern that has worked before).
- Appended one new row to `data/DATA_INVENTORY.csv` for the lineament
  lead found.
- No raster was reprojected, resampled, or reclipped this step (all
  already met the common grid spec — verified, not redone). No vector
  was re-clipped (none had validity or duplicate issues).

## 9. Quality checks

| Check | Result |
|---|---|
| All 9 feature rasters share identical CRS/res/bounds/dimensions | **PASS** (9/9, verified against `common_grid_spec.json`) |
| All rasters have a declared, consistent NoData value | **PASS** (-9999 for all `gis/derived/` rasters) |
| Raster value ranges physically plausible | **PASS** (no negative elevations, no >360° aspect, no negative distances) |
| All vector geometries valid | **PASS** (0 invalid across 14,499 + 9,810 + 1,956 + 1,972 + 2 boundary features) |
| No duplicate vector geometries | **PASS** |
| CGWB station coordinates distinct from depth observations | **PASS** (verified: 201 stations, 5,755 time-stamped readings — a many-to-one relationship, not conflated) |
| No fabricated data introduced | **PASS** (nothing generated this step; one candidate source documented as *not obtained*, not fabricated) |
| Test suite | **PASS** (64/64, `tests/test_environment.py`, including `rasterio`/`geopandas`/`tensorflow` import checks after installing missing packages) |

## 10. GIS alignment results

The 9 active groundwater-potential feature rasters are **pixel-aligned**:
identical CRS (EPSG:32643), 90 m resolution, and 2064×1909 grid matching
`gis/derived/common_grid_spec.json` exactly, confirmed by direct
coordinate/dimension comparison in this step (see §1). This is the
alignment the planned spatial CNN (Step 16) will depend on for
multi-channel patch extraction — it was re-checked, not assumed.

## 11. Remaining limitations

- Rainfall, soil, geology/lithology, LULC, NDVI, and lineaments remain
  unobtained. All six require either a live connection to a blocked
  government portal, a login-gated national portal (lineaments), or
  cloud object storage outside this sandbox's allowlist (NDVI imagery).
  None of this is fabricable; all are documented as missing.
- The groundwater-potential target still rests on two objects: the
  well-status (PERENNIAL/DRY) proxy and the real-but-terrain-unexplained
  CGWB depth measurements (negative regression R², Step 13) — unchanged
  by this step, since Step 15 explicitly excluded model retraining.
- The CNN (Step 16) is not blocked by anything found this step: the 9
  required aligned rasters exist and are verified; only the
  patch-extraction code itself remains to be written.

## 12. Final integrated layer list

**Active groundwater-potential layers (13 rasters + 6 vectors + 1 point
observation table + 1 population context table):**
DEM, slope, aspect, profile curvature, TWI, drainage density, distance
to drainage, distance to waterbody, well density, drainage network mask
(9 aligned + 1 supporting raster), 2 legacy/raw DEM+slope rasters kept
for provenance; district boundary (×3 CRS variants), wells, tube wells,
waterbodies (×2 CRS variants); CGWB depth-to-water observations;
Census 2011 population total (context only).

**Confirmed still absent from this layer list:** rainfall, soil,
geology/lithology, LULC, NDVI, lineaments.

## 13. Step 15 status: **GREEN**

Marked GREEN because every dataset claimed as "existing" was actually
opened and verified this step (not assumed), the 9-raster alignment
required for the next modelling step was directly confirmed, no data
was fabricated, and the honest search for missing layers is fully
documented with a concrete, named, government-sourced lead for one of
the six remaining gaps (lineaments). GREEN reflects the integrity and
completeness of this integration/verification step itself — it does
**not** mean all 21 required layers are present; 6 remain genuinely
missing, as stated plainly throughout this report and in
`MISSING_DATA.md`.

## 14. Exact next step

**Step 16: build the genuine spatial CNN.** The 9 aligned rasters
verified in this step are sufficient to extract multi-channel spatial
patches around each labeled well point (using the existing
well-status and/or CGWB-depth targets) and train a real convolutional
model — no tabular-reshaped fake image, per the project's own
standing rule. This was already the identified next modelling step
before Step 15 and remains so; Step 15 did not change it, only
confirmed the data foundation it depends on. The quantum-inspired
optimization component remains the step after that.
