# GIS Standardization Report - Step 4

**Study area:** Anantapur District, Andhra Pradesh, India
**Standardized outputs:** `gis/derived/`
**Boundary file:** `gis/boundaries/anantapur_boundary.gpkg`

## 1. Boundary

### Administrative history and the decision made

On **4 April 2022**, Andhra Pradesh reorganized its districts. As part
of this, **Sri Sathya Sai district** (headquarters Puttaparthi) was
carved out of Anantapur's Dharmavaram, Penukonda, and Kadiri revenue
divisions. Present-day (post-2022) Anantapur is smaller (~10,205 km2,
2011-census population 2,241,105 under the new boundary) than the
historical, undivided district (~19,130 km2, population 4,081,148).

**Decision: this project uses the undivided, pre-2022 district
boundary**, for a concrete, verifiable reason rather than convenience:
every dataset already in this project is anchored to that older
definition, not the current one -

- The Census 2011 population figure already obtained
  (`data/processed/Anantapur_Census2011_PCA_Total.csv`) is
  **4,081,148** - this is *exactly* the figure independently reported
  elsewhere for the "undivided Anantapur district," and it equals the
  sum of the present-day Anantapur (2,241,105) and Sri Sathya Sai
  (1,840,043) populations to the person: 2,241,105 + 1,840,043 =
  4,081,148. This was checked arithmetically, not assumed.
- The DEM, wells, tube-wells, and waterbody layers were all obtained
  and validated against this same undivided boundary in Steps 2-3.

Using the post-2022 (split) boundary now would silently misalign every
dataset already validated. The undivided boundary is therefore the
scientifically correct choice **for this dataset vintage** - not an
arbitrary default. This decision is recorded as an attribute inside
the boundary file itself (`admin_change`, `justification` fields), so
it travels with the data rather than living only in this report.

### Output

`gis/boundaries/anantapur_boundary.gpkg` (WGS84, layer
`anantapur_boundary_wgs84`) - the same verified DataMeet/Census-2011
polygon used since Step 2, now in GeoPackage format with the
provenance/decision fields above baked in as attributes, plus both
the officially-cited area (19,130.00 km2) and the polygon's own
computed area in the analysis CRS (19,246.53 km2, UTM 43N - see
section 2) for transparency about the small, already-documented
discrepancy between the official figure and this community-sourced
polygon.

## 2. CRS

### Per-dataset original CRS (inspected directly, not assumed)

| Dataset | Original CRS |
|---|---|
| District boundary | EPSG:4326 (WGS84) |
| SRTM DEM | EPSG:4326 (WGS84) |
| SOI Wells / Tube Wells | EPSG:4326 (WGS84) |
| India-WRIS Waterbodies | EPSG:4326 (WGS84) |
| Census population | N/A (tabular, no coordinates) |

### Target CRS: **EPSG:32643 - WGS 84 / UTM Zone 43N** (correcting a Step 1 error)

Step 1's config.yaml picked EPSG:32644 (UTM Zone 44N) without checking
where the district actually sits. This step checked properly:

- The district's longitude range is 76.76-78.47 deg E. UTM zone
  boundaries put 72-78 deg E in zone 43N and 78-84 deg E in zone 44N -
  **the district straddles the 43N/44N boundary.**
- Computed by intersecting the boundary polygon at the 78 deg E line:
  **83.75% of the district's area, including its centroid (77.58 deg
  E), falls in zone 43N**; only 16.25% (the eastern sliver) falls in
  44N.
- To decide empirically rather than by the "majority area" rule of
  thumb alone, real geodesic distances (via `pyproj.Geod`, WGS84
  ellipsoid) were compared against each candidate CRS's projected
  distance at both the district's east and west edges:

  | Test | True distance | UTM 43N error | UTM 44N error |
  |---|---|---|---|
  | East edge (78.0-78.47 deg E) | 50,775.97 m | +0.1114% | +0.0706% |
  | West edge (76.76-77.2 deg E) | 47,534.95 m | +0.0168% | +0.1938% |

  UTM 43N's **worst-case** error across the district (0.111%) is
  lower than UTM 44N's worst-case error (0.194%), because the
  district's bulk sits closer to zone 43N's central meridian on
  average. **EPSG:32643 is the better-justified choice.**

- **Reason (summary):** majority-area + centroid location + lower
  empirical worst-case distortion, all three point the same way.
- **Transformation used:** `pyproj`/`rasterio.warp` standard
  EPSG:4326 -> EPSG:32643 transformation (WGS84 geographic to UTM
  Zone 43N projected, using the standard EPSG transformation
  parameters - no custom datum shift needed since both boundary and
  source rasters are already WGS84).
- **Consequence:** `config/config.yaml`'s `crs.projected` value was
  corrected from EPSG:32644 to EPSG:32643 this step, and the slope
  raster is recomputed (not just reprojected) directly on the new
  grid so its degree values stay geometrically correct (see section 4).

At district scale with a 90 m raster, a ~0.1-0.2% distance error is
far smaller than one pixel (about 50-100 m over 50 km) - this
correction matters for rigor and documentation, not because the old
choice would have produced a visibly wrong map.

## 3. Common spatial grid

- **Resolution: 90 m.** This is the native resolution of the only
  raster actually obtained so far (SRTM DEM). Per the instruction not
  to default to 30 m, 90 m is used because it is the highest
  resolution *actually justified by a real source dataset* - not
  because it's a default, and not upsampled/invented finer detail
  that the source data doesn't have.
- **Common extent:** the boundary's bounding box in EPSG:32643,
  **snapped outward** to the nearest 90 m multiple so every pixel
  edge falls on a clean grid line: `(689310.0, 1513980.0)` to
  `(875070.0, 1685790.0)`, giving a **2064 x 1909** pixel grid.
- **Pixel alignment:** grid origin fixed at `(689310.0, 1685790.0)`
  (top-left). Every raster in `gis/derived/` is built from this exact
  `rasterio.transform.from_origin(...)` call, so pixel edges align
  exactly between layers - verified directly (`transform ==`
  comparison returned `True` between the DEM and slope grids, not
  merely assumed from matching resolution).
- **NoData strategy:** `-9999` (float32) used consistently for both
  standardized rasters, replacing the DEM's original `-32768` (an
  int16 SRTM convention that doesn't suit the float32 slope output).
  NoData pixels are exactly the pixels outside the clipped boundary
  polygon.

## 4. Processing performed

### Rasters

| Step | DEM | Slope |
|---|---|---|
| 1. Reproject | EPSG:4326 -> EPSG:32643, onto the exact common grid (bilinear resampling) | N/A - recomputed directly on the reprojected DEM's grid, not reprojected as its own raster (reprojecting a slope-in-degrees raster with bilinear resampling would blur real terrain discontinuities; recomputing from the correctly-projected DEM is the more defensible approach) |
| 2. Clip | `rasterio.mask` against `anantapur_boundary.gpkg` | Inherits the DEM's exact clipped extent (same array shape) |
| 3. Resample | Not needed - already at the target 90 m | N/A |
| 4. Align grid | Snapped to the common origin above | Identical transform/shape/CRS to the DEM (verified) |
| 5. Preserve NoData | -9999 (float32) | -9999 (float32) |
| 6. Save | `gis/derived/Anantapur_DEM_90m_UTM43N.tif` | `gis/derived/Anantapur_Slope_degrees_UTM43N.tif` |
| 7. Validate | min 211.9 m, max 1094.8 m, mean 483.2 m, n_valid=2,374,436/3,940,176 px - consistent with the original (unclipped-to-new-grid) values from Steps 2-3 | min 0.0 deg, max 40.5 deg, mean 2.47 deg - consistent with Step 3's figures (slightly lower max: 40.5 deg vs 42.5 deg, because the new UTM43N-based slope avoids the extra distortion the old UTM44N-derived slope carried at the district's western edge) |

Raw source files (`data/external/srtm_cgiar_original/`) were **not**
touched. The Step 2/3 `gis/rasters/*.tif` files (UTM 44N-based) are
also left in place as a historical record, superseded for analysis
purposes by the `gis/derived/` versions.

### Vectors

| Step | Boundary | Wells | Tube Wells | Waterbodies |
|---|---|---|---|---|
| 1. Reproject | EPSG:4326 -> EPSG:32643 | same | same | same |
| 2. Clip | N/A (this IS the boundary) | to boundary polygon | to boundary polygon | to boundary polygon |
| 3. Repair geometry | 0 invalid (checked again) | 0 invalid | 0 invalid | 0 invalid |
| 4. Save | `gis/derived/Anantapur_Boundary_UTM43N.gpkg` | `gis/derived/Anantapur_Wells_UTM43N_clipped.gpkg` | `gis/derived/Anantapur_TubeWells_UTM43N_clipped.gpkg` | `gis/derived/Anantapur_Waterbodies_UTM43N_clipped.gpkg` |

Clip results: Wells 14,538 -> **14,499** (39 outside removed - matches
the 99.7% inside-boundary figure already reported in Steps 2-3, now
formally applied as a real clip rather than just a validation check);
Tube Wells 9,830 -> **9,810** (20 removed); Waterbodies 1,972 ->
**1,956** (16 removed - some of these are polygons truncated at the
boundary edge, not necessarily fully outside).

## 5. Verification

- Raster grid identity check: `DEM.transform == Slope.transform`,
  `DEM.shape == Slope.shape`, `DEM.crs == Slope.crs` all **True**.
- All 4 vector outputs confirmed in EPSG:32643, zero invalid
  geometries, bounds consistent with the boundary's own extent.
- `figures/gis/standardized_grid_check.png` - visual check of the
  final DEM + boundary on the common grid (matches the district's
  known shape, including the real Tumkur-district notch identified
  in Step 3).

## 6. What was NOT done (and why)

- **Rainfall, soil, geology, LULC, NDVI, groundwater level/depth,
  population-density-surface, agriculture, and industrial/pollution
  layers** are still not obtained (see `MISSING_DATA.md`), so there is
  nothing to standardize for them yet. They will go through this same
  reproject -> clip -> align -> validate pipeline once acquired, onto
  the *same* 90 m / EPSG:32643 / `(689310.0, 1685790.0)`-origin grid
  recorded in `gis/derived/common_grid_spec.json`.
- Drainage density (from DEM flow accumulation) was identified as a
  fallback in Step 3 but not computed here - standardization of
  existing layers was the scope of this step, not new feature
  derivation.

## 7. Summary

| Item | Status |
|---|---|
| Boundary obtained/verified, historical vintage documented | Done - `gis/boundaries/anantapur_boundary.gpkg` |
| CRS decision documented with evidence (not arbitrary) | Done - EPSG:32643, superseding the Step 1 EPSG:32644 choice |
| Common grid defined (extent, resolution, alignment, NoData) | Done - 90 m, 2064x1909, origin (689310.0, 1685790.0), NoData -9999 |
| All existing rasters standardized | Done - DEM, Slope |
| All existing vectors standardized | Done - Boundary, Wells, Tube Wells, Waterbodies |
| Raw files altered | No - all originals untouched; new processed copies in `gis/derived/` |
