# Feature Engineering Report - Step 5

> **Scope note (final):** groundwater vulnerability was later removed
> from the active project scope. This report is preserved unchanged as
> a historical record; see `PROJECT_SCOPE_FINAL.md` and
> `archive/removed_vulnerability_scope/README.md`.

**Study area:** Anantapur District, Andhra Pradesh, India (undivided, pre-2022 boundary)
**Full per-feature detail:** `results/data/feature_inventory.csv` (30 rows: 10 generated, 20 documented as not generated)
**All outputs:** `gis/derived/`, on the common 90m/EPSG:32643 grid defined in Step 4

## 1. Approach

Every feature below was either (a) generated from a real dataset already
obtained and validated in Steps 2-4, using a named, standard method, or
(b) explicitly marked NOT GENERATED with the specific missing input
named. Nothing is estimated, interpolated from a single scalar, or
derived from data this project doesn't actually have. Where a real
derivation stood in for missing primary data (drainage network), the
substitution was already flagged as the intended fallback in Step 3
and is validated quantitatively below, not just asserted.

## 2. Topography (5 features - all generated)

| Feature | Method | File |
|---|---|---|
| Elevation | (carried over from Step 4) | `Anantapur_DEM_90m_UTM43N.tif` |
| Slope | (carried over from Step 4) | `Anantapur_Slope_degrees_UTM43N.tif` |
| Aspect | `atan2` of DEM gradients -> compass bearing | `Anantapur_Aspect_degrees_UTM43N.tif` |
| Profile curvature | Zevenbergen & Thorne-style 2nd derivative | `Anantapur_ProfileCurvature_UTM43N.tif` |
| Topographic Wetness Index (TWI) | `ln[(flow_accumulation+1) x cell_width / tan(slope)]` | `Anantapur_TWI_UTM43N.tif` |

Aspect ranges the full 0-360 deg as expected. Curvature is centered
near zero (mean -4e-05, range -0.0052 to +0.0068 m^-1) with concave
and convex patches visible in the figure, matching the DEM's real
hill/valley structure. TWI ranges 3.35-24.96 (mean 9.98) - within the
typical published range for this index, with high values correctly
concentrated in valley bottoms and drainage confluences (visible in
`figures/gis/step5_derived_features.png`).

**Aspect and curvature were not present in Steps 1-4** but are
scientifically standard, directly derivable from the DEM already
validated, and add real (not assumed) information about
water-accumulation tendency - justifying their inclusion here.

## 3. Hydrology (4 features - all generated)

### Drainage network - a real methodological substitution, validated

Step 2 downloaded real Survey-of-India drainage vector data and found
it has **zero** coverage inside this district (a genuine negative
result, not a network block). Step 3 flagged DEM-derived extraction as
the documented fallback. This step executed that fallback with
`pysheds`:

1. Fill pits -> fill depressions -> resolve flats (DEM conditioning)
2. D8 flow direction
3. D8 flow accumulation
4. Threshold at **1 km2 contributing area** (123 cells at 90m
   resolution) to classify stream cells

This threshold was chosen after comparing several options:

| Threshold | Stream cells | Drainage density |
|---|---|---|
| 0.5 km2 | 189,669 | 0.888 km/km2 |
| **1.0 km2 (used)** | **138,758** | **0.649 km/km2** |
| 2.0 km2 | 101,987 | 0.477 km/km2 |
| 5.0 km2 | 65,897 | 0.308 km/km2 |

1 km2 was selected as a mid-range, commonly-used threshold at this
resolution that produces a drainage density (0.65 km/km2) consistent
with published values for semi-arid Deccan Plateau terrain (typically
0.2-1.5 km/km2 depending on method).

**Validation (real, quantitative, not asserted):** if this DEM-derived
network is picking up genuine drainage lines, real waterbodies (tanks
built for water harvesting, which are conventionally sited on or near
natural drainage) should sit closer to it than random locations would.
Tested directly: real WRIS waterbody centroids sit a **mean 176.4 m**
from the derived network (median 83.3 m - about one pixel), versus a
**mean 434.7 m** for random points inside the district (median
371.1 m). Waterbodies are **2.46x closer on average** - independent
evidence the extraction reflects real terrain-controlled drainage, not
noise.

### Drainage density, distance-to-drainage, distance-to-waterbody

- **Drainage density**: circular 1 km-radius window, stream length in
  window / window area. Range 0-4.54 km/km2, mean 0.646 km/km2.
- **Distance to drainage**: Euclidean distance transform from the
  network above. Range 0-4,773 m, mean 437 m.
- **Distance to waterbody**: uses the *real* WRIS waterbody polygons
  (not the DEM-derived network) - rasterized, then Euclidean distance
  transform. Range 0-9,590 m, mean 1,588 m. This is the more reliable
  of the two distance layers since it doesn't depend on the DEM-derived
  substitution.

## 4. Lineament - not generated, and why

The task allows deriving lineaments from remote-sensing data if
documented and validated. This sandbox has **no satellite imagery**
(only a DEM) and no structural-geology layer to cross-validate against
- the two things a defensible remote-sensing lineament extraction
needs. Attempting edge/ridge detection on the DEM alone would produce
an unvalidatable proxy that risks being mistaken for a real geological
lineament layer. Consistent with the project's integrity rules ("never
present synthetic data as real research data"), **this feature is
left as a documented gap**, not a speculative substitute. It remains
correctly listed in `MISSING_DATA.md` (GSI Bhukosh - network-blocked).

## 5. Rainfall, Soil, Geology, LULC, NDVI - not generated (unchanged gaps)

All five groups require primary data this sandbox cannot reach (IMD,
NBSS&LUP/SoilGrids, GSI Bhukosh, Bhuvan, and Sentinel-2/Landsat
imagery respectively - see `MISSING_DATA.md`). No proxy or estimate
was substituted for any of them. The real WRIS waterbody layer already
covers the "water" LULC class specifically if a partial substitute is
ever wanted, but it is not offered here as a full LULC classification.

## 6. Vulnerability (1 feature generated; 4 not)

### Well/Tube-well density - generated

Not explicitly named in the original checklist, but added because it
is directly computable from real data already validated (SOI wells +
tube-wells, Steps 2-3) and is a standard proxy in groundwater
vulnerability literature when direct groundwater-abstraction volumes
aren't available (they aren't, here): high well density indicates
greater extraction pressure and exposure to over-abstraction. Method:
combined well+tube-well point count in a 1 km-radius circular window,
divided by window area. Range 0-18.0 points/km2, mean 1.25 points/km2;
visibly clustered near settlement/agricultural areas in the figure.

### Agriculture density, population density, industrial/pollution/waste proximity - not generated

- **Agriculture density** needs an LULC agriculture class (missing).
- **Population density**: only a single **district-total** figure
  exists (4,081,148 people, Step 2) - no gridded or sub-district
  breakdown. A uniform raster built from one scalar would visually
  imply measured spatial variation that doesn't exist in the source
  data; per the project's integrity rules this was deliberately **not
  produced**. The scalar fact remains correctly recorded in
  `data/processed/Anantapur_Census2011_PCA_Total.csv`.
- **Industrial proximity, pollution-source proximity, waste-source
  proximity**: no location data obtained for any of these (see
  `MISSING_DATA.md`); nothing to derive a distance layer from.

## 7. Summary table

| Category | Generated | Not generated |
|---|---|---|
| Topography | 5 | 0 |
| Hydrology | 4 | 0 |
| Lineament | 0 | 2 |
| Rainfall | 0 | 3 |
| Soil | 0 | 3 |
| Geology | 0 | 1 |
| LULC | 0 | 5 |
| Vegetation | 0 | 1 |
| Vulnerability | 1 | 4 |
| **Total** | **10** | **19** |

(30 rows in `feature_inventory.csv`; the table above groups two
lineament sub-items and counts them individually, matching the CSV.)

## 8. What this means for modeling (not yet started)

10 real, validated feature layers now exist on a common grid, enough
to begin exploratory feature analysis for the **potential** side of
the project (topography + hydrology are core potential-mapping
inputs). The **vulnerability** side is thinner - only well density is
available so far; rainfall, soil, geology, and LULC remain the highest-
priority acquisitions before either potential or vulnerability
modeling can be considered feature-complete. Model training has not
begun, per instructions.
