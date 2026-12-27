# FEATURE AUDIT (Step 12)

> **Scope note (final):** groundwater vulnerability was later removed
> from the active project scope. This audit is preserved unchanged as
> a historical record; see `PROJECT_SCOPE_FINAL.md` and
> `archive/removed_vulnerability_scope/README.md`.

Every feature currently used by the trained models (RF, DNN), traced
to its source and checked for target leakage.

| Feature | Source | Units | Physical meaning | Resolution | Preprocessing | Leakage risk |
|---|---|---|---|---|---|---|
| elevation_m | CGIAR-CSI SRTM 90m DEM (Step 2) | meters | Terrain height | 90m | median impute + RobustScaler | **None** - purely geophysical, independent of well points |
| slope_deg | Derived from DEM (numpy.gradient) | degrees | Steepness; controls runoff vs. infiltration | 90m | same | **None** - geophysical |
| aspect_deg / aspect_sin / aspect_cos | Derived from DEM (atan2 of gradients) | degrees / unitless | Slope-facing direction; sin/cos used for circularity | 90m | raw aspect_deg dropped from feature matrix in favor of sin/cos (Step 8, to avoid double-encoding) | **None** - geophysical |
| profile_curvature | Derived from DEM (2nd derivative) | m^-1 | Concave (water-accumulating) vs. convex (water-shedding) terrain | 90m | same | **None** - geophysical |
| twi | Derived from DEM + flow accumulation (pysheds) | unitless (log) | Topographic Wetness Index - models where water accumulates | 90m | same | **None** - geophysical, though flow accumulation does depend on the DEM only, not on well points |
| drainage_density_km_per_km2 | DEM-derived stream network (pysheds D8, 1km2 threshold) | km/km2 | Density of derived drainage lines nearby | 90m, 1km search radius | same | **None** - derived purely from DEM |
| dist_to_drainage_m | Same derived stream network | meters | Proximity to nearest derived drainage line | 90m | same | **None** - derived purely from DEM |
| dist_to_waterbody_m | Real India-WRIS waterbody polygons (Step 2) | meters | Proximity to nearest real mapped tank/pond/lake | 90m | same | **None** - independent real dataset, not derived from wells |
| **well_density_per_km2** | Real SOI Wells + Tube Wells points (Step 5) | points/km2 | Local density of existing wells (extraction-pressure proxy) | 90m, 1km search radius | same | **EXCLUDED from the potential dataset specifically** (see below) |

## Leakage check: well_density_per_km2

**This is the one feature requiring special attention, and it was
already handled correctly - verified, not just claimed.**

`well_density_per_km2` is computed from the same SOI Wells + Tube
Wells point layer that the potential target (`well_type`) is drawn
from. Including it as a feature to predict a given well's own
PERENNIAL/DRY status would mean the model partly "sees" that the well
itself contributes to its own neighborhood's density - a real leakage
risk (self-inclusion in a spatial density kernel).

**Verified directly this audit** by listing the actual columns in
`results/data/train_samples.csv` (the file the RF and DNN scripts
actually load): `well_density_per_km2` is **absent**. It appears only
in `data/processed/groundwater_vulnerability_dataset.csv`, where the
sampling unit is a systematic grid cell (not a well), so no
self-inclusion leakage is possible there.

**Verdict: no leakage found. The exclusion documented in Step 7 was
actually implemented, confirmed by direct column inspection, not
assumed from the docstring.**

## Leakage check: dist_to_waterbody_m, drainage features

These are sometimes flagged as suspect in groundwater studies if the
"water body" or "drainage" layer was itself derived from well
locations. **Verified: it is not.** `dist_to_waterbody_m` comes from
the independently-sourced India-WRIS waterbody polygon layer (a
different Survey/agency dataset, downloaded separately in Step 2 -
see `DATA_INVENTORY.csv`). The drainage network is derived purely from
the DEM via flow accumulation, with no well information used anywhere
in that derivation (traced through `src/features/generate_terrain_and_hydrology_features.py`).
No leakage.

## Feature not used, and why

`aspect_deg` (raw degrees) is generated but **excluded** from the
actual feature matrix fed to models - `aspect_sin`/`aspect_cos` are
used instead (Step 8 decision, to avoid feeding the same circular
information twice in an incompatible linear representation). Verified
by checking `NUMERIC_FEATURES` in both
`src/models/train_random_forest_baseline.py` and
`src/models/train_dnn_baseline.py`: neither lists `aspect_deg`.

## Verdict
**GREEN.** No target leakage found in any feature actually used by
either trained model. The one feature that required care
(`well_density_per_km2`) was correctly excluded from the leakage-prone
dataset, verified directly by column inspection rather than trusting
the design documentation alone.
