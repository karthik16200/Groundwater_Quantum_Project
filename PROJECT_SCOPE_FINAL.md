# PROJECT SCOPE - FINAL (Step 14 correction)

## Project Title

**Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential**

(An earlier title, "...Potential and Vulnerability," was a scope
error and has been removed from the entire active project. See
`CHANGELOG.md` Step 14 and `archive/removed_vulnerability_scope/README.md`.)

## Study Area

Anantapur District, Andhra Pradesh, India.

## Scope

Groundwater potential mapping only. The project develops and evaluates
classical and quantum-inspired deep-learning approaches for mapping
groundwater potential in Anantapur District, using terrain,
hydrological, geological, climatic, soil, land-cover, vegetation,
drainage, lineament, and other scientifically justified spatial
factors.

Groundwater **vulnerability** (contamination-vulnerability indices such
as DRASTIC, pollution-source proximity, etc.) is explicitly **out of
scope**. It is not a research objective, model, target, output, map,
experiment, or final result of this project.

## Objectives

1. Collect, preprocess, integrate, and standardize relevant geospatial
   and environmental datasets for groundwater-potential mapping in
   Anantapur District.
2. Derive scientifically meaningful groundwater-related spatial
   features from DEM, rainfall, soil, geology, land use/land cover,
   NDVI, drainage, lineaments, and other available datasets.
3. Develop a reliable groundwater-potential modelling dataset using
   real observations or a clearly documented, scientifically justified
   proxy target when direct groundwater-level observations are
   unavailable.
4. Develop a Random Forest baseline and Deep Neural Network model for
   groundwater-potential prediction.
5. Develop a genuine spatial CNN using spatial raster neighbourhood
   information where sufficient aligned raster data are available.
6. Develop a classical quantum-inspired optimization approach for
   feature selection and/or model hyperparameter optimization.
7. Compare the models using appropriate spatial validation and
   performance metrics.
8. Generate a spatial groundwater-potential map for Anantapur District.
9. Analyze model behaviour, feature importance, uncertainty,
   limitations, and spatial patterns.

## What was removed from scope, and where it went

All groundwater-vulnerability code, datasets, and one report chapter
were moved to `archive/removed_vulnerability_scope/` (not deleted).
See that folder's `README.md` for the itemized list and rationale.
Historical audit documents that discuss the vulnerability branch as
part of the Step 5-13 record are preserved unchanged, each carrying a
short pointer back to this document.

## Authoritative documents for the corrected scope

- This document (single source of truth for scope).
- `README.md` - project overview, corrected.
- `config/config.yaml` - `project.full_title`, corrected.
- `PROJECT_STATUS.md` - current step and status, corrected.
- `TARGET_METHODOLOGY.md` - what the groundwater-potential target
  represents (well-status proxy and, since Step 13, the real CGWB
  depth-to-water measurements), unchanged by this scope correction.
- `CHANGELOG.md` (Step 14 entry) - what changed in this correction and
  why.
