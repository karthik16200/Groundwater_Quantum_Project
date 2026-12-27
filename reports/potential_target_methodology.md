# Groundwater Potential - Target Methodology (Step 6)

**Full table:** `results/potential_targets.csv`

## 1. What real groundwater observations exist

Re-inspected directly this step (not assumed from earlier reports):
the SOI Wells layer (14,499 points, `gis/derived/Anantapur_Wells_UTM43N_clipped.gpkg`)
and SOI Tube Wells layer (9,810 points) have **no water-level, depth,
or yield fields at all** - confirmed again by listing every column in
both layers. This rules out regression on level/depth and well-yield
prediction outright: there is nothing to regress against.

**One real, usable field was found on the Wells layer only:
`well_type`.** Its values are Survey-of-India field-recorded
categories, not something this project derived:

| Value | Count | % | What it means |
|---|---|---|---|
| PERENNIAL | 6,097 | 42.05% | Well has water year-round - **positive evidence** |
| LINED | 7,032 | 48.50% | Construction type only - water status not specified |
| UNLINED | 1,257 | 8.67% | Construction type only - water status not specified |
| COVERED | 76 | 0.52% | Construction type only - water status not specified |
| **DRY** | **25** | **0.17%** | Well found to have **no water** - rare, valuable **negative evidence** |
| (blank) | 12 | 0.08% | Not recorded |

Tube wells have no equivalent field - they contribute location/presence only.

## 2. Formulation decision

Per the instruction not to force a preset 5-class split and to choose
what the actual observations support:

- **Regression of level/depth: NOT SUPPORTED.** No such measurements exist in this project's data.
- **Well-yield prediction: NOT SUPPORTED.** No yield measurements exist.
- **Classification of potential: PARTIALLY SUPPORTED**, but only using
  the real PERENNIAL/DRY status above - not an invented 5-tier scale.
  A 5-class "Very Low...Very High" scheme would require either
  measured yield/level bins (don't have) or an accepted index method
  (see the FR approach below) - it cannot be built directly from
  categorical well-type data.
- **"Another scientifically justified target": chosen.** Two
  complementary formulations, both grounded in the real data:

### Primary target: binary well-status classification (Perennial vs Dry)

- **Definition:** for wells with `well_type` in {PERENNIAL, DRY}, label = 1 (water available) or 0 (no water).
- **Units:** binary label (dimensionless).
- **Source:** Survey of India field survey classification - the
  threshold/definition is **not derived by this project**; it is the
  surveyors' own recorded determination.
- **Sample:** n=6,122 labeled wells (6,097 positive, 25 negative) out
  of 14,499 total well records. LINED/UNLINED/COVERED/blank
  (n=8,377, 57.8%) are construction-type-only and carry no clear water
  status, so they are excluded from this binary target rather than
  guessed at.
- **Key limitation:** severe class imbalance (244:1). This is a
  genuine property of the real data (dry wells are rare in this
  district), not a processing artifact. Handling it (class weighting,
  resampling, treating as rare-event/anomaly detection, or gathering
  more negative examples) is a **modeling-stage decision**, deferred -
  this step only defines the target, per instructions that model
  training has not begun.

### A quick, real check that this target is learnable

Before committing to this target, the terrain/hydrology covariates
from Step 5 were compared between the two classes (not model
training - a sanity check that a real signal exists):

| Covariate | Perennial mean | Dry mean | Perennial median | Dry median |
|---|---|---|---|---|
| Distance to waterbody (m) | 1,075.8 | **3,899.3** | 829.8 | **3,654.7** |
| Distance to drainage (m) | 275.1 | 246.5 | 201.2 | 127.3 |
| Slope (deg) | 1.12 | 1.49 | 0.97 | 1.11 |
| TWI | 10.62 | 10.40 | 9.88 | 9.95 |
| Drainage density (km/km2) | 0.822 | 0.856 | 0.825 | 0.884 |
| Elevation (m) | 548.5 | 523.4 | 572.1 | 531.2 |

**Dry wells sit, on average, 3.6x farther from a real mapped
waterbody than Perennial wells do** (3,899m vs 1,076m) - a
substantively large, real difference given the tiny Dry sample
(n=25), and one that makes physical sense (proximity to surface
water bodies supports recharge). This is genuine supporting evidence
that the chosen target is learnable from the real covariates already
generated, not proof of a working model (none has been trained).

### Secondary target: presence-based Groundwater Potential Index (Frequency Ratio)

Given the Primary target's tiny negative-class sample, the standard
literature fallback when explicit yield/level labels are scarce is a
**bivariate Frequency Ratio (FR) index** (well-established in
groundwater-potential mapping - e.g. Oh et al. 2011 and many
subsequent studies), using well *presence* (all 24,309 wells + tube
wells, regardless of status) as training evidence against each
terrain/hydrology covariate:

- **Method:** bin each covariate (slope, TWI, drainage density,
  distance-to-drainage, distance-to-waterbody, elevation, curvature,
  aspect) into classes; for each class, FR = (% of wells falling in
  that class) / (% of district area in that class). FR > 1 means
  wells are over-represented in that class (favorable); FR < 1 means
  under-represented.
- **Output:** an aggregate index per pixel, and it is only converted
  to potential *categories* using a documented classification method
  (e.g. natural breaks/Jenks, or standard-deviation binning) - not an
  arbitrary preset 5-way split, per instructions.
- **Status:** **formulation defined here; not yet computed or
  trained** - that is model-building work, out of scope for this
  target-definition step.

## 3. Assumptions and limitations

- Well/tube-well locations are a *convenience sample* (where people
  chose to dig), not a designed survey - this affects both target
  formulations and is a standard, acknowledged limitation of
  presence-based groundwater potential mapping generally, not unique
  to this project.
- The Primary target's Dry-well count (25) is small; conclusions
  drawn from it should be treated as provisional until (if) more
  negative evidence or real CGWB level/depth data is obtained.
- If genuine CGWB water-level/depth observations are acquired later
  (still the single highest-priority missing dataset, per
  `MISSING_DATA.md`), this project should **pivot to real regression**
  on that data, since it would be strictly better-supported than
  either formulation here. Both formulations above are the best
  currently possible with real, already-validated data - not a final
  choice locked in regardless of future data.

## 4. What was NOT done

No groundwater level, depth, or yield value was invented anywhere in
this analysis. No well was assigned a synthetic label. No 5-class
scheme was imposed without a documented method.
