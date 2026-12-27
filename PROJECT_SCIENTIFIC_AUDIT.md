# PROJECT SCIENTIFIC AUDIT - Step 12

> **Scope note (final):** groundwater vulnerability was later removed
> from the active project scope. This audit is preserved unchanged as
> a historical record; see `PROJECT_SCOPE_FINAL.md` and
> `archive/removed_vulnerability_scope/README.md`.

**Scope:** complete technical, data, GIS, ML, and scientific audit of
Steps 1-11, performed by inspecting actual files and re-executing
code - not by reading prior status reports and trusting them. Full
detail in `TARGET_AUDIT.md`, `FEATURE_AUDIT.md`, `VALIDATION_AUDIT.md`,
`MODEL_AUDIT.md`. This file covers environment/data/GIS audits and the
cross-step synthesis.

## STEP 1 - Environment

- All 64 environment tests re-run: **64/64 passed, 0 warnings.**
- `requirements.txt`, `config/config.yaml` inspected: consistent,
  random seed (42) used uniformly across every script that needs one
  (verified via `grep -rn "random_state\|RANDOM_STATE"` across `src/`).
- **Problem found:** none in the environment itself. Minor
  documentation staleness: `requirements.txt` still says `tensorflow`
  though `tensorflow_cpu` is what's actually installed and used
  (functionally identical import name `tensorflow`, so not a real
  defect, just worth noting).
- **STATUS: GREEN.**

## STEP 2 - Dataset audit

Searched the entire project recursively for every data format listed
(CSV/XLSX/SHP/GPKG/GeoJSON/TIFF/etc.) - see full file list gathered
this audit. Verified against the 22-item checklist:

| # | Item | Actually present? |
|---|---|---|
| 1 | Anantapur boundary | **Yes** - `gis/derived/Anantapur_Boundary_UTM43N.gpkg` + originals |
| 2 | DEM | **Yes** - `gis/derived/Anantapur_DEM_90m_UTM43N.tif` |
| 3 | Slope | **Yes** - derived |
| 4 | Rainfall | **No** - confirmed absent, nowhere in project |
| 5 | Soil | **No** - confirmed absent |
| 6 | Geology/lithology | **No** - confirmed absent |
| 7 | LULC | **No** - confirmed absent |
| 8 | NDVI | **No** - confirmed absent |
| 9 | Lineaments | **No** - confirmed absent |
| 10 | Drainage | **Partial** - real vector confirmed to have zero coverage (genuine finding, Step 3); DEM-derived proxy exists and is used |
| 11 | Drainage density | **Yes** - derived from #10's proxy |
| 12 | Water bodies | **Yes** - real WRIS polygons |
| 13 | Distance to drainage | **Yes** - derived |
| 14 | Distance to waterbodies | **Yes** - derived from real WRIS layer |
| 15 | Well locations | **Yes** - real SOI points, 14,499 in-boundary |
| 16 | Tube-well locations | **Yes** - real SOI points, 9,810 in-boundary |
| 17 | Population | **Partial** - real district-total scalar (4,081,148) only, no gridded surface |
| 18 | Groundwater level/depth | **No** - confirmed absent (traced in `TARGET_AUDIT.md`) |
| 19 | Groundwater contamination | **No** - confirmed absent |
| 20 | Agriculture info | **No** - confirmed absent |
| 21 | Industrial/pollution info | **No** - confirmed absent |
| 22 | Other vulnerability data | Well density + distance-to-waterbody exist as supplementary proxies only |

**Problem found and fixed:** `DATA_INVENTORY.csv`'s "Drainage network"
row said flatly "No", which understated reality (a DEM-derived proxy
exists and is actively used by both trained models). **Corrected this
audit** - see the updated row's `Notes` field.

**No dataset was redownloaded.** Every item above was checked against
files already on disk before considering acquisition.

- **STATUS: GREEN** (after the drainage-row correction above).

## STEP 3 - Data quality audit

Re-ran raster statistics (min/max/mean/%NoData) directly on all 10
model-relevant rasters and vector geometry/duplicate checks on all 4
vector layers this audit - **all values matched prior reports exactly**
(e.g. DEM 211.9-1094.8m, slope 0-40.5deg, 0 invalid/duplicate
geometries across all vectors). No new data-quality problem found.

- **STATUS: GREEN.**

## STEP 4 - GIS standardization audit

Directly re-verified (not assumed) that all 10 model-relevant rasters
share an **identical transform** (`90.0, 0.0, 689310.0 | 0.0, -90.0,
1685790.0`), identical shape (1909x2064), identical CRS (EPSG:32643),
and identical NoData (-9999) - confirmed by direct Python equality
check across every pair, not just individually inspected. Vector
layers confirmed in the same CRS with valid, non-duplicate geometry.

- **STATUS: GREEN.**

## STEP 5 - Feature engineering audit

Full detail in `FEATURE_AUDIT.md`. Every feature traced to source; the
one feature requiring leakage scrutiny (`well_density_per_km2`) was
verified - by direct column inspection of `train_samples.csv`, not by
trusting the docstring - to be correctly **absent** from the potential
dataset's feature matrix. No leakage found in any feature actually
used by either trained model.

- **STATUS: GREEN.**

## STEP 6 - Groundwater potential target audit

Full detail in `TARGET_AUDIT.md`. Traced the exact code
(`build_potential_dataset.py` lines 49/76) generating
`target_well_status` from the real, original `well_type` field
(verified present in the raw downloaded file, not added later). This
is a genuine field-recorded proxy (PERENNIAL/DRY well status), **not**
groundwater depth/level data - confirmed no such data exists anywhere
in the project. This was already honestly stated in every prior
report; the audit's contribution is independent verification.

- **STATUS: GREEN.**

## STEP 7 - Vulnerability target audit

Full detail in `TARGET_AUDIT.md`. Confirmed `target_vulnerability_index`
is empty for all 23,469 rows in the vulnerability dataset, with an
explicit per-row reason string. DRASTIC/GOD/SINTACS parameter
availability re-confirmed against real data (1/7, 0/3, 1/7). No
observed-contamination claim exists anywhere to correct.

- **STATUS: GREEN.**

## STEP 8 - Preprocessing audit

Full detail in `VALIDATION_AUDIT.md`. Both saved pipelines'
`RobustScaler.center_` values were reproduced by fitting a fresh
scaler on `train_samples.csv` alone and compared - **exact match** for
all 9 features, both pipelines (RF and DNN). This is a real,
independent test of the "fit train only" claim, not a re-reading of
the code.

- **STATUS: GREEN.**

## STEP 9 - Spatial validation audit

Full detail in `VALIDATION_AUDIT.md`. **New diagnostic run this
audit** (not done in Step 9 itself): nearest-neighbor cross-split rate.
Majority class: 98.7-99.5% same-split (excellent separation). Minority
(Dry) class: **32% (8 of 25) have their nearest real neighbor in a
different split**, at distances as close as 355m - a real,
now-quantified limitation, previously only described qualitatively.
Not fixable without discarding or fabricating data (confirmed:
25 points in one small cluster cannot be spatially separated three ways).

- **STATUS: YELLOW** (real, disclosed, unavoidable minority-class
  leakage risk; majority-class methodology is sound).

## STEP 10 - Random Forest audit

Full detail in `MODEL_AUDIT.md`. **Found and fixed:** an orphaned,
untuned draft script and its output files, superseding-but-not-deleted,
now clearly labeled. The official model was reloaded independently
this audit and its test-set predictions matched the reported metrics
**exactly** (ROC-AUC 0.9300, Dry recall 0.25, confusion matrix
[1,3,0,893]). New balanced-accuracy/macro-F1 analysis confirms the
model learns real signal (balanced accuracy 0.624-0.625, well above
the 0.500 majority-baseline).

- **STATUS: YELLOW** (model itself is sound and reproducible; downgraded
  from GREEN only for the now-fixed orphaned-artifact housekeeping issue
  and the inherent 4-sample minority test-set uncertainty).

## STEP 11 - DNN audit

Full detail in `MODEL_AUDIT.md`. Reloaded independently; test
predictions matched reported metrics exactly (ROC-AUC 0.7016, Dry
recall 0.75, confusion matrix [3,1,415,478]). Balanced accuracy
(0.643-0.657) is real signal above baseline, but macro-F1 (0.247-0.356)
reveals the practical cost of its near-zero precision (0.007) -
a genuine trade-off already disclosed in `reports/dnn_report.md`,
reinforced with new metrics here.

- **STATUS: YELLOW** (correctly built and reproducible, but its
  default-threshold operating point is not practically useful as-is;
  threshold tuning was already identified as a next step and remains undone).

## Cross-step scientific audit

| # | Issue | Found? | Evidence |
|---|---|---|---|
| 1 | Data leakage (general) | No | Preprocessing fit-median reproduction test (Step 8) |
| 2 | Target leakage | No | `FEATURE_AUDIT.md` - well_density correctly excluded |
| 3 | Spatial leakage | **Yes, minority class only** | 32% Dry-well cross-split adjacency, quantified this audit |
| 4 | Temporal leakage | N/A | No temporal data exists (`svy_date` 100% empty) - nothing to leak |
| 5 | Test-set contamination | No | Code inspection + reproducibility test on both models |
| 6 | Feature leakage | No | See #2 |
| 7 | Class imbalance | **Yes, severe (242:1)** | Documented and quantified at every step since Step 7 |
| 8 | Insufficient minority samples | **Yes** | 4 test / 4 validation / 17 train Dry wells; Wilson CI [0.046,0.699] on RF test recall |
| 9 | Incorrect GIS alignment | No | Transform/CRS/shape identity confirmed across all 10 rasters |
| 10 | Incorrect units | No | Spot-checked (meters, degrees, km/km2, points/km2 all consistent with stated units) |
| 11 | Incorrect CRS | No (now) | EPSG:32643 correctly justified and applied (Step 4's own audit of its Step 1 error) |
| 12 | Invalid target assumptions | No | Target is honestly labeled as a well-status proxy, never claimed to be level/depth |
| 13 | Unsupported scientific claims | No | Every report already hedges appropriately (Wilson CIs, "not reliably estimated" language) |
| 14 | Reproducibility problems | **One found, fixed** | Orphaned draft RF artifacts (now moved to `_superseded_step10_draft/`); missing checksums for 3 of 4 original-data folders (now generated) |

## GREEN / YELLOW / RED table

| Step | Status | Problem | Evidence | Required Fix | Fixed? |
|---|---|---|---|---|---|
| 1. Environment | GREEN | None (minor doc staleness: requirements.txt says tensorflow not tensorflow_cpu) | 64/64 tests pass | Optional cosmetic fix | N/A |
| 2. Dataset inventory | GREEN | DATA_INVENTORY.csv understated drainage (said "No" when a used DEM-derived proxy exists) | Row inspection | Correct the row | **Yes** |
| 3. Data quality | GREEN | None | Raster/vector stats reproduced exactly | - | - |
| 4. GIS standardization | GREEN | None | Transform/CRS identity confirmed across 10 rasters | - | - |
| 5. Feature engineering | GREEN | None | well_density confirmed excluded from potential features | - | - |
| 6. Potential target | GREEN | None (proxy nature already disclosed) | Code traced to original well_type field | - | - |
| 7. Vulnerability target | GREEN | None (absence already disclosed) | Target column confirmed empty, reasons present | - | - |
| 8. Preprocessing | GREEN | None | Fit-median reproduction exact match | - | - |
| 9. Spatial validation | YELLOW | Minority-class 32% cross-split adjacency (real, unavoidable) | Nearest-neighbor diagnostic (new) | None possible without discarding/fabricating data | Documented, not "fixable" |
| 10. Random Forest | YELLOW | Orphaned untuned draft artifacts | Found on disk, timestamps | Move to labeled superseded folder | **Yes** |
| 11. DNN | YELLOW | Default threshold gives poor precision (0.007) | Confusion matrix, macro-F1 | Threshold tuning (not yet done) | Not yet - recommended next |

## CRITICAL DECISION: Is the project ready for CNN?

**NO - not as originally implied by reusing the tabular feature set.**

A CNN requires spatial neighborhood structure (a patch of pixels
across multiple channels), not a flat per-well feature vector. This
project has exactly the right raw materials for a **genuine** spatial
CNN - 9 aligned, identical-grid rasters (`gis/derived/*.tif`, confirmed
pixel-perfect aligned this audit) - but no patch-extraction code exists
yet, and none of the current scripts reshape tabular features into a
fake image (verified: no such code found in `src/`, which is itself a
good sign - this pitfall has not been fallen into).

**What CNN readiness actually requires, not yet built:**
1. A patch-extraction step: for each labeled well, extract an NxN
   pixel window (e.g. 9x9 or 15x15) from each of the aligned rasters,
   stacked into a multi-channel tensor (9 channels x N x N).
2. The same spatial train/val/test split (reused, not rebuilt) to
   assign whole wells (and their patches) to a split - patches
   overlapping a split boundary need the same care as Step 9 gave points.
3. A genuinely small CNN (2-3 conv layers, given the same 17-minority-
   example constraint that shaped the DNN's architecture in Step 11)
   with the same class-weighting and early-stopping discipline.

**None of the blocking conditions from the instructions are present**
(no missing raster layers - all 9 exist and are aligned; target is
valid, just proxy-based; no preprocessing leakage; spatial patches
*can* be constructed from the aligned grid). **The project is ready
for a properly-designed CNN, but Step 12 has not built one** - that
remains Step 13's work, now unblocked and correctly scoped.

## Verdict

**Overall: YELLOW.** No RED items. Three real, fixable issues were
found and fixed this audit (drainage-row documentation, orphaned draft
artifacts, missing checksums on 3 of 4 original-data folders). Three
YELLOW items remain by nature of the real data (minority-class spatial
leakage, minority-class sample-size uncertainty, DNN's untuned
threshold) - none are processing errors, all are already disclosed,
and none can be resolved without either more real data (CGWB
level/depth remains the single highest-leverage acquisition) or
straightforward follow-up work (threshold tuning) that does not require
new data.
