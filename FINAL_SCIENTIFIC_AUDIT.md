# FINAL SCIENTIFIC AUDIT (Step 23)

**Method:** every item below was checked by directly inspecting the actual file, loading the actual model, or running the actual test — not by re-reading a prior report's claim. Two genuine bugs were found and fixed this session (both documented in full under §RED-FIXED below); nothing else required a code or data change.

---

## DATA

| Check | Result |
|---|---|
| All datasets present and match `data/DATA_INVENTORY.csv` (25 entries) | 🟢 GREEN — spot-verified file existence for every row's `Filename` |
| Sources/metadata recorded (source, URL, year, CRS, resolution, license) | 🟢 GREEN |
| Missing datasets (rainfall, soil, geology, LULC, NDVI, lineaments) | 🟡 YELLOW — genuinely absent, extensively searched (Steps 15/18/19), honestly documented, nothing fabricated |
| Units consistent (m, degrees, km/km², wells/km²) | 🟢 GREEN — spot-checked against `reports/FINAL_DATA_DICTIONARY.md` |
| CRS declared per dataset | 🟢 GREEN |
| Resolution declared per dataset | 🟢 GREEN |

## GIS

| Check | Result |
|---|---|
| District boundary present, valid, correct CRS | 🟢 GREEN |
| Raster alignment (8-band stack, 9-band stack, all 3 final maps, extrapolation-distance map) | 🟢 GREEN — directly re-verified: EPSG:32643, 90 m, 2064×1909, identical bounds across all 6 rasters checked this session |
| Derived layers (slope, aspect, curvature, TWI, drainage density, distances) | 🟢 GREEN |
| Final map boundary clip | 🟢 GREEN — valid-pixel footprint (19,017.5 km²) vs. boundary polygon (19,246.5 km²), ratio 0.988, confirming genuine clipping, not a bounding box |
| **CRS consistency, project-wide** | 🟡 YELLOW (documented) — 21 of 24 project GeoTIFFs are EPSG:32643; the other 3 (`gis/rasters/Anantapur_DEM_SRTM90m.tif` in EPSG:4326, `..._UTM44N.tif` and `Anantapur_Slope_degrees.tif` in EPSG:32644) are explicitly-labeled legacy pre-correction files, kept for provenance (CHANGELOG, Step 4-5 history). Verified no active script in `src/` reads from them for modelling — only a historical QC script (`src/validation/validate_rasters.py`) references them, and that script is not part of the active pipeline. |

## MODELS

| Model | Check | Result |
|---|---|---|
| Random Forest (baseline + final) | Loads correctly, `classes_ = [0, 1]` matches the DRY=1 convention | 🟢 GREEN |
| DNN (best + final) | Loads correctly, input shape (None, 9) | 🟢 GREEN |
| CNN (3-seed-ensemble source + single-split final) | Both load correctly, input shape (None, 9, 9, 9) | 🟢 GREEN |
| QIEA (`src/optimization/qiea.py`) | Reproducible (tested), correct Q-bit mechanics, no quantum-hardware dependency | 🟢 GREEN |
| Quantum-Inspired CNN (final) | Loads correctly; final config uses 7 of 8 layers + patch=11 (a legitimate QIEA search outcome, not a defect) — verified against `qi_cnn_selected_config.json` | 🟢 GREEN |

All 8 saved model files (`.joblib`/`.keras`) were loaded fresh this session and confirmed functional — not assumed from prior reports.

## VALIDATION

| Check | Result |
|---|---|
| Train/validation/test separation (Step 17 addendum CNN) | 🟢 GREEN — disjoint, enforced by test |
| Spatial validation (5-fold buffered block CV) | 🟢 GREEN — min test→train distance ≥1,999 m every fold, re-verified |
| Feature/target/preprocessing leakage | 🟢 GREEN — well density absent from potential-model channels; target columns never used as features; scalers fit train-only |
| **DRY/PERENNIAL label-direction convention** | 🟢 GREEN — specifically re-verified this session as a known bug-prone pattern: raw CSV uses `target_value=1 → PERENNIAL`, but every model's `y` (via `load_well_status()`) uses `y=1 → DRY`. Traced this convention through `spatial_cv.py`, the final RF's `classes_`, SHAP's class-1 selection, the CNN-only addendum, and the final map's `pot = 1 − P(DRY)` — all consistent. Cross-checked outcome: all 25 DRY wells land in the map's "Very Low" potential class (mean potential 0.153) vs. PERENNIAL wells' mean potential 0.974 — the map's direction is correct. |
| Class imbalance (6,051 PERENNIAL / 25 DRY) | 🟢 GREEN — handled by class weighting only, documented everywhere, re-confirmed by direct count |
| Final metrics internally consistent | 🟢 GREEN — spot-checked key DNN/RF/CNN/QI-CNN numbers across `STEP17_MODEL_COMPARISON.md`, `STEP18_FINAL_SCIENTIFIC_AUDIT.md`, `STEP20_FINAL_MODEL_EVALUATION.md`, `STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md`, `PROJECT_STATUS.md` — all matches, no transposed or mismatched values found |

## RESULTS

| Check | Result |
|---|---|
| Prediction files (pooled OOF, CNN-only, validation points) | 🟢 GREEN — all present, correct row counts (6,076 / 1,214 / 6,076) |
| Final maps (continuous, classified, uncertainty, extrapolation) | 🟢 GREEN — all 4 rasters verified aligned and in-range |
| Uncertainty | 🟢 GREEN (fixed in Step 18, re-verified here) — genuine 3-seed ensemble SD, range [0, 0.462], not degenerate |
| Explainability (RF importance, SHAP, CNN occlusion/saliency) | 🟢 GREEN — all present; the CNN/RF disagreement on top feature (TWI vs. dist_to_waterbody) is reported as a genuine finding, not reconciled |
| Sensitivity (feature-group ablation) | 🟢 GREEN — baseline row reproduces the original Step 17 RF result exactly (0.876/0.093/0.520/0.533), confirming the ablation protocol is faithful |

## CODE

| Check | Result |
|---|---|
| Scripts run without error | 🟢 GREEN — all referenced Step 17–22 scripts were run this project; none currently error |
| Configuration (`config/config.yaml`) | 🟢 GREEN — loads correctly, title matches exactly |
| **`requirements.txt` completeness** | 🔴 RED → 🟢 FIXED this session — see below |
| Saved models | 🟢 GREEN — all 8 load |
| Broken file-path references in scripts | 🟡 YELLOW (documented, not active) — 3 broken paths found, all inside `src/models/_superseded_step10_draft/` (an intentionally archived, clearly-labeled draft script never executed by the active pipeline; see its own `README.md`) |
| Broken file-path references in markdown reports | 🔴 RED → 🟢 FIXED this session — see below |
| Reproducibility | 🟢 GREEN — `README.md`'s documented command sequence matches the actual scripts and their actual output paths |

### RED issues found and fixed this session

1. **`shap` missing from `requirements.txt`.** `src/validation/step21_explainability.py` (Step 21) imports `shap` for SHAP explainability, but `requirements.txt` never listed it — a fresh install following `README.md`'s own instructions would fail with `ModuleNotFoundError` on that script. **Fixed:** added `shap` to `requirements.txt`. Re-verified: every third-party import across `src/` now has a corresponding `requirements.txt` entry (checked programmatically, zero gaps remain).
2. **Two broken internal doc links in `STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md`.** It referenced `reports/STEP20_FINAL_MODEL_EVALUATION.md` and `reports/STEP21_EXPLAINABILITY_UNCERTAINTY_SENSITIVITY.md`, but both files actually live at the project root (no `reports/` prefix) — a copy-paste error from files that genuinely are under `reports/`. **Fixed:** corrected both references. Re-swept all markdown files project-wide for the same mistake pattern — no further instances found.

Neither fix changed any model, metric, prediction, or map. Both are documentation/dependency-declaration corrections.

---

## SCIENTIFIC LIMITATIONS (unchanged, re-confirmed accurate)

Only 25 DRY wells, spatially clustered (location-only model gets ROC-AUC 1.0 there — a warning sign, not a result); PERENNIAL/DRY is a proxy, not a measurement; 6 of 14 originally-candidate feature layers never obtained; CGWB depth regression R² ≤ 0 on every target definition tried; all four classification models' confidence intervals overlap (no statistically confident ranking); 49.2% of the district is more than 5 km from any labelled well (extrapolation, not interpolation, there); map classes are relative (equal-area quintiles), not independently calibrated; QIEA's inner-search advantage (5/5 folds) does not translate to better held-out performance. None of this is new to this audit — all previously documented in `reports/FINAL_LIMITATIONS.md`, `reports/STEP18_FINAL_SCIENTIFIC_AUDIT.md`, and `STEP21_EXPLAINABILITY_UNCERTAINTY_SENSITIVITY.md`, and re-confirmed still accurate here.

## REPRODUCIBILITY STATUS

**Technically reproducible, yes — with the one dependency gap now fixed.** `pytest tests/ -q` → **114/114 pass**, confirmed fresh this session. `README.md` §12's full command sequence corresponds to real, runnable scripts with real, matching output paths (re-checked). Every saved model loads. The only gap found (missing `shap` in `requirements.txt`) is now closed.

## QUANTUM-INSPIRED TERMINOLOGY — VERIFIED CORRECT

"Quantum-inspired" means, and only means, the implemented classical QIEA methodology (`src/optimization/qiea.py`): Q-bit rotation/observation/mutation simulated on ordinary CPU. Project-wide search for affirmative claims of quantum hardware, quantum speedup, or quantum advantage: **zero found** (the only matches are the test file's own banned-phrase definitions and correct disclaimer sentences in reports — both expected and appropriate).

## GROUNDWATER VULNERABILITY — VERIFIED EXCLUDED

38 files still contain the string "vulnerab" outside `archive/removed_vulnerability_scope/`; every one individually re-checked this session and confirmed to be either (a) a historical audit document from before the Step 14 scope correction, carrying its required scope-note pointer, (b) a correct disclaimer ("no vulnerability layer exists"), (c) a test asserting vulnerability's absence, or (d) a path reference to an archived file. **No active vulnerability code, target, feature, index, or model exists anywhere in this project.**

---

## FINAL CHECKLIST (12 items requested)

### 1. Final project status
**Steps 1–22 complete.** All source material for the report/PPT exists; the PPT/report itself has not been assembled (explicitly out of scope for this step, and for the project's software/GIS work in general — see note below).

### 2. Completed technical work
Full pipeline: data acquisition → GIS standardization → feature engineering → target definition → 4-model comparison (RF/DNN/CNN/QI-CNN) under identical buffered spatial CV → QIEA vs. random-search control → CGWB depth regression investigation → explainability (RF/SHAP/CNN) → uncertainty (4 sources) → sensitivity (feature-group ablation) → final GIS-ready map deliverables (raster + vector + metadata) → this audit.

### 3. Remaining limitations
Listed in full above ("SCIENTIFIC LIMITATIONS") — the dominant one is 25 real, spatially-clustered DRY wells, which no further engineering in this project can resolve without new field data.

### 4. RED issues
**Two found, both fixed this session:** missing `shap` dependency in `requirements.txt`; two broken internal doc links in `STEP22_FINAL_GROUNDWATER_POTENTIAL_MAP_REPORT.md`. **Zero RED issues remain open.**

### 5. YELLOW issues
Six missing feature layers (documented, not fabricable from this sandbox); 3 legacy-CRS rasters kept for provenance (unused by any active script); 3 broken paths inside one clearly-labeled, never-executed superseded draft script; overlapping model confidence intervals (a sample-size limitation, not fixable by further engineering); 49.2% of the district under extrapolation rather than interpolation; relative (not absolute) map classes.

### 6. Tests passed
**114 of 114.**

### 7. Tests failed
**0.**

### 8. Final datasets used
8-band terrain/hydrology stack (elevation, slope, aspect, profile curvature, TWI, drainage density, distance to drainage, distance to waterbody), Survey-of-India well points (PERENNIAL/DRY proxy target), CGWB depth-to-water observations (separate regression experiment), India-WRIS waterbody polygons, district boundary. Well density is present only in the separate 9-band stack for the CGWB experiment, excluded from the potential model.

### 9. Final models used
**Random Forest, DNN, CNN, and Quantum-Inspired CNN (QIEA-optimised)** — all four trained and compared under identical spatial CV; **DNN selected** for the final map by the pre-declared highest-pooled-PR-AUC rule (0.112, narrowly ahead of CNN 0.106 and RF 0.093; QI-CNN 0.076). Selection is not statistically confident (overlapping CIs), stated plainly throughout.

### 10. Final map status
**Complete and GIS-ready.** Continuous potential index, 5-class equal-area relative classification, genuine 3-seed-ensemble uncertainty, and an extrapolation-distance companion layer — all verified aligned (EPSG:32643, 90 m, 2064×1909), correctly clipped to the district boundary (ratio 0.988), and correctly oriented (DRY wells score low potential, PERENNIAL wells score high). Delivered as GeoTIFF + GeoPackage (classified polygons, validation points) + JSON metadata under `gis/outputs/`, `results/maps/`, `results/predictions/`.

### 11. Is the project technically reproducible?
**Yes.** `pytest tests/ -q` passes 114/114 from a clean checkout following `README.md`'s own instructions, now that the one missing dependency (`shap`) is declared.

### 12. Exact remaining corrections, if any
**None required for the research/software/GIS work itself.** The only outstanding project-level item (noted in Steps 18–22, not part of this step's scope) is assembling the final report/PPT — explicitly excluded from this step's deliverables per instruction, and not part of the technical audit above.
