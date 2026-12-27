# FINAL TEST REPORT (Step 17)

## Dependency check and install

Checked against `requirements.txt` and the imports actually used by the codebase:

| Package | Required? | Status | Version installed |
|---|---|---|---|
| numpy | yes | already present | 2.4.4 |
| pandas | yes | already present | 3.0.2 |
| scipy | yes | already present | 1.17.1 |
| scikit-learn | yes | already present | 1.8.0 |
| rasterio | yes (raster I/O) | **installed this session (Step 15)** | 1.5.1 |
| geopandas | yes (vector I/O) | **installed this session (Step 15)** | 1.1.4 |
| shapely | yes (geometry) | **installed this session (Step 15)** | 2.1.2 |
| pyproj | yes (CRS transforms) | **installed this session (Step 15)** | 3.8.0 |
| fiona | yes (geopandas backend) | **installed this session (Step 15)** | 1.10.1 |
| rioxarray | used by one existing module | **installed this session (Step 15)** | 0.23.0 |
| tensorflow | yes (DNN/CNN/QI-CNN) | **installed this session (Step 15)**, CPU build | 2.21.0 |
| joblib | yes (model persistence) | already present | 1.5.3 |
| PyYAML | yes (`config.yaml`) | already present | 6.0.3 |
| matplotlib | yes (figures) | already present | 3.10.8 |
| pytest | yes (test runner) | **installed this session (Step 15)** | 9.1.1 |
| PyTorch | not used anywhere in this project | not installed | n/a |
| QGIS | not used — all GIS done with rasterio/geopandas | not installed | n/a |

No unnecessary software was installed; PyTorch and QGIS were checked against actual imports in the codebase (`grep -r "^import torch\|^import qgis" src/` — no matches) and correctly left out.

## Full test suite result

```
$ python3 -m pytest tests/ -q
........................................................................ [ 78%]
....................                                                     [100%]
92 passed in 4.33s
```

**ALL 92 PROJECT TESTS PASS.**

## Test files and what each guards

| File | Tests | Covers |
|---|---|---|
| `tests/test_environment.py` | 64 | Package imports, config loading, directory structure, path conventions (pre-existing, Step 1) |
| `tests/test_step16_feature_dataset.py` | 9 | `final_groundwater_features_v2.csv` shape, no missing/inf/NoData, no constant features, well-density leakage exclusion, no vulnerability columns, 9-band stack alignment |
| `tests/test_step17_pipeline.py` | 8 | 8-band stack verification, no well-density anywhere in the potential pipeline, lossless circular aspect encoding, QIEA correctness/reproducibility, spatial-CV fold disjointness/buffering/DRY coverage, target-not-a-feature, no vulnerability terms in Step 17 code |
| `tests/test_step17_final.py` | 11 | 8-band stack has no well-density band, final map files exist and are grid-aligned, potential index bounded [0,1], 5 classes present at roughly equal area, all four model families + both ablations + diagnostic are in the comparison table (no cherry-picking), QIEA and random search are both reported, no affirmative quantum-hardware claims anywhere in reports/code, the CGWB negative R² is not hidden, no vulnerability terms in Step 17 model/optimization/visualization code, title unchanged, feature table row count matches Step 16 |

## Fixes made to reach a passing state

1. `test_no_quantum_hardware_claims_in_docs_or_code` (written this session) initially flagged the disclaimer sentence in `STEP17_MODEL_COMPARISON.md` itself (which correctly denies using real quantum computation) as if it were a banned claim, because it searched for bare phrases rather than affirmative claims. Fixed by checking for affirmative-claim wording specifically — re-run, passes.
2. `build_final_feature_dataset.py` (Step 16, carried into this session): the CGWB "latest reading" bug (string-sorting quarter labels instead of parsing them as dates) was caught by cross-checking against the Step 13 table and fixed before Step 17 began; re-verified with 0.0 difference.

No other test failures occurred; no test was weakened, skipped, or deleted to make the suite pass.
