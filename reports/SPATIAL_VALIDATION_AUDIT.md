# SPATIAL VALIDATION AUDIT (Step 17)

Supersedes `SPATIAL_VALIDATION_FINAL.md` (Step 13) for the classification target only; the Step 13 regression split is untouched (see `reports/CGWB_DEPTH_EXPERIMENT.md` for its own, redesigned split).

## Why the Step 9/12/13 classification split was replaced

The original split (`results/data/{train,validation,test}_samples.csv`) was a single fixed train/validation/test partition with only 4 DRY wells in each of validation and test — too few for a stable estimate of minority-class metrics, and it gives only one train/test draw rather than a distribution of results. Step 17 needed repeated, buffered, spatially-blocked folds for honest comparison across four model families (RF, DNN, CNN, QI-CNN). **The old split files are kept, unmodified**, and `MODEL_COMPARISON_STEP11_FINAL.csv` (which used them) is not altered — this is an addition, not an overwrite.

## New method: buffered spatial block K-fold (`src/validation/spatial_cv.py`)

1. Reproject well points to EPSG:32643 (metres).
2. Assign each well to a 5 km × 5 km block.
3. `StratifiedGroupKFold` (5 folds, seed=42) assigns whole blocks to folds, stratified so DRY wells are spread across folds as evenly as the block structure allows.
4. **Buffer:** any training-fold well within 2,000 m of a test-fold well is dropped from that fold's training set (verified: minimum test→train distance across all 5 folds is ≥1,999 m — the 1 m shortfall is floating-point rounding on a boundary block).
5. Every well appears in exactly one test fold; no spatial block is ever split across train and test in the same fold (verified by test: `test_spatial_cv_folds_are_disjoint_buffered_and_cover_all_dry`, `tests/test_step17_pipeline.py`).

## Fold composition (from `outputs/metrics/step17_cv_fold_audit.csv`)

| Fold | n train | n test | DRY train | DRY test | rows dropped by buffer | min test→train dist (m) |
|---|---|---|---|---|---|---|
| 0 | 3,933 | 1,214 | 18 | 4 | 929 | 2,002 |
| 1 | 3,844 | 1,216 | 18 | 4 | 1,016 | 2,002 |
| 2 | 3,914 | 1,217 | 13 | 8 | 945 | 2,002 |
| 3 | 3,868 | 1,215 | 20 | 5 | 993 | 2,000 |
| 4 | 3,716 | 1,214 | 18 | 4 | 1,146 | 2,000 |

Every fold has DRY wells on both sides. Random seed: **42**, fixed across every model and both optimisers (QIEA and the random-search control) for reproducibility.

## Model-selection discipline

For RF/DNN/CNN, only the training fold is used for fitting; the DNN and QI-CNN additionally hold out a **spatial block subset of the training fold** for early stopping / model selection (`inner_block_split`, `src/models/step17_common.py`) — the outer test fold is never used for any tuning decision. The quantum-inspired optimiser's fitness function is computed on 2 **inner, buffered spatial folds carved out of the outer training fold only** (`src/models/step17_run_qi_cnn.py`); the outer test fold is touched exactly once, to score the already-selected configuration.

## Honest limitation: this is not a test of cross-region generalisation

All 25 DRY wells sit inside one ~19 × 9 km cluster (0.53% of the district). A spatial block/buffer split **cannot** remove that cluster from training while leaving any DRY wells to learn from — doing so would leave zero positive training examples, which is not a usable split. The chosen blocks (5 km, smaller than the cluster) mean neighbouring parts of the same cluster remain in training even when a given sub-block is held out for testing. **What this CV design measures is generalisation to nearby, previously-unseen wells within and around the known DRY cluster — not generalisation to a different, unseen region of the district.** This limitation is stated wherever CV results are reported (`reports/STEP17_MODEL_COMPARISON.md`, `reports/FINAL_LIMITATIONS.md`) and is not something a different split choice could fix given only 25 real DRY wells.

## Reproducibility

`python3 src/validation/spatial_cv.py` regenerates and audits the folds. `tests/test_step17_pipeline.py::test_spatial_cv_folds_are_disjoint_buffered_and_cover_all_dry` re-checks disjointness, the buffer, and full DRY coverage on every test run.
