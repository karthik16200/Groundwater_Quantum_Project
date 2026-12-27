# Step 08 — Feature dataset and spatial split development

## Purpose and implementation

Prepared the modelling table and preserved train, validation and test partitions.

Project implementation paths are retained in their canonical folders; this step folder is the ordered guide and does not duplicate code, data, models, or outputs.

### Implementation files

- [`src/features/build_potential_dataset.py`](../../src/features/build_potential_dataset.py)
- [`src/preprocessing/build_potential_preprocessing_pipeline.py`](../../src/preprocessing/build_potential_preprocessing_pipeline.py)
- [`src/preprocessing/build_train_val_test_split.py`](../../src/preprocessing/build_train_val_test_split.py)
- [`src/preprocessing/spatial_split.py`](../../src/preprocessing/spatial_split.py)

## Verified state and interpretation

The later versioned Step 16 feature table and Step 17 spatial out-of-fold assessment are the accepted modelling baseline.

## Main evidence

- [`STEP_1_TO_11_FINAL_AUDIT.md`](../../STEP_1_TO_11_FINAL_AUDIT.md)
- [`SPATIAL_VALIDATION_FINAL.md`](../../SPATIAL_VALIDATION_FINAL.md)
- [`archive/removed_vulnerability_scope/README.md`](../../archive/removed_vulnerability_scope/README.md)
- [`data/processed/groundwater_potential_dataset.csv`](../../data/processed/groundwater_potential_dataset.csv)
- [`data/processed/groundwater_potential_dataset_split.csv`](../../data/processed/groundwater_potential_dataset_split.csv)

See [`FILES.csv`](FILES.csv) for the complete path list. Return to the [Steps 1–33 index](../README.md), the [project-wide file inventory](../../PROJECT_FILE_INDEX.csv), or the [chronology](../../PROJECT_STEP_ORDER_AND_FILE_SUMMARY.md).
