"""
build_train_val_test_split.py
--------------------------------
Step 9: three-way train/validation/test split for
groundwater_potential_dataset.csv, extending Step 8's hybrid
approach (spatial block for the spread-out majority class,
stratified random for the tightly-clustered minority class) from a
two-way to a three-way split.

Ratios: 70% train / 15% validation / 15% test, by SAMPLE COUNT (not
block count), since the 14 occupied blocks don't divide evenly by
block count alone.

See reports/validation_strategy.md for the full comparison of
candidate strategies (random split, spatial block, spatial CV,
well-based validation) and why this hybrid was selected.

Run: python3 src/preprocessing/build_train_val_test_split.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_CSV = PROJECT_ROOT / "data/processed/groundwater_potential_dataset.csv"
TRAIN_OUT = PROJECT_ROOT / "results/data/train_samples.csv"
VAL_OUT = PROJECT_ROOT / "results/data/validation_samples.csv"
TEST_OUT = PROJECT_ROOT / "results/data/test_samples.csv"

N_BLOCKS_LAT = 4
N_BLOCKS_LON = 4
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
RANDOM_STATE = 42


def main() -> None:
    df = pd.read_csv(IN_CSV)

    lat_bins = np.linspace(df.latitude.min(), df.latitude.max(), N_BLOCKS_LAT + 1)
    lon_bins = np.linspace(df.longitude.min(), df.longitude.max(), N_BLOCKS_LON + 1)
    df["block_lat"] = np.clip(np.digitize(df.latitude, lat_bins) - 1, 0, N_BLOCKS_LAT - 1)
    df["block_lon"] = np.clip(np.digitize(df.longitude, lon_bins) - 1, 0, N_BLOCKS_LON - 1)
    df["block_id"] = df["block_lat"].astype(str) + "_" + df["block_lon"].astype(str)

    majority = df[df["target_well_status"] == 1].copy()
    minority = df[df["target_well_status"] == 0].copy()
    print(f"Majority (Perennial): {len(majority)}, Minority (Dry): {len(minority)}")

    # --- Majority: assign whole blocks to train/val/test by cumulative SAMPLE count ---
    block_counts = majority.groupby("block_id").size()
    rng = np.random.default_rng(RANDOM_STATE)
    shuffled_blocks = rng.permutation(block_counts.index.values)

    total = block_counts.sum()
    cum = 0
    block_assignment = {}
    for b in shuffled_blocks:
        cum_frac_before = cum / total
        block_assignment[b] = (
            "train" if cum_frac_before < TRAIN_FRAC
            else "validation" if cum_frac_before < TRAIN_FRAC + VAL_FRAC
            else "test"
        )
        cum += block_counts[b]

    majority["split"] = majority["block_id"].map(block_assignment)
    print("\nMajority block assignment (block_id: split, n_wells):")
    for b in shuffled_blocks:
        print(f"  {b}: {block_assignment[b]} (n={block_counts[b]})")
    print(majority["split"].value_counts())

    # --- Minority: stratified-random three-way split among themselves ---
    min_train, min_rest = train_test_split(
        minority, train_size=TRAIN_FRAC, random_state=RANDOM_STATE, shuffle=True
    )
    min_val, min_test = train_test_split(
        min_rest, train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC), random_state=RANDOM_STATE, shuffle=True
    )
    min_train = min_train.copy(); min_train["split"] = "train"
    min_val = min_val.copy(); min_val["split"] = "validation"
    min_test = min_test.copy(); min_test["split"] = "test"
    print(f"\nMinority split: train={len(min_train)}, validation={len(min_val)}, test={len(min_test)}")

    out = pd.concat([majority, min_train, min_val, min_test], ignore_index=True)
    print(f"\nFinal split sizes: {out['split'].value_counts().to_dict()}")
    print("Class balance by split:")
    print(out.groupby("split")["target_well_status"].value_counts())

    keep_cols = ["sample_id", "latitude", "longitude"] + [
        c for c in out.columns if c not in
        ("sample_id", "latitude", "longitude", "split", "block_lat", "block_lon", "block_id")
    ]

    for split_name, out_path in [("train", TRAIN_OUT), ("validation", VAL_OUT), ("test", TEST_OUT)]:
        subset = out[out["split"] == split_name][keep_cols]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        subset.to_csv(out_path, index=False)
        print(f"Saved {out_path} ({len(subset)} rows)")


if __name__ == "__main__":
    main()
