"""
spatial_split.py
------------------
Step 8: train/test split for groundwater_potential_dataset.csv.

Step 7 found that PERENNIAL wells are spread along the district
perimeter while all 25 DRY wells sit in one small NW cluster
(~9km x 19km). A pure random split would leak boundary-proximity
information between train/test; a pure spatial-block split (tested
here first) puts ALL 25 Dry wells in a single block group, leaving
the other split with zero minority-class examples - not usable for
evaluation either.

Resolution adopted (documented, not a default choice):
- Majority class (Perennial, n=6,051): spatial BLOCK split - the
  district bounding box is divided into a 4x4 grid; whole blocks are
  randomly assigned to train/test, so no Perennial well's near
  neighbours leak across the split.
- Minority class (Dry, n=25): STRATIFIED RANDOM split among
  themselves only. Spatial holdout is not meaningful for a single
  tight cluster this small - it would just assign all-or-nothing.
  A stratified random split at least gives both sides some real
  examples of the rare class, at the cost of a small amount of local
  spatial leakage for that class specifically. This trade-off is
  stated explicitly, not hidden.

Run: python3 src/preprocessing/spatial_split.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_CSV = PROJECT_ROOT / "data/processed/groundwater_potential_dataset.csv"
OUT_CSV = PROJECT_ROOT / "data/processed/groundwater_potential_dataset_split.csv"

N_BLOCKS_LAT = 4
N_BLOCKS_LON = 4
TEST_FRACTION_BLOCKS = 0.25  # of the 16 blocks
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

    # --- Majority: spatial block split ---
    rng = np.random.default_rng(RANDOM_STATE)
    unique_blocks = majority["block_id"].unique()
    n_test_blocks = max(1, int(round(TEST_FRACTION_BLOCKS * len(unique_blocks))))
    test_blocks = set(rng.choice(unique_blocks, size=n_test_blocks, replace=False))
    majority["split"] = np.where(majority["block_id"].isin(test_blocks), "test", "train")
    print(f"Majority: {len(unique_blocks)} occupied blocks, {len(test_blocks)} assigned to test: {sorted(test_blocks)}")
    print(majority["split"].value_counts())

    # --- Minority: stratified random split among themselves ---
    min_train, min_test = train_test_split(
        minority, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
    )
    min_train = min_train.copy(); min_train["split"] = "train"
    min_test = min_test.copy(); min_test["split"] = "test"
    print(f"\nMinority: {len(min_train)} train, {len(min_test)} test (stratified random - see docstring for why)")

    out = pd.concat([majority, min_train, min_test], ignore_index=True)
    print(f"\nFinal split sizes: {out['split'].value_counts().to_dict()}")
    print("Class balance by split:")
    print(out.groupby("split")["target_well_status"].value_counts())

    out.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()
