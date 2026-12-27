"""
check_spatial_autocorrelation.py
-----------------------------------
Step 9: quantifies real spatial autocorrelation in the groundwater
potential dataset - nearest-neighbor label agreement and feature
similarity vs. random pairs. This is the empirical evidence behind
reports/validation_strategy.md's rejection of a plain random split.

Run: python3 src/preprocessing/check_spatial_autocorrelation.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_CSV = PROJECT_ROOT / "data/processed/groundwater_potential_dataset.csv"
FEATURE_COLS = ["elevation_m", "slope_deg", "twi", "dist_to_waterbody_m"]


def main() -> None:
    df = pd.read_csv(IN_CSV)
    coords = df[["longitude", "latitude"]].values
    tree = cKDTree(coords)

    dist, idx = tree.query(coords, k=2)
    nn_dist = dist[:, 1]
    nn_idx = idx[:, 1]

    nn_match = (df["target_well_status"].values == df["target_well_status"].values[nn_idx])
    p1 = df["target_well_status"].mean()
    baseline = p1**2 + (1 - p1)**2
    print(f"Nearest-neighbor label agreement rate: {nn_match.mean():.4f}")
    print(f"Baseline if labels were spatially random: ~{baseline:.4f}")
    print(f"Median nearest-neighbor distance: {np.median(nn_dist):.5f} deg (~{np.median(nn_dist)*111000:.0f} m)")

    rng = np.random.default_rng(42)
    rand_idx = rng.permutation(len(df))
    print()
    for c in FEATURE_COLS:
        nn_diff = np.abs(df[c].values - df[c].values[nn_idx]).mean()
        rand_diff = np.abs(df[c].values - df[c].values[rand_idx]).mean()
        print(f"{c}: nearest-neighbor mean|diff|={nn_diff:.3f} vs random-pair={rand_diff:.3f} (ratio {rand_diff/nn_diff:.1f}x)")


if __name__ == "__main__":
    main()
