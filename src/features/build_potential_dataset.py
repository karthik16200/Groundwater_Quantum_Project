"""
build_potential_dataset.py
-----------------------------
Step 7: builds data/processed/groundwater_potential_dataset.csv from
the real, validated Wells layer (Step 6's Primary target: well_type
in {PERENNIAL, DRY}) and the real Step-5 terrain/hydrology covariates.

Deliberately EXCLUDES well_density as a feature (it is computed from
the same well points being labeled - including it would leak the
target into the features via a circular relationship). Well density
remains a legitimate feature for the vulnerability dataset, which
does not use wells as its labeled unit.

Run: python3 src/features/build_potential_dataset.py
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WELLS_PATH = PROJECT_ROOT / "gis/derived/Anantapur_Wells_UTM43N_clipped.gpkg"
OUT_CSV = PROJECT_ROOT / "data/processed/groundwater_potential_dataset.csv"

# Feature rasters used (well_density intentionally excluded - see docstring)
FEATURE_RASTERS = {
    "elevation_m": "gis/derived/Anantapur_DEM_90m_UTM43N.tif",
    "slope_deg": "gis/derived/Anantapur_Slope_degrees_UTM43N.tif",
    "aspect_deg": "gis/derived/Anantapur_Aspect_degrees_UTM43N.tif",
    "profile_curvature": "gis/derived/Anantapur_ProfileCurvature_UTM43N.tif",
    "twi": "gis/derived/Anantapur_TWI_UTM43N.tif",
    "drainage_density_km_per_km2": "gis/derived/Anantapur_DrainageDensity_UTM43N.tif",
    "dist_to_drainage_m": "gis/derived/Anantapur_DistanceToDrainage_UTM43N.tif",
    "dist_to_waterbody_m": "gis/derived/Anantapur_DistanceToWaterbody_UTM43N.tif",
}


def sample_raster(rel_path: str, xs, ys) -> np.ndarray:
    with rasterio.open(PROJECT_ROOT / rel_path) as src:
        vals = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype="float64")
        vals = np.where(vals == src.nodata, np.nan, vals)
    return vals


def main() -> None:
    wells_utm = gpd.read_file(WELLS_PATH)
    labeled = wells_utm[wells_utm["well_type"].isin(["PERENNIAL", "DRY"])].copy()
    print(f"Loaded {len(wells_utm)} wells; {len(labeled)} have a real Perennial/Dry label.")

    # Sample coordinates in the projected CRS (for raster extraction)
    xs_utm = labeled.geometry.x.values
    ys_utm = labeled.geometry.y.values

    # Also get lat/lon in WGS84 for human-readable output, per instructions
    labeled_wgs84 = labeled.to_crs("EPSG:4326")
    lats = labeled_wgs84.geometry.y.values
    lons = labeled_wgs84.geometry.x.values

    rows = pd.DataFrame({
        "sample_id": labeled["unique_id"].values if "unique_id" in labeled.columns else np.arange(len(labeled)),
        "latitude": lats,
        "longitude": lons,
    })

    for feat_name, rel_path in FEATURE_RASTERS.items():
        rows[feat_name] = sample_raster(rel_path, xs_utm, ys_utm)

    # Handle the circular (not simply continuous) nature of aspect explicitly
    aspect_rad = np.radians(rows["aspect_deg"])
    rows["aspect_sin"] = np.sin(aspect_rad)
    rows["aspect_cos"] = np.cos(aspect_rad)

    # Target: 1 = Perennial (water available), 0 = Dry (no water) - real, surveyor-recorded
    rows["target_well_status"] = (labeled["well_type"].values == "PERENNIAL").astype(int)
    rows["source_well_type"] = labeled["well_type"].values  # keep original label visible too

    n_before = len(rows)

    # --- Filtering rule 1: remove rows where ANY feature is NoData/NaN ---
    feature_cols = list(FEATURE_RASTERS.keys()) + ["aspect_sin", "aspect_cos"]
    invalid_mask = rows[feature_cols].isna().any(axis=1)
    n_invalid = int(invalid_mask.sum())
    rows = rows[~invalid_mask].reset_index(drop=True)
    print(f"Filtering rule 1 (NoData in any feature): removed {n_invalid} of {n_before} rows.")

    # --- Filtering rule 2: remove exact-duplicate coordinates (keep first) ---
    n_before_dup = len(rows)
    dup_mask = rows.duplicated(subset=["latitude", "longitude"], keep="first")
    n_dup = int(dup_mask.sum())
    rows = rows[~dup_mask].reset_index(drop=True)
    print(f"Filtering rule 2 (exact duplicate coordinates): removed {n_dup} of {n_before_dup} rows.")

    print(f"Final dataset: {len(rows)} rows (from {n_before} originally labeled wells).")
    print(f"Class balance: {rows['target_well_status'].value_counts().to_dict()}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    main()
