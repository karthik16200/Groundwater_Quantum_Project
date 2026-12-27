"""
inspect_potential_target_evidence.py
--------------------------------------
Step 6: inspects the SOI Wells layer's `well_type` field (the only
real water-status evidence in this project) and compares terrain/
hydrology covariates between PERENNIAL and DRY wells as a sanity
check on whether the resulting target is learnable.

This does NOT train a model. It only tabulates real values.

Run: python3 src/validation/inspect_potential_target_evidence.py
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WELLS_PATH = PROJECT_ROOT / "gis/derived/Anantapur_Wells_UTM43N_clipped.gpkg"

COVARIATES = {
    "Slope_deg": "gis/derived/Anantapur_Slope_degrees_UTM43N.tif",
    "TWI": "gis/derived/Anantapur_TWI_UTM43N.tif",
    "DrainageDensity": "gis/derived/Anantapur_DrainageDensity_UTM43N.tif",
    "DistToDrainage_m": "gis/derived/Anantapur_DistanceToDrainage_UTM43N.tif",
    "DistToWaterbody_m": "gis/derived/Anantapur_DistanceToWaterbody_UTM43N.tif",
    "Elevation_m": "gis/derived/Anantapur_DEM_90m_UTM43N.tif",
    "ProfileCurvature": "gis/derived/Anantapur_ProfileCurvature_UTM43N.tif",
}


def sample_raster(rel_path: str, points_gdf: gpd.GeoDataFrame) -> np.ndarray:
    with rasterio.open(PROJECT_ROOT / rel_path) as src:
        coords = list(zip(points_gdf.geometry.x, points_gdf.geometry.y))
        vals = np.array([v[0] for v in src.sample(coords)])
        vals = np.where(vals == src.nodata, np.nan, vals)
    return vals


def main() -> None:
    wells = gpd.read_file(WELLS_PATH)
    print("well_type distribution:")
    print(wells["well_type"].value_counts(dropna=False))

    perennial = wells[wells["well_type"] == "PERENNIAL"]
    dry = wells[wells["well_type"] == "DRY"]
    print(f"\nPerennial n={len(perennial)}, Dry n={len(dry)}")

    print(f"\n{'Covariate':<20} {'Perennial mean':>15} {'Dry mean':>12} {'Perennial median':>18} {'Dry median':>12}")
    for name, path in COVARIATES.items():
        pv = sample_raster(path, perennial)
        dv = sample_raster(path, dry)
        print(f"{name:<20} {np.nanmean(pv):>15.3f} {np.nanmean(dv):>12.3f} "
              f"{np.nanmedian(pv):>18.3f} {np.nanmedian(dv):>12.3f}")


if __name__ == "__main__":
    main()
