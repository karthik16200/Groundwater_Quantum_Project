"""
build_final_feature_dataset.py
-------------------------------
STEP 16: rebuilds the final groundwater-potential feature dataset from
the verified GIS layers (Step 15) - the well-status (PERENNIAL/DRY)
proxy target and the real CGWB depth-to-water target, on the shared
9-feature terrain/hydrology schema, unioned into one table exactly as
Step 13 first did (this script makes that step reproducible - it was
previously done without a saved script).

Scope: groundwater potential ONLY. No vulnerability feature, target,
or index is read, computed, or written by this script.

Feature rasters used (all verified pixel-aligned in Step 15, EPSG:32643,
90 m, 2064x1909 - see STEP15_FINAL_GIS_INTEGRATION_REPORT.md):
    elevation_m, slope_deg, aspect_deg (-> aspect_sin/cos),
    profile_curvature, twi, drainage_density_km_per_km2,
    dist_to_drainage_m, dist_to_waterbody_m

well_density_per_km2 is deliberately EXCLUDED from the well-status
samples (self-inclusion leakage - see FEATURE_AUDIT.md) but IS included
for the CGWB depth samples, since those are independent monitoring
stations, not the same points the density layer was built from.

Rainfall, soil, geology/lithology, LULC, NDVI, and lineament features
are NOT included: none of these layers exist in this project (see
MISSING_DATA.md, STEP15_FINAL_GIS_INTEGRATION_REPORT.md). No column is
created for a layer that was not actually obtained.

Outputs:
    data/processed/final_groundwater_features_v2.csv
    gis/derived/Anantapur_FeatureStack_UTM43N.tif  (multi-band raster,
        one band per feature, for future spatial-CNN patch extraction)

Run: python3 src/features/build_final_feature_dataset.py
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]

WELLS_PATH = PROJECT_ROOT / "gis/derived/Anantapur_Wells_UTM43N_clipped.gpkg"
CGWB_STATION_CSV = PROJECT_ROOT / "data/groundwater/Anantapur_CGWB_WaterLevel_long.csv"
OUT_CSV = PROJECT_ROOT / "data/processed/final_groundwater_features_v2.csv"
OUT_STACK = PROJECT_ROOT / "gis/derived/Anantapur_FeatureStack_UTM43N.tif"

# Shared terrain/hydrology feature rasters - all verified aligned in Step 15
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
WELL_DENSITY_RASTER = "gis/derived/Anantapur_WellDensity_UTM43N.tif"

SHARED_FEATURE_COLS = list(FEATURE_RASTERS.keys()) + ["aspect_sin", "aspect_cos"]


def sample_raster(rel_path: str, xs, ys) -> np.ndarray:
    with rasterio.open(PROJECT_ROOT / rel_path) as src:
        vals = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype="float64")
        vals = np.where(vals == src.nodata, np.nan, vals)
    return vals


def add_terrain_features(df: pd.DataFrame, xs_utm, ys_utm) -> pd.DataFrame:
    for feat_name, rel_path in FEATURE_RASTERS.items():
        df[feat_name] = sample_raster(rel_path, xs_utm, ys_utm)
    aspect_rad = np.radians(df["aspect_deg"])
    df["aspect_sin"] = np.sin(aspect_rad)
    df["aspect_cos"] = np.cos(aspect_rad)
    return df


def build_well_status_samples() -> pd.DataFrame:
    """PERENNIAL/DRY proxy target, well_density excluded (leakage)."""
    wells_utm = gpd.read_file(WELLS_PATH)
    labeled = wells_utm[wells_utm["well_type"].isin(["PERENNIAL", "DRY"])].copy()

    xs_utm = labeled.geometry.x.values
    ys_utm = labeled.geometry.y.values
    labeled_wgs84 = labeled.to_crs("EPSG:4326")

    df = pd.DataFrame({
        "sample_id": labeled["unique_id"].values if "unique_id" in labeled.columns
        else [f"well_{i}" for i in range(len(labeled))],
        "latitude": labeled_wgs84.geometry.y.values,
        "longitude": labeled_wgs84.geometry.x.values,
    })
    df = add_terrain_features(df, xs_utm, ys_utm)
    df["well_density_per_km2"] = np.nan  # explicitly absent - leakage, not just missing data

    df["target_type"] = "well_status_proxy"
    df["target_value"] = (labeled["well_type"].values == "PERENNIAL").astype(int)
    df["target_label"] = labeled["well_type"].values
    df["source_dataset"] = "SOI Wells (Step 2/6)"

    n_before = len(df)
    invalid_mask = df[SHARED_FEATURE_COLS].isna().any(axis=1)
    df = df[~invalid_mask].reset_index(drop=True)
    n_after_nodata = len(df)

    dup_mask = df.duplicated(subset=["latitude", "longitude"], keep="first")
    df = df[~dup_mask].reset_index(drop=True)

    print(f"[well_status_proxy] {n_before} labeled wells -> "
          f"{n_after_nodata} after NoData filter -> {len(df)} after duplicate filter.")
    return df


def build_depth_regression_samples() -> pd.DataFrame:
    """Real CGWB depth-to-water target; well_density INCLUDED (no leakage - independent stations)."""
    obs = pd.read_csv(CGWB_STATION_CSV)
    station_summary = (
        obs.groupby(["WLCODE", "LAT", "LON", "SITE_TYPE"])
        .agg(
            n_observations=("depth_to_water_m", "count"),
            mean_depth_to_water_m=("depth_to_water_m", "mean"),
        )
        .reset_index()
    )
    # latest reading per station, for a single representative value alongside the mean
    # NOTE: 'quarter' is a string like "Nov 2016" - must be parsed as a date;
    # string max() would sort alphabetically ("Nov 2008" > "Aug 2016") and is wrong.
    obs = obs.copy()
    obs["_qdate"] = pd.to_datetime(obs["quarter"], format="%b %Y")
    latest = obs.loc[obs.groupby("WLCODE")["_qdate"].idxmax()][["WLCODE", "quarter", "depth_to_water_m"]]
    latest = latest.rename(columns={"quarter": "latest_quarter", "depth_to_water_m": "latest_depth_to_water_m"})
    station_summary = station_summary.merge(latest, on="WLCODE")

    gdf = gpd.GeoDataFrame(
        station_summary,
        geometry=gpd.points_from_xy(station_summary["LON"], station_summary["LAT"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:32643")

    xs_utm = gdf.geometry.x.values
    ys_utm = gdf.geometry.y.values

    df = pd.DataFrame({
        "sample_id": gdf["WLCODE"].values,
        "latitude": station_summary["LAT"].values,
        "longitude": station_summary["LON"].values,
    })
    df = add_terrain_features(df, xs_utm, ys_utm)
    df["well_density_per_km2"] = sample_raster(WELL_DENSITY_RASTER, xs_utm, ys_utm)

    df["target_type"] = "measured_depth_to_water_m"
    df["target_value"] = station_summary["latest_depth_to_water_m"].values  # matches Step 13 / RF-regression target definition
    df["target_label"] = station_summary["SITE_TYPE"].values
    df["source_dataset"] = "CGWB via craigdsouza/cgwb (Step 13)"
    df["n_observations"] = station_summary["n_observations"].values
    df["mean_depth_to_water_m"] = station_summary["mean_depth_to_water_m"].values
    df["latest_depth_to_water_m"] = station_summary["latest_depth_to_water_m"].values
    df["latest_quarter"] = station_summary["latest_quarter"].values

    n_before = len(df)
    invalid_mask = df[SHARED_FEATURE_COLS].isna().any(axis=1)
    df = df[~invalid_mask].reset_index(drop=True)
    print(f"[measured_depth_to_water_m] {n_before} stations -> {len(df)} after NoData filter.")
    return df


def write_feature_stack() -> None:
    """Stack the 8 shared terrain rasters (+ well density as a 9th band, NaN-safe)
    into one multi-band GeoTIFF for future spatial-CNN patch extraction."""
    band_order = list(FEATURE_RASTERS.keys()) + [WELL_DENSITY_RASTER]
    band_paths = [PROJECT_ROOT / p for p in FEATURE_RASTERS.values()] + [PROJECT_ROOT / WELL_DENSITY_RASTER]

    with rasterio.open(band_paths[0]) as ref:
        profile = ref.profile.copy()

    profile.update(count=len(band_paths), dtype="float32")

    OUT_STACK.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(OUT_STACK, "w", **profile) as dst:
        for i, p in enumerate(band_paths, start=1):
            with rasterio.open(p) as src:
                arr = src.read(1).astype("float32")
                nodata = src.nodata
                if nodata is not None:
                    arr = np.where(arr == nodata, profile["nodata"], arr)
                dst.write(arr, i)
        band_names = list(FEATURE_RASTERS.keys()) + ["well_density_per_km2"]
        dst.descriptions = tuple(band_names)
    print(f"Wrote {len(band_paths)}-band feature stack to {OUT_STACK}")


def main() -> None:
    well_df = build_well_status_samples()
    depth_df = build_depth_regression_samples()

    common_cols = [
        "sample_id", "latitude", "longitude",
        *SHARED_FEATURE_COLS, "well_density_per_km2",
        "target_type", "target_value", "target_label", "source_dataset",
    ]
    extra_cols = ["n_observations", "mean_depth_to_water_m", "latest_depth_to_water_m", "latest_quarter"]

    well_df_out = well_df[common_cols].copy()
    for c in extra_cols:
        well_df_out[c] = np.nan

    depth_df_out = depth_df[common_cols + extra_cols].copy()

    final_df = pd.concat([well_df_out, depth_df_out], ignore_index=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV} - {len(final_df)} rows, {final_df.shape[1]} columns "
          f"({len(well_df_out)} well_status_proxy + {len(depth_df_out)} measured_depth_to_water_m)")

    write_feature_stack()


if __name__ == "__main__":
    main()
