"""
generate_terrain_and_hydrology_features.py
---------------------------------------------
Step 5 feature engineering: generates every scientifically justified
GIS feature that real data in this project actually supports.

Requires: gis/derived/Anantapur_DEM_90m_UTM43N.tif (Step 4 output),
gis/derived/Anantapur_Waterbodies_UTM43N_clipped.gpkg,
gis/derived/Anantapur_Wells_UTM43N_clipped.gpkg,
gis/derived/Anantapur_TubeWells_UTM43N_clipped.gpkg.

Outputs (all in gis/derived/, all on the common 90m/EPSG:32643 grid):
  Anantapur_Aspect_degrees_UTM43N.tif
  Anantapur_ProfileCurvature_UTM43N.tif
  Anantapur_TWI_UTM43N.tif
  Anantapur_DrainageNetwork_DEMderived_UTM43N.tif
  Anantapur_DrainageDensity_UTM43N.tif
  Anantapur_DistanceToDrainage_UTM43N.tif
  Anantapur_DistanceToWaterbody_UTM43N.tif
  Anantapur_WellDensity_UTM43N.tif

See reports/feature_engineering_report.md for full method
documentation, thresholds chosen, and validation results.

Run: python3 src/features/generate_terrain_and_hydrology_features.py
"""
from pathlib import Path

import numpy as np
import rasterio
import geopandas as gpd
from rasterio.features import rasterize
from scipy import ndimage

# numpy>=2.0 removed np.in1d; pysheds (as of this writing) still calls it.
if not hasattr(np, "in1d"):
    np.in1d = np.isin

from pysheds.grid import Grid  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEM_PATH = PROJECT_ROOT / "gis/derived/Anantapur_DEM_90m_UTM43N.tif"
WATERBODY_PATH = PROJECT_ROOT / "gis/derived/Anantapur_Waterbodies_UTM43N_clipped.gpkg"
WELLS_PATH = PROJECT_ROOT / "gis/derived/Anantapur_Wells_UTM43N_clipped.gpkg"
TUBEWELLS_PATH = PROJECT_ROOT / "gis/derived/Anantapur_TubeWells_UTM43N_clipped.gpkg"
OUT_DIR = PROJECT_ROOT / "gis/derived"

CELL = 90.0
STREAM_THRESHOLD_KM2 = 1.0
DENSITY_RADIUS_M = 1000.0


def circular_kernel(radius_m: float, cell: float) -> np.ndarray:
    r_cells = int(round(radius_m / cell))
    yy, xx = np.mgrid[-r_cells:r_cells + 1, -r_cells:r_cells + 1]
    return ((xx**2 + yy**2) <= r_cells**2).astype("float64")


def main() -> None:
    with rasterio.open(DEM_PATH) as src:
        dem = src.read(1).astype("float64")
        nodata = src.nodata
        profile = src.profile.copy()
        xres, yres = src.res
        transform = src.transform
        shape = src.shape
    valid_mask = dem != nodata
    dem_f = np.where(valid_mask, dem, np.nan)

    # ---------- Topography ----------
    dzdy, dzdx = np.gradient(dem_f, yres, xres)

    aspect_rad = np.arctan2(dzdy, -dzdx)
    aspect_deg = 90.0 - np.degrees(aspect_rad)
    aspect_deg = np.mod(aspect_deg, 360.0)
    _write(OUT_DIR / "Anantapur_Aspect_degrees_UTM43N.tif", aspect_deg, valid_mask, profile)

    d2zdx2 = np.gradient(dzdx, xres, axis=1)
    d2zdy2 = np.gradient(dzdy, yres, axis=0)
    d2zdxdy = np.gradient(dzdx, yres, axis=0)
    p = dzdx**2 + dzdy**2
    q = p + 1
    curvature = -(d2zdx2 * dzdx**2 + 2 * d2zdxdy * dzdx * dzdy + d2zdy2 * dzdy**2) / (p * np.sqrt(q)**3 + 1e-12)
    curvature = np.where(p < 1e-10, -(d2zdx2 + d2zdy2), curvature)
    _write(OUT_DIR / "Anantapur_ProfileCurvature_UTM43N.tif", curvature, valid_mask, profile)

    # ---------- Hydrology: flow direction/accumulation via pysheds ----------
    grid = Grid.from_raster(str(DEM_PATH))
    dem_grid = grid.read_raster(str(DEM_PATH))
    conditioned = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem_grid)))
    fdir = grid.flowdir(conditioned)
    acc = np.array(grid.accumulation(fdir))

    cell_area_km2 = (CELL * CELL) / 1e6
    thresh_cells = STREAM_THRESHOLD_KM2 / cell_area_km2
    stream_mask = (acc >= thresh_cells) & valid_mask
    _write(OUT_DIR / "Anantapur_DrainageNetwork_DEMderived_UTM43N.tif",
           stream_mask.astype("float32"), valid_mask, profile, dtype="int16", is_binary=True)

    kernel = circular_kernel(DENSITY_RADIUS_M, CELL)
    window_area_km2 = kernel.sum() * cell_area_km2
    stream_len_sum = ndimage.convolve(stream_mask.astype("float64"), kernel, mode="constant", cval=0.0) * (CELL / 1000.0)
    drainage_density = stream_len_sum / window_area_km2
    _write(OUT_DIR / "Anantapur_DrainageDensity_UTM43N.tif", drainage_density, valid_mask, profile)

    dist_to_stream = ndimage.distance_transform_edt(~stream_mask, sampling=(CELL, CELL))
    _write(OUT_DIR / "Anantapur_DistanceToDrainage_UTM43N.tif", dist_to_stream, valid_mask, profile)

    # ---------- TWI ----------
    slope_deg_path = OUT_DIR / "Anantapur_Slope_degrees_UTM43N.tif"
    with rasterio.open(slope_deg_path) as s:
        slope_deg = s.read(1)
    tan_slope = np.tan(np.radians(slope_deg))
    tan_slope_safe = np.where(tan_slope < 0.001, 0.001, tan_slope)
    specific_catchment_area = (acc + 1) * CELL
    twi = np.log(specific_catchment_area / tan_slope_safe)
    _write(OUT_DIR / "Anantapur_TWI_UTM43N.tif", twi, valid_mask, profile)

    # ---------- Distance to real waterbodies ----------
    wb = gpd.read_file(WATERBODY_PATH)
    wb_mask = rasterize([(g, 1) for g in wb.geometry], out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)
    dist_to_wb = ndimage.distance_transform_edt(~wb_mask, sampling=(CELL, CELL))
    _write(OUT_DIR / "Anantapur_DistanceToWaterbody_UTM43N.tif", dist_to_wb, valid_mask, profile)

    # ---------- Well/tube-well density ----------
    wells = gpd.read_file(WELLS_PATH)
    tw = gpd.read_file(TUBEWELLS_PATH)

    def points_to_grid(gdf):
        counts = np.zeros(shape, dtype="float64")
        rows, cols = rasterio.transform.rowcol(transform, gdf.geometry.x.values, gdf.geometry.y.values)
        rows, cols = np.array(rows), np.array(cols)
        ok = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
        np.add.at(counts, (rows[ok], cols[ok]), 1)
        return counts

    combined_counts = points_to_grid(wells) + points_to_grid(tw)
    well_density = ndimage.convolve(combined_counts, kernel, mode="constant", cval=0.0) / window_area_km2
    _write(OUT_DIR / "Anantapur_WellDensity_UTM43N.tif", well_density, valid_mask, profile)

    print("All Step 5 features generated successfully.")


def _write(path: Path, array: np.ndarray, valid_mask: np.ndarray, profile: dict, dtype="float32", is_binary=False):
    nodata_val = -9999
    out = np.where(valid_mask & np.isfinite(array), array, nodata_val).astype(dtype)
    prof = profile.copy()
    prof.update(dtype=dtype, nodata=nodata_val)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(out, 1)


if __name__ == "__main__":
    main()
