"""Step 25: acquire, clip, align and version a CHIRPS v3 rainfall covariate.

Reads only the Anantapur pixel window from public monthly COGs (HTTP range reads).
It creates a 1998-2016 mean annual precipitation surface (sum of monthly totals
within each year, then mean across the 19 complete years). The output is a
long-term climatological covariate, not rainfall observed at an individual well.
"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from rasterio.warp import reproject, Resampling
from rasterio.enums import Resampling as RioResampling

ROOT = Path(__file__).resolve().parents[2]
START_YEAR, END_YEAR = 1998, 2016
BASE_URL = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/monthly/global/cogs"
BOUNDARY = ROOT / "gis/boundaries/Anantapur_District_Boundary.geojson"
REFERENCE = ROOT / "gis/derived/Anantapur_DEM_90m_UTM43N.tif"
NATIVE_OUT = ROOT / "data/processed/Anantapur_CHIRPSv3_mean_annual_precipitation_1998_2016_native_v2.tif"
ALIGNED_OUT = ROOT / "gis/derived/Anantapur_CHIRPSv3_mean_annual_precipitation_1998_2016_UTM43N_v2.tif"
FEATURES_IN = ROOT / "data/processed/final_groundwater_features_v2.csv"
FEATURES_OUT = ROOT / "data/processed/final_groundwater_features_v3_rainfall.csv"
MANIFEST_OUT = ROOT / "data/external/chirps_v3/STEP25_CHIRPS_PROVENANCE.json"


def fetch_month(year, month, window, expected_shape, expected_transform, crs):
    url = f"{BASE_URL}/chirps-v3.0.{year}.{month:02d}.cog"
    error = None
    for attempt in range(4):
        try:
            with rasterio.Env(GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2",
                              GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MULTIRANGE="NO",
                              GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="NO"):
                with rasterio.open("/vsicurl/" + url) as ds:
                    if ds.driver != "GTiff" or ds.crs.to_epsg() != 4326 or ds.count != 1:
                        raise ValueError(f"Unexpected source metadata in {url}: {ds.profile}")
                    if (ds.width, ds.height) != expected_shape or ds.transform != expected_transform:
                        raise ValueError(f"Source grid mismatch in {url}")
                    arr = ds.read(1, window=window, out_dtype="float32")
                    if ds.nodata is not None:
                        arr[arr == ds.nodata] = np.nan
                    if not np.isfinite(arr).any():
                        raise ValueError(f"No finite values in Anantapur window: {url}")
            return year, month, arr, url
        except Exception as exc:
            error = exc
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to read {url} after 4 attempts: {error}")


def require_complete_feature_coverage(values, df):
    """Reject a candidate feature table if any existing target point is NoData."""
    missing = ~np.isfinite(values)
    if missing.any():
        by_target = df.assign(rainfall_nodata=missing).groupby("target_type")["rainfall_nodata"].sum().to_dict()
        raise ValueError(
            "Rainfall coverage is incomplete at existing modelling observations; "
            f"No versioned feature table was written. Missing rows={int(missing.sum())}; "
            f"by target={by_target}. Re-acquire with an expanded source window."
        )


def finalize_existing_outputs():
    """Build the versioned point table and provenance from verified rasters."""
    df = pd.read_csv(FEATURES_IN)
    with rasterio.open(ALIGNED_OUT) as rain:
        points = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326").to_crs(rain.crs)
        values = np.array([v[0] for v in rain.sample([(g.x, g.y) for g in points.geometry])], dtype="float32")
        values[values == rain.nodata] = np.nan
        raster_meta = {"crs": str(rain.crs), "resolution_m": list(rain.res), "width": rain.width, "height": rain.height,
                       "nodata": rain.nodata, "transform": list(rain.transform)}
    require_complete_feature_coverage(values, df)
    df["mean_annual_precipitation_1998_2016_mm_per_year"] = values
    FEATURES_OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_OUT, index=False)
    with rasterio.open(NATIVE_OUT) as src:
        a = src.read(1, masked=True).compressed()
        native_meta = {"crs": str(src.crs), "resolution_degrees": list(src.res), "width": src.width, "height": src.height,
                       "bounds": list(src.bounds), "nodata": src.nodata}
    source_urls = [f"{BASE_URL}/chirps-v3.0.{y}.{m:02d}.cog" for y in range(START_YEAR, END_YEAR + 1) for m in range(1, 13)]
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    target_counts = df.groupby("target_type", dropna=False)["mean_annual_precipitation_1998_2016_mm_per_year"].agg(
        total="size", missing=lambda x: int(x.isna().sum()), available=lambda x: int(x.notna().sum())).to_dict("index")
    manifest = {
      "dataset": "CHIRPS v3.0 mean annual precipitation climatology",
      "provider": "Climate Hazards Center, University of California Santa Barbara; USGS EROS and FEWS NET collaboration",
      "access_url": BASE_URL, "source_period": [START_YEAR, END_YEAR],
      "retrieval_method": "HTTP range reads from 228 public monthly global cloud-optimized GeoTIFFs; only the Anantapur bounding window was read",
      "source_grid": {"crs": "EPSG:4326", "resolution_degrees": 0.05, "units": "mm per month total", "monthly_files_read": 228},
      "calculation": "Sum monthly totals within each year, then arithmetic mean across 19 annual totals (1998-2016)",
      "processing": {"native_crop": "Bounding window around the district; neighboring cells retained for edge interpolation", "clip": "District polygon center-in-polygon mask after reprojection", "native_crop_grid": native_meta,
                     "aligned_grid": raster_meta, "resampling": "bilinear", "effective_native_resolution_km_approx": 5.5},
      "license": "CHIRPS v3 data provided for open/public-domain use with citation/attribution; verify applicable notice at the source repository before redistribution",
      "source_metadata_url": "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/README-CHIRPSv3.0.txt",
      "citation_url": "https://www.chc.ucsb.edu/data/chirps3", "source_files": source_urls,
      "outputs": [str(NATIVE_OUT.relative_to(ROOT)), str(ALIGNED_OUT.relative_to(ROOT)), str(FEATURES_OUT.relative_to(ROOT))],
      "temporal_caution": "Period overlaps CGWB record; dates of SOI PERENNIAL/DRY observations are unknown, so climatology is not contemporaneous well-status evidence.",
      "table_sample_coverage_by_target_type": target_counts,
      "value_summary_mm_per_year": {"min": float(np.min(a)), "max": float(np.max(a)), "mean": float(np.mean(a)), "median": float(np.median(a)), "native_pixels": int(a.size)},
      "source_sha256": "Monthly COGs were accessed by HTTP range reads rather than fully downloaded; all exact source URLs are recorded. SHA-256 for processed outputs is recorded in STEP25_DATA_IMPROVEMENT_REPORT.md."
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Versioned feature table: {FEATURES_OUT}; missing point samples retained as NoData: {int(np.isnan(values).sum())}")
    print(json.dumps(manifest["value_summary_mm_per_year"], indent=2))


def main():
    if NATIVE_OUT.exists() and ALIGNED_OUT.exists():
        finalize_existing_outputs()
        return
    boundary = gpd.read_file(BOUNDARY).to_crs("EPSG:4326")
    geom = boundary.geometry.union_all()
    with rasterio.open(REFERENCE) as ref:
        grid_profile = ref.profile.copy()
        grid_transform, grid_crs = ref.transform, ref.crs
        grid_shape = (ref.height, ref.width)
        grid_spec = json.loads((ROOT / "gis/derived/common_grid_spec.json").read_text())
        if str(ref.crs) != grid_spec["crs"] or ref.width != grid_spec["width"] or ref.height != grid_spec["height"]:
            raise ValueError("Reference raster differs from the archived common-grid specification")

    probe_url = f"/vsicurl/{BASE_URL}/chirps-v3.0.{START_YEAR}.01.cog"
    with rasterio.open(probe_url) as probe:
        source_crs, source_transform = probe.crs, probe.transform
        source_shape = (probe.width, probe.height)
        window = from_bounds(*geom.bounds, transform=source_transform).round_offsets().round_lengths()
        window = window.intersection(rasterio.windows.Window(0, 0, probe.width, probe.height))
        window_transform = rasterio.windows.transform(window, source_transform)
        expected_shape, expected_transform = source_shape, source_transform
        first = probe.read(1, window=window, out_dtype="float32")
        if probe.nodata is not None:
            first[first == probe.nodata] = np.nan

    inside = geometry_mask([geom.__geo_interface__], out_shape=first.shape,
                           transform=window_transform, invert=True, all_touched=False)
    years = {y: np.zeros(first.shape, dtype="float64") for y in range(START_YEAR, END_YEAR + 1)}
    counts = {y: np.zeros(first.shape, dtype="uint8") for y in years}
    source_urls = []
    jobs = [(y, m) for y in years for m in range(1, 13) if not (y == START_YEAR and m == 1)]
    # The first monthly layer above was read for grid discovery; count it once.
    years[START_YEAR] += np.where(np.isfinite(first), first, 0)
    counts[START_YEAR] += np.isfinite(first).astype("uint8")
    source_urls.append(f"{BASE_URL}/chirps-v3.0.{START_YEAR}.01.cog")
    # GDAL's HTTP driver proved unstable when accessed concurrently on this host.
    # Read the small source window serially, with per-file retries, to preserve
    # the same 228-file calculation without risking a partially assembled layer.
    for year, month in jobs:
        year, month, arr, url = fetch_month(year, month, window, expected_shape, expected_transform, source_crs)
        valid = np.isfinite(arr)
        years[year] += np.where(valid, arr, 0)
        counts[year] += valid.astype("uint8")
        source_urls.append(url)
        print(f"Read {year}-{month:02d}", flush=True)

    annual = []
    for year in years:
        if np.any(counts[year] != 12):
            raise ValueError(f"Incomplete monthly coverage for {year}")
        a = np.full(first.shape, np.nan, dtype="float32")
        valid = counts[year] == 12
        a[valid] = (years[year][valid] / 1.0).astype("float32")
        annual.append(a)
    climate = np.nanmean(np.stack(annual), axis=0).astype("float32")
    finite = climate[inside & np.isfinite(climate)]
    if finite.size == 0 or finite.min() < 0 or finite.max() > 5000:
        raise ValueError(f"Implausible rainfall values: min={finite.min()}, max={finite.max()}")

    NATIVE_OUT.parent.mkdir(parents=True, exist_ok=True)
    native_profile = {"driver": "GTiff", "height": climate.shape[0], "width": climate.shape[1],
                     "count": 1, "dtype": "float32", "crs": source_crs,
                     "transform": window_transform, "nodata": -9999.0, "compress": "deflate"}
    native_write = np.where(np.isfinite(climate), climate, -9999.0)
    with rasterio.open(NATIVE_OUT, "w", **native_profile) as dst:
        dst.write(native_write, 1)
        dst.set_band_description(1, "mean_annual_precipitation_1998_2016_mm_per_year")
        dst.update_tags(source="CHIRPS v3.0 monthly global COGs", period="1998-2016",
                        calculation="sum 12 monthly totals per year; arithmetic mean of 19 annual totals",
                        native_resolution_degrees="0.05", units="mm/year")

    aligned = np.full(grid_shape, -9999.0, dtype="float32")
    reproject(source=native_write, destination=aligned,
              src_transform=window_transform, src_crs=source_crs, src_nodata=-9999.0,
              dst_transform=grid_transform, dst_crs=grid_crs, dst_nodata=-9999.0,
              resampling=Resampling.bilinear, init_dest_nodata=True)
    district_grid = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(grid_crs).iloc[0]
    in_district_grid = geometry_mask([district_grid.__geo_interface__], out_shape=grid_shape,
                                     transform=grid_transform, invert=True, all_touched=False)
    aligned[~in_district_grid] = -9999.0
    profile = grid_profile.copy()
    profile.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", tiled=True,
                   blockxsize=256, blockysize=256)
    ALIGNED_OUT.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ALIGNED_OUT, "w", **profile) as dst:
        dst.write(aligned, 1)
        dst.set_band_description(1, "mean_annual_precipitation_1998_2016_mm_per_year")
        dst.update_tags(source="CHIRPS v3.0", period="1998-2016", units="mm/year",
                        native_resolution_degrees="0.05", resampling="bilinear to project 90 m EPSG:32643 grid",
                        note="Aligned grid spacing is 90 m; source information remains approximately 5.5 km.")

    df = pd.read_csv(FEATURES_IN)
    with rasterio.open(ALIGNED_OUT) as rain:
        points = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326").to_crs(rain.crs)
        coords = [(g.x, g.y) for g in points.geometry]
        values = np.array([v[0] for v in rain.sample(coords)], dtype="float32")
        values[values == rain.nodata] = np.nan
    require_complete_feature_coverage(values, df)
    df["mean_annual_precipitation_1998_2016_mm_per_year"] = values
    FEATURES_OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_OUT, index=False)

    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
      "dataset": "CHIRPS v3.0 mean annual precipitation climatology",
      "provider": "Climate Hazards Center, University of California Santa Barbara; with USGS EROS and FEWS NET collaboration",
      "access_url": BASE_URL,
      "source_period": [START_YEAR, END_YEAR],
      "retrieval_method": "HTTP range reads from monthly global cloud-optimized GeoTIFFs; only source pixels intersecting the Anantapur bounding window were read",
      "source_grid": {"crs": "EPSG:4326", "resolution_degrees": 0.05, "units": "mm per month total", "monthly_files_read": len(source_urls)},
      "calculation": "Sum monthly precipitation totals within each calendar year; arithmetic mean of 19 annual totals (1998-2016)",
      "processing": {"native_crop": "Bounding window around the district; neighboring cells retained for edge interpolation", "clip": "Anantapur District boundary; center-in-polygon mask after reprojection", "aligned_crs": str(grid_crs), "aligned_resolution_m": float(grid_spec["resolution_m"]), "resampling": "bilinear", "effective_native_resolution_km_approx": 5.5},
      "license": "CHIRPS v3 data are supplied for open/public-domain use with citation or attribution; verify the applicable source notice before redistribution",
      "source_metadata_url": "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/README-CHIRPSv3.0.txt",
      "citation_url": "https://www.chc.ucsb.edu/data/chirps3",
      "source_files": sorted(source_urls),
      "outputs": [str(NATIVE_OUT.relative_to(ROOT)), str(ALIGNED_OUT.relative_to(ROOT)), str(FEATURES_OUT.relative_to(ROOT))],
      "temporal_caution": "The period overlaps the CGWB monitoring period. SOI PERENNIAL/DRY survey dates are not known, so this climatology is not contemporaneous well-status evidence.",
      "feature_table_source": str(FEATURES_IN.relative_to(ROOT)),
      "value_summary_mm_per_year": {"min": float(np.nanmin(finite)), "max": float(np.nanmax(finite)), "mean": float(np.nanmean(finite)), "median": float(np.nanmedian(finite)), "native_pixels": int(finite.size)},
      "source_sha256": "Individual remote COGs were range-read, not fully downloaded; record exact URLs and source metadata. Processed file hashes are recorded in the Step 25 report."
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved native crop {NATIVE_OUT}; aligned raster {ALIGNED_OUT}; versioned table {FEATURES_OUT}")
    print(json.dumps(manifest["value_summary_mm_per_year"], indent=2))

if __name__ == "__main__":
    main()

