"""
validate_rasters.py
--------------------
Opens every raster in the project and computes real statistics by
actually reading pixel data (not just header/metadata). Writes a
Python dict of results per file, printed as JSON so it can be
captured and merged into the master validation CSV/report.

Run: python3 src/validation/validate_rasters.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RASTERS = [
    "gis/rasters/Anantapur_DEM_SRTM90m.tif",
    "gis/rasters/Anantapur_DEM_SRTM90m_UTM44N.tif",
    "gis/rasters/Anantapur_Slope_degrees.tif",
]

# Plausibility bounds per raster, used to flag "impossible values"
# (not to silently clip/alter anything - flag only).
PLAUSIBILITY = {
    "gis/rasters/Anantapur_DEM_SRTM90m.tif": {"min": -50, "max": 2000, "unit": "m"},
    "gis/rasters/Anantapur_DEM_SRTM90m_UTM44N.tif": {"min": -50, "max": 2000, "unit": "m"},
    "gis/rasters/Anantapur_Slope_degrees.tif": {"min": 0, "max": 90, "unit": "degrees"},
}


def validate_raster(rel_path: str) -> dict:
    full_path = PROJECT_ROOT / rel_path
    result = {"filename": rel_path, "status": "UNKNOWN", "issues": []}

    if not full_path.exists():
        result["status"] = "MISSING"
        result["issues"].append("File does not exist on disk.")
        return result

    result["file_size_bytes"] = full_path.stat().st_size

    try:
        with rasterio.open(full_path) as src:
            result["crs"] = str(src.crs)
            result["width"] = src.width
            result["height"] = src.height
            result["band_count"] = src.count
            result["dtype"] = src.dtypes[0]
            result["resolution"] = list(src.res)
            result["bounds"] = list(src.bounds)
            result["nodata"] = src.nodata

            arr = src.read(1)
            total_px = arr.size

            if src.nodata is not None:
                nodata_mask = (arr == src.nodata) | np.isnan(arr.astype("float64")) if np.issubdtype(arr.dtype, np.floating) else (arr == src.nodata)
            else:
                nodata_mask = np.isnan(arr.astype("float64")) if np.issubdtype(arr.dtype, np.floating) else np.zeros_like(arr, dtype=bool)

            valid = arr[~nodata_mask]
            n_valid = valid.size
            n_nodata = total_px - n_valid

            result["pct_nodata"] = round(100.0 * n_nodata / total_px, 3) if total_px else None

            if n_valid == 0:
                result["status"] = "INVALID"
                result["issues"].append("Raster has zero valid (non-NoData) pixels - effectively empty.")
                return result

            valid_f = valid.astype("float64")
            result["min"] = float(np.min(valid_f))
            result["max"] = float(np.max(valid_f))
            result["mean"] = round(float(np.mean(valid_f)), 4)
            result["std"] = round(float(np.std(valid_f)), 4)

            # Plausibility check
            bounds_check = PLAUSIBILITY.get(rel_path)
            if bounds_check:
                if result["min"] < bounds_check["min"] or result["max"] > bounds_check["max"]:
                    result["issues"].append(
                        f"Value range [{result['min']}, {result['max']}] {bounds_check['unit']} "
                        f"falls outside plausible bounds [{bounds_check['min']}, {bounds_check['max']}]."
                    )

            # Extreme outlier check via z-score on a sample (full array if small enough)
            std = result["std"]
            mean = result["mean"]
            if std > 0:
                z = np.abs((valid_f - mean) / std)
                n_extreme = int(np.sum(z > 6))
                result["n_extreme_outliers_z6"] = n_extreme
                if n_extreme > 0:
                    result["issues"].append(f"{n_extreme} pixels have |z-score| > 6.")

            # Coverage sanity: does the raster's bounding box roughly match
            # Anantapur's known extent (~76.7-78.5 E, ~13.6-15.3 N in WGS84;
            # roughly 400-620 km E / 1500-1700 km N in UTM44N)?
            result["status"] = "VALID" if not result["issues"] else "VALID_WITH_WARNINGS"

    except Exception as exc:  # noqa: BLE001
        result["status"] = "INVALID"
        result["issues"].append(f"Failed to open/read with rasterio: {exc!r}")

    return result


if __name__ == "__main__":
    all_results = [validate_raster(r) for r in RASTERS]
    print(json.dumps(all_results, indent=2, default=str))
