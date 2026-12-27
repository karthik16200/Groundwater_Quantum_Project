"""
validate_groundwater.py
-------------------------
Groundwater-specific validation for the point layers currently in the
project (SOI Wells, SOI Tube Wells). These are WELL LOCATIONS from
Survey of India topographic sheets, NOT water-level or depth
measurements - there is currently no real CGWB/India-WRIS level/depth
time series in this project (see MISSING_DATA.md). This script is
honest about that: level/date/unit checks are reported as
"not applicable - no such field in this dataset" rather than invented.

Run: python3 src/validation/validate_groundwater.py
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LAYERS = [
    ("SOI Wells", "data/groundwater/Anantapur_SOI_Wells.geojson"),
    ("SOI Tube Wells", "data/groundwater/Anantapur_SOI_Tube_Wells.geojson"),
]

# Plausible geographic envelope for India (very loose sanity bound)
INDIA_BBOX = {"minx": 68.0, "maxx": 97.5, "miny": 6.0, "maxy": 37.5}

LEVEL_DEPTH_FIELDS = [
    "level", "depth", "water_level", "gw_level", "wl_m", "depth_m",
    "yield", "well_yield", "date", "obs_date", "season",
]


def validate_groundwater_layer(name: str, rel_path: str) -> dict:
    full_path = PROJECT_ROOT / rel_path
    result = {"layer": name, "filename": rel_path, "status": "UNKNOWN", "issues": []}

    if not full_path.exists():
        result["status"] = "MISSING"
        result["issues"].append("File does not exist on disk.")
        return result

    gdf = gpd.read_file(full_path)
    result["feature_count"] = len(gdf)

    # Coordinate validity
    xs = gdf.geometry.x
    ys = gdf.geometry.y
    n_invalid_coord = int(
        (xs.isna() | ys.isna() | (xs == 0) & (ys == 0)
         | (xs < INDIA_BBOX["minx"]) | (xs > INDIA_BBOX["maxx"])
         | (ys < INDIA_BBOX["miny"]) | (ys > INDIA_BBOX["maxy"])).sum()
    )
    result["n_invalid_coordinates"] = n_invalid_coord
    if n_invalid_coord > 0:
        result["issues"].append(f"{n_invalid_coord} points have coordinates outside plausible India bounds, or (0,0).")

    # Duplicate coordinates (exact)
    coords = list(zip(xs.round(7), ys.round(7)))
    n_total = len(coords)
    n_unique = len(set(coords))
    n_dup = n_total - n_unique
    result["n_duplicate_coordinate_points"] = n_dup
    if n_dup > 0:
        result["issues"].append(f"{n_dup} points share exact coordinates with another point (possible duplicate wells).")

    # Which level/depth/date fields actually exist?
    present_fields = [f for f in LEVEL_DEPTH_FIELDS if f in gdf.columns]
    result["level_depth_date_fields_present"] = present_fields
    if not present_fields:
        result["issues"].append(
            "NOT APPLICABLE: this layer has no water-level, depth, yield, or date field. "
            "It records well LOCATIONS ONLY (Survey of India topographic symbol digitization), "
            "not groundwater-level observations. Unit/impossible-value/temporal-distribution "
            "checks cannot be performed because the data does not exist - not fabricated here."
        )

    # svy_date field specifically (present but check fill rate)
    if "svy_date" in gdf.columns:
        n_null_date = int(gdf["svy_date"].isna().sum())
        result["svy_date_null_count"] = n_null_date
        result["svy_date_null_pct"] = round(100.0 * n_null_date / len(gdf), 2) if len(gdf) else None
        if n_null_date == len(gdf):
            result["issues"].append("'svy_date' field exists but is 100% empty - survey date not actually recorded for any feature.")

    # Spatial distribution: nearest-neighbour distance stats (in degrees, rough)
    # Using a coarse approach: for a sample, avoid O(n^2) blowup for large layers.
    coords_arr = np.column_stack([xs.values, ys.values])
    n = len(coords_arr)
    if n > 1:
        sample_n = min(n, 2000)
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=sample_n, replace=False) if n > sample_n else np.arange(n)
        sample = coords_arr[idx]
        # brute force nearest neighbour within the sample (fine for <=2000 pts)
        from scipy.spatial import cKDTree
        tree = cKDTree(coords_arr)
        dists, _ = tree.query(sample, k=2)
        nn_dist_deg = dists[:, 1]
        # convert degrees to meters roughly (1 deg ~ 111km at this latitude)
        nn_dist_m = nn_dist_deg * 111000
        result["nearest_neighbor_dist_m_mean"] = round(float(np.mean(nn_dist_m)), 1)
        result["nearest_neighbor_dist_m_median"] = round(float(np.median(nn_dist_m)), 1)
        result["nearest_neighbor_dist_m_min"] = round(float(np.min(nn_dist_m)), 1)

    result["status"] = "VALID_WITH_WARNINGS" if result["issues"] else "VALID"
    return result


if __name__ == "__main__":
    all_results = [validate_groundwater_layer(name, path) for name, path in LAYERS]
    print(json.dumps(all_results, indent=2, default=str))
