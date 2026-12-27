"""
validate_vectors.py
---------------------
Opens every vector dataset in the project with geopandas and computes
real statistics: geometry type, feature count, CRS, bounds, fields,
missing attributes, invalid geometries, duplicate geometries.

Run: python3 src/validation/validate_vectors.py
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VECTORS = [
    "gis/boundaries/Anantapur_District_Boundary.shp",
    "data/groundwater/Anantapur_SOI_Wells.geojson",
    "data/groundwater/Anantapur_SOI_Tube_Wells.geojson",
    "gis/vectors/Anantapur_WRIS_Waterbodies.geojson",
]

# Rough Anantapur bounding box (WGS84) for coverage sanity checks
EXPECTED_BBOX = {"minx": 76.5, "miny": 13.5, "maxx": 78.7, "maxy": 15.4}


def validate_vector(rel_path: str) -> dict:
    full_path = PROJECT_ROOT / rel_path
    result = {"filename": rel_path, "status": "UNKNOWN", "issues": []}

    if not full_path.exists():
        result["status"] = "MISSING"
        result["issues"].append("File does not exist on disk.")
        return result

    result["file_size_bytes"] = full_path.stat().st_size

    try:
        gdf = gpd.read_file(full_path)
    except Exception as exc:  # noqa: BLE001
        result["status"] = "INVALID"
        result["issues"].append(f"Failed to open with geopandas: {exc!r}")
        return result

    result["feature_count"] = len(gdf)
    result["crs"] = str(gdf.crs)
    result["fields"] = [c for c in gdf.columns if c != "geometry"]
    result["geometry_types"] = sorted(gdf.geometry.geom_type.dropna().unique().tolist())

    if len(gdf) == 0:
        result["status"] = "INVALID"
        result["issues"].append("Vector has zero features.")
        return result

    bounds = gdf.total_bounds.tolist()
    result["bounds"] = bounds

    # Missing geometries
    n_missing_geom = int(gdf.geometry.isna().sum())
    result["n_missing_geometry"] = n_missing_geom
    if n_missing_geom > 0:
        result["issues"].append(f"{n_missing_geom} features have null geometry.")

    # Invalid geometries
    valid_geom_mask = gdf.geometry.notna()
    is_valid = gdf.loc[valid_geom_mask].geometry.is_valid
    n_invalid = int((~is_valid).sum())
    result["n_invalid_geometries"] = n_invalid
    if n_invalid > 0:
        result["issues"].append(f"{n_invalid} features have invalid (self-intersecting/malformed) geometry.")

    # Duplicate geometries (exact WKB duplicates)
    wkb = gdf.loc[valid_geom_mask].geometry.apply(lambda g: g.wkb if g is not None else None)
    n_dup = int(wkb.duplicated(keep="first").sum())
    result["n_duplicate_geometries"] = n_dup
    if n_dup > 0:
        result["issues"].append(f"{n_dup} exact duplicate geometries found.")

    # Missing attributes (per field, count of null/empty)
    missing_attr_summary = {}
    for col in result["fields"]:
        n_null = int(gdf[col].isna().sum())
        if n_null > 0:
            missing_attr_summary[col] = n_null
    result["missing_attributes_by_field"] = missing_attr_summary

    # Coverage sanity vs expected district bbox
    minx, miny, maxx, maxy = bounds
    if not (
        EXPECTED_BBOX["minx"] - 0.5 <= minx <= EXPECTED_BBOX["maxx"] + 0.5
        and EXPECTED_BBOX["minx"] - 0.5 <= maxx <= EXPECTED_BBOX["maxx"] + 0.5
        and EXPECTED_BBOX["miny"] - 0.5 <= miny <= EXPECTED_BBOX["maxy"] + 0.5
        and EXPECTED_BBOX["miny"] - 0.5 <= maxy <= EXPECTED_BBOX["maxy"] + 0.5
    ):
        result["issues"].append(
            f"Bounds {bounds} fall outside the expected Anantapur-area envelope "
            f"({EXPECTED_BBOX}) - possible coverage/CRS mismatch."
        )

    result["status"] = "VALID" if not result["issues"] else "VALID_WITH_WARNINGS"
    return result


if __name__ == "__main__":
    all_results = [validate_vector(v) for v in VECTORS]
    print(json.dumps(all_results, indent=2, default=str))
