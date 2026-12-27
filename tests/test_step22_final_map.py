"""Step 22 final groundwater-potential map: GIS-ready deliverable checks."""
import json
from pathlib import Path
import numpy as np, rasterio, geopandas as gpd, pytest

ROOT = Path(__file__).resolve().parents[1]
GIS_OUT = ROOT / "gis/outputs"; RES_PRED = ROOT / "results/predictions"; RES_MAPS = ROOT / "results/maps"

def test_three_rasters_exist_and_aligned():
    spec = json.loads((ROOT / "gis/derived/common_grid_spec.json").read_text())
    for f, nodata in [("Anantapur_Groundwater_Potential_Final.tif", -9999.0),
                       ("Anantapur_Groundwater_Potential_Classes.tif", 0.0),
                       ("Anantapur_Groundwater_Potential_Uncertainty.tif", -9999.0)]:
        with rasterio.open(GIS_OUT / f) as s:
            assert s.crs.to_epsg() == 32643 and s.res == (90.0, 90.0)
            assert (s.width, s.height) == (spec["width"], spec["height"])
            assert s.nodata == nodata

def test_continuous_prediction_range_valid():
    with rasterio.open(GIS_OUT / "Anantapur_Groundwater_Potential_Final.tif") as s:
        a = s.read(1); v = a[a != s.nodata]
    assert v.min() >= -1e-4 and v.max() <= 1 + 1e-4
    assert not np.isnan(v).any() and not np.isinf(v).any()

def test_five_classes_equal_area():
    meta = json.loads((GIS_OUT / "Anantapur_Groundwater_Potential_Metadata.json").read_text())
    areas = {r["class_id"]: r["area_km2"] for r in meta["classified_area_by_class_km2"]}
    assert set(areas) == {1, 2, 3, 4, 5}
    vals = list(areas.values())
    assert max(vals) / min(vals) < 1.1   # genuinely near-equal-area, not arbitrary bins

def test_boundary_clip_check_present_and_reasonable():
    meta = json.loads((GIS_OUT / "Anantapur_Groundwater_Potential_Metadata.json").read_text())
    ratio = meta["raster_verification"]["boundary_clip_check"]["ratio"]
    assert 0.9 < ratio <= 1.0

def test_classified_polygons_vector_exists_and_matches_raster_classes():
    gdf = gpd.read_file(GIS_OUT / "Anantapur_Groundwater_Potential_Classes.gpkg")
    assert set(gdf.class_id) == {1, 2, 3, 4, 5}
    assert gdf.crs.to_epsg() == 32643

def test_validation_points_cover_all_labelled_wells():
    gdf = gpd.read_file(RES_PRED / "Anantapur_Validation_Points.gpkg")
    assert len(gdf) == 6076
    assert gdf.actual_dry.sum() == 25
    assert {"predicted_p_dry", "absolute_error", "fold"} <= set(gdf.columns)

def test_metadata_has_required_fields():
    meta = json.loads((GIS_OUT / "Anantapur_Groundwater_Potential_Metadata.json").read_text())
    for k in ["model", "crs", "resolution_m", "date_generated", "processing", "limitations", "classification_methodology"]:
        assert k in meta
    assert meta["crs"].startswith("EPSG:32643")
    assert meta["resolution_m"] == 90

def test_no_vulnerability_map_or_label():
    meta_text = (GIS_OUT / "Anantapur_Groundwater_Potential_Metadata.json").read_text().lower()
    # disclaiming vulnerability is required and expected; only an affirmative vulnerability-map
    # claim or a vulnerability-named output file would violate scope
    assert "this is a groundwater vulnerability map" not in meta_text
    assert "potential only" in meta_text
    for f in GIS_OUT.iterdir():
        assert "vulnerab" not in f.name.lower()

def test_selected_model_is_dnn_per_predeclared_rule():
    meta = json.loads((GIS_OUT / "Anantapur_Groundwater_Potential_Metadata.json").read_text())
    assert "DNN" in meta["model"]["selected_model"]
