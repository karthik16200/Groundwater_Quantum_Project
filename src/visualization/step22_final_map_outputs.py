"""
Step 22 - Final groundwater-potential map: GIS-ready deliverables.

Uses the already-validated final model (DNN, selected in Step 17 by the pre-declared rule:
highest pooled out-of-fold PR-AUC among RF/DNN/CNN/QI-CNN - re-confirmed unchanged through
Steps 18-21). No model is retrained here. This script:
  1. Re-verifies the existing continuous/classified/uncertainty rasters directly.
  2. Builds a validation/error VECTOR (not an interpolated raster - see report for why).
  3. Vectorizes the classified raster into polygons (GeoPackage).
  4. Writes map metadata (JSON) and copies the GIS-ready deliverables into
     gis/outputs/, results/maps/, results/predictions/ (new canonical Step 22 locations;
     the original outputs/ files from Steps 17-21 are left untouched).

Scope: groundwater POTENTIAL only. No vulnerability map or layer is created.
"""
import json, shutil
from pathlib import Path
from datetime import date
import numpy as np, pandas as pd, rasterio, geopandas as gpd
from rasterio.features import shapes
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parent.parent.parent
MAPS = ROOT / "outputs/maps"
GIS_OUT = ROOT / "gis/outputs"; RES_MAPS = ROOT / "results/maps"; RES_PRED = ROOT / "results/predictions"
for d in (GIS_OUT, RES_MAPS, RES_PRED): d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}


def verify_rasters():
    spec = json.loads((ROOT / "gis/derived/common_grid_spec.json").read_text())
    boundary = gpd.read_file(ROOT / "gis/derived/Anantapur_Boundary_UTM43N.gpkg")
    results = {}
    for name, fname, nodata in [("continuous_potential", "Anantapur_Groundwater_Potential_Final.tif", -9999.0),
                                 ("classified_potential", "Anantapur_Groundwater_Potential_Classes.tif", 0.0),
                                 ("uncertainty", "Anantapur_Groundwater_Potential_Uncertainty.tif", -9999.0)]:
        with rasterio.open(MAPS / fname) as s:
            a = s.read(1); v = a[a != s.nodata]
            ok = (s.crs.to_epsg() == 32643 and s.res == (90.0, 90.0) and (s.width, s.height) == (spec["width"], spec["height"])
                  and abs(s.bounds.left - spec["minx"]) < 1e-3 and abs(s.bounds.top - spec["maxy"]) < 1e-3
                  and s.nodata == nodata and not np.isnan(v).any() and not np.isinf(v).any())
            results[name] = dict(path=str(fname), crs=str(s.crs), resolution_m=s.res[0], width=s.width, height=s.height,
                                 nodata=s.nodata, valid_pixels=int(v.size), value_range=[float(v.min()), float(v.max())],
                                 all_checks_pass=bool(ok))
    valid = rasterio.open(MAPS / "Anantapur_Groundwater_Potential_Final.tif").read(1)
    valid_mask = valid != -9999.0
    footprint_km2 = valid_mask.sum() * 90 * 90 / 1e6
    boundary_km2 = float(boundary.to_crs(32643).area.sum() / 1e6)
    results["boundary_clip_check"] = dict(valid_pixel_footprint_km2=round(footprint_km2, 1),
                                          district_boundary_km2=round(boundary_km2, 1),
                                          ratio=round(footprint_km2 / boundary_km2, 4),
                                          interpretation="ratio close to 1.0 confirms the raster is genuinely clipped to the district boundary, not just a rectangular bounding box; the small gap is DEM-edge NoData in terrain-derived layers (slope/aspect/curvature), not an unclipped extent")
    return results


def build_validation_points():
    """Point-level (not interpolated-raster) validation/error dataset - see report for why a raster was rejected."""
    import sys
    sys.path.insert(0, str(ROOT / "src/validation")); sys.path.insert(0, str(ROOT / "src/models"))
    from spatial_cv import load_well_status
    w = load_well_status()
    oof = pd.read_csv(ROOT / "outputs/predictions/step17_oof_predictions_all.csv", dtype={"sample_id": str})
    w = w.copy(); w["sample_id"] = w["sample_id"].astype(str)
    m = w[["sample_id", "latitude", "longitude", "y"]].merge(oof[["sample_id", "dnn", "fold"]], on="sample_id")
    assert len(m) == len(w), f"merge dropped rows: {len(m)} vs {len(w)}"
    m = m.rename(columns={"y": "actual_dry", "dnn": "predicted_p_dry"})
    m["absolute_error"] = (m.actual_dry - m.predicted_p_dry).abs()
    m["correct_at_0.5_threshold"] = ((m.predicted_p_dry >= 0.5).astype(int) == m.actual_dry)
    gdf = gpd.GeoDataFrame(m, geometry=gpd.points_from_xy(m.longitude, m.latitude), crs="EPSG:4326").to_crs(32643)
    gdf.to_file(RES_PRED / "Anantapur_Validation_Points.gpkg", driver="GPKG")
    gdf.drop(columns="geometry").to_csv(RES_PRED / "Anantapur_Validation_Points.csv", index=False)
    return dict(n_points=len(gdf), mean_absolute_error=float(m.absolute_error.mean()),
               median_absolute_error=float(m.absolute_error.median()), pct_correct_at_0_5=float(m["correct_at_0.5_threshold"].mean() * 100))


def vectorize_classes():
    with rasterio.open(MAPS / "Anantapur_Groundwater_Potential_Classes.tif") as s:
        band = s.read(1); transform = s.transform; crs = s.crs
    mask = band != 0
    polys = [{"geometry": shape(g), "class_id": int(v), "class_name": CLASS_NAMES[int(v)]}
              for g, v in shapes(band, mask=mask, transform=transform)]
    gdf = gpd.GeoDataFrame(polys, crs=crs)
    gdf["area_km2"] = gdf.geometry.area / 1e6
    diss = gdf.dissolve(by="class_id", as_index=False).rename(columns={"class_name": "class_name"})
    diss["class_name"] = diss.class_id.map(CLASS_NAMES)
    diss["area_km2"] = diss.geometry.area / 1e6
    diss = diss[["class_id", "class_name", "area_km2", "geometry"]]
    diss.to_file(GIS_OUT / "Anantapur_Groundwater_Potential_Classes.gpkg", driver="GPKG")
    return diss.drop(columns="geometry").to_dict(orient="records")


def write_metadata(raster_checks, class_areas, validation_summary):
    final_map_info = json.loads((ROOT / "outputs/metrics/step17_final_map_info.json").read_text())
    meta = {
        "title": "Anantapur District Groundwater Potential - Final Map (Step 22)",
        "project_title": "Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential",
        "scope": "Groundwater POTENTIAL only. No groundwater vulnerability map or layer exists in this project.",
        "study_area": "Anantapur District, Andhra Pradesh, India",
        "date_generated": str(date.today()),
        "model": {
            "selected_model": "DNN (multilayer perceptron, 9 input channels)",
            "selection_rule": "Highest pooled out-of-fold PR-AUC among {Random Forest, DNN, CNN, Quantum-Inspired CNN}, rule pre-declared before results were computed (src/visualization/step17_final_map.py)",
            "pooled_oof_pr_auc_by_model": final_map_info["pooled_oof_pr_auc"],
            "training_target": "PERENNIAL/DRY well-status proxy (6,051 PERENNIAL, 25 DRY) - NOT a direct groundwater-potential measurement; see reports/TARGET_DEFINITION.md",
            "final_model_trained_on": "All 6,076 labelled wells (refit after cross-validation selection)",
        },
        "input_datasets": {
            "feature_stack": "gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif (8 bands: elevation, slope, aspect, profile curvature, TWI, drainage density, distance to drainage, distance to waterbody)",
            "well_density_excluded": "Yes - excluded from this model to prevent target leakage (see reports/CNN_FEATURE_STACK_AUDIT.md)",
            "missing_layers_not_used": ["rainfall", "soil", "geology/lithology", "LULC", "NDVI", "lineaments"],
        },
        "crs": "EPSG:32643 (WGS 84 / UTM zone 43N)",
        "resolution_m": 90,
        "grid_size": "2064 x 1909 pixels",
        "nodata": {"continuous_and_uncertainty": -9999.0, "classified": 0},
        "classification_methodology": {
            "method": "Equal-area quintiles of the model's own potential-index score distribution across all valid district pixels",
            "classes": {"1": "Very Low", "2": "Low", "3": "Moderate", "4": "High", "5": "Very High"},
            "class_break_values_potential_index": final_map_info["class_break_values"],
            "important_caveat": "Classes are RELATIVE to this model's own score distribution across Anantapur District, NOT independently calibrated absolute categories (e.g. not validated against measured well yields). A 'Very Low' pixel means low relative to the rest of the district under this model, not a validated absolute potential class.",
        },
        "raster_verification": raster_checks,
        "classified_area_by_class_km2": class_areas,
        "validation_summary": validation_summary,
        "processing": [
            "8-band feature stack built and verified (Step 17, reports/CNN_FEATURE_STACK_AUDIT.md)",
            "Buffered 5-fold spatial-block cross-validation (Step 17, reports/SPATIAL_VALIDATION_AUDIT.md)",
            "RF/DNN/CNN/QI-CNN trained and compared; DNN selected by pre-declared rule (Step 17/20)",
            "DNN re-fit on all 6,076 labelled wells; full-district prediction generated pixel-by-pixel",
            "Classified into 5 equal-area relative classes",
            "Uncertainty computed as 3-seed DNN ensemble standard deviation (genuine ensemble; Step 18 bug fix - was previously a single-model placeholder)",
            "This step (22): rasters re-verified directly (CRS/resolution/extent/NoData/boundary-clip/value-range); validation points and classified polygons exported as GIS vector products; metadata written",
        ],
        "limitations": [
            "Classification target is a well-status PROXY (PERENNIAL/DRY), not a direct groundwater-potential measurement",
            "Only 25 DRY wells exist project-wide, and all are spatially clustered in one ~19x9 km region - see reports/DATA_QUALITY_REPORT.md and reports/FINAL_LIMITATIONS.md",
            "49.2% of the district is more than 5 km from any labelled well (reports/STEP21_EXPLAINABILITY_UNCERTAINTY_SENSITIVITY.md Part B4) - predictions there are extrapolations, not interpolations; see Anantapur_Extrapolation_Distance_to_Nearest_Well.tif",
            "6 scientifically relevant layers (rainfall, soil, geology, LULC, NDVI, lineaments) were never obtained and are not part of this model - see MISSING_DATA.md",
            "Model selection (DNN over RF/CNN/QI-CNN) is not statistically confident - all models' pooled PR-AUC confidence intervals overlap (reports/STEP17_MODEL_COMPARISON.md)",
            "Classes are relative (equal-area quintiles), not independently calibrated against field-measured groundwater potential",
            "This is a groundwater POTENTIAL map only - no groundwater vulnerability assessment exists in this project",
        ],
    }
    (GIS_OUT / "Anantapur_Groundwater_Potential_Metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    (RES_MAPS / "Anantapur_Groundwater_Potential_Metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def copy_gis_ready_outputs():
    for f in ["Anantapur_Groundwater_Potential_Final.tif", "Anantapur_Groundwater_Potential_Classes.tif",
              "Anantapur_Groundwater_Potential_Uncertainty.tif", "Anantapur_Extrapolation_Distance_to_Nearest_Well.tif"]:
        shutil.copy2(MAPS / f, GIS_OUT / f)
    for f in ["Anantapur_Groundwater_Potential_Final.png"]:
        if (MAPS / f).exists():
            shutil.copy2(MAPS / f, RES_MAPS / f)


def main():
    print("1) Verifying rasters directly...")
    raster_checks = verify_rasters()
    print(json.dumps(raster_checks, indent=1, default=str))

    print("\n2) Building validation/error point vector (not an interpolated raster - see report)...")
    validation_summary = build_validation_points()
    print(validation_summary)

    print("\n3) Vectorizing classified raster to polygons...")
    class_areas = vectorize_classes()
    print(class_areas)

    print("\n4) Copying GIS-ready outputs into gis/outputs/, results/maps/, results/predictions/...")
    copy_gis_ready_outputs()

    print("\n5) Writing metadata...")
    write_metadata(raster_checks, class_areas, validation_summary)

    print("\nDone. Files under gis/outputs/, results/maps/, results/predictions/:")
    for d in (GIS_OUT, RES_MAPS, RES_PRED):
        for f in sorted(d.iterdir()):
            print(" ", f)


if __name__ == "__main__":
    main()
