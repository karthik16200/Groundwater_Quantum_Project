"""Step 17 final gate: leakage, map, reproducibility, quantum-terminology checks."""
from pathlib import Path
import json
import numpy as np, pandas as pd, rasterio, pytest

ROOT = Path(__file__).resolve().parents[1]

def test_8band_stack_no_well_density():
    with rasterio.open(ROOT / "gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif") as s:
        assert s.count == 8
        assert not any("well_density" in (d or "") for d in s.descriptions)

def test_final_map_exists_and_aligned():
    spec = json.loads((ROOT / "gis/derived/common_grid_spec.json").read_text())
    for f in ["Anantapur_Groundwater_Potential_Final.tif", "Anantapur_Groundwater_Potential_Classes.tif", "Anantapur_Groundwater_Potential_Uncertainty.tif"]:
        with rasterio.open(ROOT / "outputs/maps" / f) as s:
            assert s.crs.to_epsg() == 32643 and s.res == (90.0, 90.0)
            assert (s.width, s.height) == (spec["width"], spec["height"])

def test_potential_map_range_valid():
    with rasterio.open(ROOT / "outputs/maps/Anantapur_Groundwater_Potential_Final.tif") as s:
        a = s.read(1); v = a[a != s.nodata]
    assert v.min() >= -1e-4 and v.max() <= 1 + 1e-4

def test_five_classes_present_and_roughly_equal_area():
    with rasterio.open(ROOT / "outputs/maps/Anantapur_Groundwater_Potential_Classes.tif") as s:
        a = s.read(1); v = a[a != s.nodata]
    counts = pd.Series(v).value_counts().sort_index()
    assert list(counts.index) == [1, 2, 3, 4, 5]
    assert all(0.15 < c / v.size < 0.25 for c in counts)

def test_model_comparison_no_cherry_pick_all_four_present():
    m = pd.read_csv(ROOT / "outputs/metrics/step17_model_comparison.csv")
    assert set(m.key) >= {"rf", "dnn", "cnn", "qi_cnn", "random_search_cnn", "location_only_rf",
                          "rf_aspect_linear_8ch", "rf_without_dist_waterbody"}

def test_qiea_vs_random_search_both_reported():
    q = pd.read_csv(ROOT / "outputs/metrics/step17_qiea_selected_configs.csv")
    assert len(q) == 5 and {"qiea_inner_pr_auc", "random_inner_pr_auc"} <= set(q.columns)

def test_no_quantum_hardware_claims_in_docs_or_code():
    # Disclaiming ("no quantum hardware is used") is required and expected; only an AFFIRMATIVE
    # claim of real quantum computation would violate PART 15/25 of the project rules.
    banned = ["uses quantum hardware", "runs on a quantum computer", "genuine quantum speedup",
              "achieves quantum advantage", "real quantum computation was used", "actual quantum computing was performed"]
    for f in list((ROOT / "reports").glob("*.md")) + list((ROOT / "src/optimization").glob("*.py")):
        t = f.read_text().lower()
        for b in banned:
            assert b not in t, f"{f}: found banned phrase '{b}'"

def test_cgwb_depth_negative_result_not_hidden():
    r = pd.read_csv(ROOT / "outputs/metrics/step17_cgwb_depth_cv_results.csv")
    rf_original = r[(r.target == "T_A_latest_reading") & (r.model == "random_forest")]
    assert (rf_original.pooled_r2_mean < 0).all()

def test_no_vulnerability_in_step17_code():
    # Disclaiming vulnerability ("no vulnerability layer is created") is required and expected;
    # only actual vulnerability logic (a computed index, target, or feature) would violate scope.
    banned = ["vulnerability_index", "vulnerability_target", "vulnerability_score", "drastic_index", "compute_vulnerability"]
    for f in list((ROOT / "src/models").glob("*.py")) + list((ROOT / "src/optimization").glob("*.py")) + list((ROOT / "src/visualization").glob("*.py")):
        t = f.read_text().lower()
        for b in banned:
            assert b not in t, f"{f}: found banned phrase '{b}'"

def test_final_title_unchanged():
    import yaml
    cfg = yaml.safe_load((ROOT / "config/config.yaml").read_text())
    assert cfg["project"]["full_title"] == "Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential"

def test_reproducible_feature_stack_matches_step16():
    a = pd.read_csv(ROOT / "data/processed/final_groundwater_features_v2.csv")
    assert len(a) == 6277
