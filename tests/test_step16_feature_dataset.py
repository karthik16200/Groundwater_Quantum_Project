"""Step 16 tests: final_groundwater_features_v2.csv integrity (groundwater potential only)."""
from pathlib import Path
import numpy as np, pandas as pd, rasterio, pytest

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/processed/final_groundwater_features_v2.csv"
STACK = ROOT / "gis/derived/Anantapur_FeatureStack_UTM43N.tif"
SHARED = ["elevation_m","slope_deg","aspect_deg","profile_curvature","twi",
          "drainage_density_km_per_km2","dist_to_drainage_m","dist_to_waterbody_m","aspect_sin","aspect_cos"]

@pytest.fixture(scope="module")
def df(): return pd.read_csv(CSV)

def test_shape_and_targets(df):
    assert len(df) == 6277
    assert df.target_type.value_counts().to_dict() == {"well_status_proxy": 6076, "measured_depth_to_water_m": 201}

def test_no_missing_inf_nodata_in_shared_features(df):
    assert df[SHARED].isna().sum().sum() == 0
    assert not np.isinf(df[SHARED]).any().any()
    assert (df[SHARED] == -9999).sum().sum() == 0

def test_no_constant_features(df):
    assert all(df[c].nunique() > 1 for c in SHARED)

def test_unique_sample_ids(df):
    assert not df.sample_id.duplicated().any()

def test_well_density_excluded_for_well_status_leakage(df):
    w = df[df.target_type == "well_status_proxy"]
    assert w.well_density_per_km2.isna().all()
    assert df[df.target_type == "measured_depth_to_water_m"].well_density_per_km2.notna().all()

def test_well_status_binary(df):
    w = df[df.target_type == "well_status_proxy"]
    assert set(w.target_value.unique()) == {0.0, 1.0}

def test_depth_target_is_real_nonnegative_meters(df):
    d = df[df.target_type == "measured_depth_to_water_m"]
    assert (d.target_value >= 0).all() and (d.target_value == d.latest_depth_to_water_m).all()

def test_no_vulnerability_columns(df):
    assert not any("vulnerab" in c.lower() or "drastic" in c.lower() for c in df.columns)

def test_feature_stack_aligned():
    with rasterio.open(STACK) as s:
        assert s.count == 9 and str(s.crs) == "EPSG:32643"
        assert s.res == (90.0, 90.0) and (s.width, s.height) == (2064, 1909)
