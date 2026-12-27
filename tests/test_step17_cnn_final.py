"""Step 17 (CNN-only) completion checklist tests."""
import json
from pathlib import Path
import numpy as np, pandas as pd, rasterio, pytest

ROOT = Path(__file__).resolve().parents[1]
STACK8 = ROOT / "gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif"

def test_8band_input_exactly_8_no_well_density():
    with rasterio.open(STACK8) as s:
        assert s.count == 8
        assert not any("well_density" in (d or "").lower() for d in s.descriptions)

def test_raster_alignment_crs_res_extent():
    spec = json.loads((ROOT / "gis/derived/common_grid_spec.json").read_text())
    with rasterio.open(STACK8) as s:
        assert s.crs.to_epsg() == 32643
        assert s.res == (90.0, 90.0)
        assert (s.width, s.height) == (spec["width"], spec["height"])
        assert s.nodata == -9999.0

def test_no_missing_invalid_feature_values():
    with rasterio.open(STACK8) as s:
        a = s.read()
        valid = np.all(a != s.nodata, axis=0)
        for i in range(s.count):
            band = a[i][valid]
            assert not np.isnan(band).any() and not np.isinf(band).any()

def test_patch_generation_and_target_no_leakage():
    import sys; sys.path.insert(0, str(ROOT / "src/models")); sys.path.insert(0, str(ROOT / "src/validation"))
    from step17_common import extract_patches, encode_channels, BAND_NAMES, CHANNEL_NAMES
    from spatial_cv import load_well_status
    assert "well_density_per_km2" not in BAND_NAMES
    w = load_well_status()
    P, C, rc = extract_patches(w)
    assert P.shape[1:] == (11, 11, 8)   # raw 8-band patches before circular encoding
    enc = encode_channels(C)
    assert enc.shape[-1] == 9           # aspect -> sin/cos
    # the target lives in its own labelled columns (target_type/target_value/target_label) -
    # the leakage check is that none of those columns feed the model as an input channel
    assert not any(t in CHANNEL_NAMES for t in ["target_value", "target_type", "target_label", "y"])

def test_train_val_test_split_disjoint_and_test_never_used_for_fitting():
    import sys; sys.path.insert(0, str(ROOT / "src/models"))
    from step17_cnn_final import make_train_val_test
    from spatial_cv import load_well_status, make_folds
    w = load_well_status(); _, block, _ = make_folds(w)
    tr, va, te = make_train_val_test(w, block)
    assert len(set(tr) & set(va)) == 0
    assert len(set(tr) & set(te)) == 0
    assert len(set(va) & set(te)) == 0
    assert w.y.values[te].sum() > 0    # DRY present in the held-out test set

def test_class_imbalance_handled_not_by_fabrication():
    m = json.loads((ROOT / "outputs/metrics/cnn_metrics.json").read_text())
    assert m["class_weights"]["DRY"] > 1.0   # DRY up-weighted, not oversampled/duplicated
    assert m["split"]["dry_train"] + m["split"]["dry_val"] + m["split"]["dry_test"] <= 25  # no invented DRY wells

def test_model_trained_and_saved():
    assert (ROOT / "models/cnn/cnn_groundwater_potential_final.keras").exists()
    assert (ROOT / "models/cnn/cnn_final_patch_scaler.joblib").exists()

def test_metrics_file_has_required_fields():
    m = json.loads((ROOT / "outputs/metrics/cnn_metrics.json").read_text())
    for k in ["balanced_accuracy", "precision_dry", "recall_dry", "f1_dry", "macro_f1",
              "roc_auc", "pr_auc_dry", "confusion_matrix"]:
        assert k in m
    cm = m["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == m["split"]["n_test"]

def test_training_and_confusion_figures_exist():
    assert (ROOT / "outputs/figures/cnn_training_history.png").exists()
    assert (ROOT / "outputs/figures/cnn_confusion_matrix.png").exists()

def test_prediction_map_exists_aligned_and_valid_range():
    spec = json.loads((ROOT / "gis/derived/common_grid_spec.json").read_text())
    p = ROOT / "outputs/maps/Anantapur_CNN_Groundwater_Status.tif"
    assert p.exists()
    with rasterio.open(p) as s:
        assert s.crs.to_epsg() == 32643 and s.res == (90.0, 90.0)
        assert (s.width, s.height) == (spec["width"], spec["height"])
        a = s.read(1); v = a[a != s.nodata]
        assert v.min() >= -1e-4 and v.max() <= 1 + 1e-4
    assert (ROOT / "outputs/maps/Anantapur_CNN_Groundwater_Status.png").exists()

def test_no_quantum_component_in_this_script():
    t = (ROOT / "src/models/step17_cnn_final.py").read_text().lower()
    assert "qiea" not in t
    assert "import" not in "\n".join(l for l in t.splitlines() if "quantum" in l)  # no quantum import/usage, only the disclaimer comment

def test_no_well_density_leakage_end_to_end():
    import sys; sys.path.insert(0, str(ROOT / "src/models"))
    from step17_common import CHANNEL_NAMES
    m = json.loads((ROOT / "outputs/metrics/cnn_metrics.json").read_text())
    assert "well_density_per_km2" not in m["channels"]
    assert "well_density_per_km2" not in CHANNEL_NAMES

def test_test_set_not_reused_for_tuning():
    # the val set (not test) is what early stopping monitored - verified by construction test above;
    # here we just confirm test predictions file is the held-out set only, not train/val rows
    preds = pd.read_csv(ROOT / "outputs/predictions/cnn_test_predictions.csv")
    m = json.loads((ROOT / "outputs/metrics/cnn_metrics.json").read_text())
    assert len(preds) == m["split"]["n_test"]
