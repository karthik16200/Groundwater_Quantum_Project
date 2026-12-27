"""
Step 18 audit fix: the shipped Anantapur_Groundwater_Potential_Uncertainty.tif was all-zero
(a single saved DNN, not the intended 3-seed ensemble SD - the 3-seed models from the original
step17_final_map.py run were not persisted to disk before the sandbox interrupted that run).

This script deterministically reproduces the missing 2 ensemble seeds (43, 44) with the exact
same data/split/training code as the original run (seed 42's model, dnn_potential_step17_final.keras,
is reused unchanged), recomputes a genuine per-pixel ensemble SD, and updates the uncertainty raster.
The point-prediction map (Anantapur_Groundwater_Potential_Final.tif) and its values are NOT changed.
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/models")); sys.path.insert(0, str(ROOT / "src/validation"))
from step17_common import *
from spatial_cv import load_well_status, make_folds
import joblib, rasterio, tensorflow as tf
from step17_final_map import read_stack, predict_map

OUT = ROOT / "outputs"; MODEL_DIR = ROOT / "models"

def main():
    w = load_well_status(); y = w.y.values
    _, block, _ = make_folds(w)
    P, C, rc = extract_patches(w); Xc = encode_channels(C)
    sc_tab = joblib.load(MODEL_DIR / "dnn/step17_tabular_scaler.joblib")
    Zc = sc_tab.transform(Xc)
    all_idx = np.arange(len(w))
    itr, iva = inner_block_split(all_idx, block, y=y)
    cw = class_weight(y[itr]); sw = lambda i: np.where(y[i] == 1, cw[1], 1.0)

    dnns = [tf.keras.models.load_model(MODEL_DIR / "dnn/dnn_potential_step17_final.keras")]  # seed 42, already saved
    for s in (1, 2):  # reproduces SEED+1, SEED+2 exactly as step17_final_map.py's original loop did
        set_seeds(SEED + s)
        d = build_mlp(9)
        d.fit(Zc[itr], y[itr], sample_weight=sw(itr), validation_data=(Zc[iva], y[iva], sw(iva)), epochs=60, batch_size=128,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)], verbose=0)
        dnns.append(d)
        print(f"reproduced seed {SEED+s}: val_loss history len={len(d.history.history['loss'])}")

    arr, valid, prof = read_stack()
    maps, _ = predict_map("dnn", None, dnns, sc_tab, arr, valid, None)
    pot = 1.0 - np.mean(maps, axis=0)
    sd = np.std(maps, axis=0)   # genuine 3-seed ensemble SD, in the same P(DRY)-complement units as the potential index
    v = valid & np.isfinite(pot)

    # sanity: the point-estimate map should be materially unchanged (same seed-42 model dominates the mean of 3)
    with rasterio.open(OUT / "maps/Anantapur_Groundwater_Potential_Final.tif") as s:
        old_pot = s.read(1); old_v = old_pot != s.nodata
    diff = np.abs(pot[v & old_v] - old_pot[v & old_v])
    print(f"max |new_mean_pot - old_single_model_pot| = {diff.max():.4f}, mean = {diff.mean():.5f} (expected: small, not zero, since old map used only seed 42)")

    p2 = prof.copy(); p2.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(OUT / "maps/Anantapur_Groundwater_Potential_Uncertainty.tif", "w", **p2) as dst:
        dst.write(np.where(v, sd, -9999.0).astype("float32"), 1)

    info_path = OUT / "metrics/step17_final_map_info.json"
    info = json.loads(info_path.read_text())
    info["note_on_uncertainty"] = ("FIXED (Step 18 audit): uncertainty is now a genuine 3-seed DNN ensemble SD "
        "(seeds 42/43/44; seed 42 = the already-saved final model, seeds 43/44 reproduced deterministically with "
        "identical data/split/training code). Previously this file was all-zero because only 1 of the intended 3 "
        "seeds had been persisted to disk when the original run was interrupted.")
    info["uncertainty_sd_range"] = [float(sd[v].min()), float(sd[v].max())]
    info["uncertainty_sd_mean"] = float(sd[v].mean())
    info["point_map_unchanged_check_max_abs_diff"] = float(diff.max())
    info_path.write_text(json.dumps(info, indent=1, default=float))
    print(f"SD range: [{sd[v].min():.4f}, {sd[v].max():.4f}], mean {sd[v].mean():.4f}")
    print("Updated:", OUT / "maps/Anantapur_Groundwater_Potential_Uncertainty.tif")

if __name__ == "__main__":
    main()
