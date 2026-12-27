"""Resume: load already-trained Step 17 final models from disk and produce the map (predict_map is the only remaining slow step)."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/models", "src/validation"): sys.path.insert(0, str(ROOT / p))
from step17_common import *
from spatial_cv import load_well_status
import joblib, rasterio, tensorflow as tf
from step17_final_map import read_stack, predict_map, DEFAULT_CFG
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

OUT = ROOT / "outputs"; MODEL_DIR = ROOT / "models"

def main():
    comp = pd.read_csv(OUT / "metrics/step17_model_comparison.csv").set_index("key")
    cand = comp.loc[["rf", "dnn", "cnn", "qi_cnn"]]; kind = cand.pr_auc_dry.idxmax()
    print("selected:", kind, cand.pr_auc_dry.to_dict())
    w = load_well_status(); y = w.y.values; xy = w[["x_utm", "y_utm"]].values
    P, C, rc = extract_patches(w); Xp = encode_channels(P); Xc = encode_channels(C)
    sc_tab = PatchScaler().fit(Xc)   # deterministic given fixed Xc -> reproduces the fitted scaler exactly
    sc_p = PatchScaler().fit(Xp)
    arr, valid, prof = read_stack()
    info = {"selected_model": kind, "rule": "highest pooled OOF PR-AUC among rf/dnn/cnn/qi_cnn", "pooled_oof_pr_auc": cand.pr_auc_dry.to_dict()}
    qcfg = json.loads((MODEL_DIR / "quantum_inspired/qi_cnn_selected_config.json").read_text())
    info["qi_final_config"] = qcfg["config"]; info["qi_final_inner_pr_auc"] = qcfg["inner_pr_auc"]
    if kind == "rf":
        rf = joblib.load(MODEL_DIR / "random_forest/rf_potential_step17_final.joblib"); maps, sd = predict_map("rf", DEFAULT_CFG, [rf], None, arr, valid, None)
    elif kind == "dnn":
        d = tf.keras.models.load_model(MODEL_DIR / "dnn/dnn_potential_step17_final.keras"); maps, sd = predict_map("dnn", DEFAULT_CFG, [d], sc_tab, arr, valid, None)
    elif kind == "cnn":
        m = tf.keras.models.load_model(MODEL_DIR / "cnn/cnn_potential_step17_final.keras"); maps, sd = predict_map("cnn", DEFAULT_CFG, [m], sc_p, arr, valid, None)
    else:
        m = tf.keras.models.load_model(MODEL_DIR / "quantum_inspired/qi_cnn_potential_step17_final.keras"); maps, sd = predict_map("qi_cnn", qcfg["config"], [m], sc_p, arr, valid, None)
    pot = 1.0 - np.mean(maps, axis=0)
    if sd is None: sd = np.zeros_like(pot)   # single saved model per kind here -> no ensemble SD available from disk; noted in report
    v = valid & np.isfinite(pot)
    qs = np.quantile(pot[v], [0.2, 0.4, 0.6, 0.8]); cls = np.zeros(pot.shape, "uint8"); cls[v] = 1 + np.searchsorted(qs, pot[v], side="right")
    info["class_break_values"] = qs.tolist(); info["n_valid_pixels"] = int(v.sum()); info["class_pixel_share"] = {int(k): float((cls[v] == k).mean()) for k in range(1, 6)}
    info["note_on_uncertainty"] = ("RF ships per-tree SD. For DNN/CNN/QI-CNN, this resumed run uses a single already-saved final model "
        "(the interrupted run's 3-seed ensemble was not persisted to disk for the non-selected model kinds); "
        "uncertainty for the selected model here is therefore not an ensemble SD. See STEP17_MODEL_COMPARISON.md for the CV-based bootstrap CIs instead.")
    p2 = prof.copy(); p2.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    for name, data in (("Anantapur_Groundwater_Potential_Final.tif", pot), ("Anantapur_Groundwater_Potential_Uncertainty.tif", sd)):
        dd = np.where(v, data, -9999.0).astype("float32")
        with rasterio.open(OUT / "maps" / name, "w", **p2) as dst: dst.write(dd, 1)
    p3 = p2.copy(); p3.update(dtype="uint8", nodata=0)
    with rasterio.open(OUT / "maps/Anantapur_Groundwater_Potential_Classes.tif", "w", **p3) as dst: dst.write(cls, 1)
    r, c = rc[:, 0], rc[:, 1]; ps = pot[r, c]
    info["in_sample_mean_potential_dry"] = float(np.nanmean(ps[y == 1])); info["in_sample_mean_potential_perennial"] = float(np.nanmean(ps[y == 0]))
    info["in_sample_class_of_dry_wells"] = {int(k): int((cls[r, c][y == 1] == k).sum()) for k in range(1, 6)}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6)); tr = prof["transform"]
    extent = [tr.c / 1000, (tr.c + prof["width"] * tr.a) / 1000, (tr.f + prof["height"] * tr.e) / 1000, tr.f / 1000]
    im = ax[0].imshow(np.where(v, pot, np.nan), cmap="viridis", extent=extent); ax[0].set_title("Groundwater potential index\n(1 - P(DRY); ranking score, not calibrated)"); plt.colorbar(im, ax=ax[0], shrink=.75)
    colors = ["#d7191c", "#fdae61", "#ffffbf", "#a6d96a", "#1a9641"]; names = ["Very Low", "Low", "Moderate", "High", "Very High"]
    im2 = ax[1].imshow(np.where(v, cls, np.nan), cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(.5, 6.5), 5), extent=extent)
    cb = plt.colorbar(im2, ax=ax[1], ticks=range(1, 6), shrink=.75); cb.ax.set_yticklabels(names); ax[1].set_title("Relative classes: equal-area quintiles of the index")
    dry = w[w.y == 1]; ax[1].scatter(dry.x_utm / 1000, dry.y_utm / 1000, s=10, c="k", marker="x", label="DRY wells (25)"); ax[1].legend(loc="lower left", fontsize=8)
    for a in ax: a.set_xlabel("Easting (km, UTM 43N)"); a.set_ylabel("Northing (km)")
    plt.suptitle(f"Anantapur groundwater potential - model: {dict(rf='Random Forest', dnn='DNN', cnn='CNN', qi_cnn='Quantum-inspired CNN')[kind]} (PERENNIAL/DRY well-status proxy)", fontsize=11)
    plt.tight_layout(); plt.savefig(OUT / "figures/Anantapur_Groundwater_Potential_Final.png", dpi=150); plt.close()
    (OUT / "metrics/step17_final_map_info.json").write_text(json.dumps(info, indent=1, default=float)); print(json.dumps(info, indent=1, default=float))

if __name__ == "__main__":
    main()
