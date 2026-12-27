"""
Step 17 - final training on ALL labelled wells + groundwater-potential map.

Model choice follows the PRE-DECLARED rule: highest pooled out-of-fold PR-AUC among
{RF, DNN, CNN, QI-CNN} (outputs/metrics/step17_model_comparison.csv). Nothing here is tuned on test folds;
final models are refit on all 6,076 wells, so in-sample map values at wells are NOT a validation.

Potential index = 1 - P(DRY) in [0,1]. It is a RANKING SCORE from class-weighted models, not a calibrated probability.
Classes = equal-area quintiles of the index over valid pixels: class k = index between the (k-1)/5 and k/5
quantiles (Very Low ... Very High). Relative classes: 20% of the district area falls in each class BY CONSTRUCTION.
Uncertainty = SD of the potential index across 3 seeds (NN) or across trees (RF).

Run: python3 src/visualization/step17_final_map.py
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/models", "src/validation", "src/optimization"): sys.path.insert(0, str(ROOT / p))
from step17_common import *
from spatial_cv import load_well_status, make_folds
from step17_run_qi_cnn import decode, inner_folds, make_fitness, fit_predict, N_BITS
from qiea import QIEA
import joblib, rasterio
from sklearn.ensemble import RandomForestClassifier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

OUT = ROOT / "outputs"; MODEL_DIR = ROOT / "models"
DEFAULT_CFG = dict(layers=BAND_NAMES, channels=list(range(9)), patch=9, f1=16, f2=32, dense=32, dropout=0.3, lr=1e-3)

def read_stack():
    with rasterio.open(STACK) as s:
        a = s.read().astype("float32"); prof = s.profile.copy(); tr = s.transform; crs = s.crs
    valid = np.all(a != NODATA, axis=0); a[:, ~valid] = np.nan
    return a, valid, prof

def predict_map(kind, cfg, models, scaler, arr, valid, seeds_models):
    """Return list of per-model score maps (H,W) of P(DRY), NaN outside valid."""
    H, W = valid.shape; enc = encode_channels(np.moveaxis(arr, 0, -1))          # H,W,9 (NaN preserved)
    out = []
    if kind == "rf":
        idx = np.where(valid.ravel())[0]; X = enc.reshape(-1, 9)[idx]; res = np.full(H * W, np.nan, "float32")
        m = models[0]; 
        for s in range(0, len(idx), 200000): res[idx[s:s+200000]] = m.predict_proba(X[s:s+200000])[:, 1]
        # per-tree SD for uncertainty
        sd = np.full(H * W, np.nan, "float32")
        for s in range(0, len(idx), 200000):
            xs = X[s:s+200000]; sd[idx[s:s+200000]] = np.std([t.predict_proba(xs)[:, 1] for t in m.estimators_[:60]], axis=0)
        return [res.reshape(H, W)], sd.reshape(H, W)
    Z = scaler.transform(enc.reshape(-1, 9)).reshape(H, W, 9) if kind == "dnn" else None
    if kind == "dnn":
        idx = np.where(valid.ravel())[0]; X = Z.reshape(-1, 9)[idx]; maps = []
        for m in models:
            res = np.full(H * W, np.nan, "float32")
            for s in range(0, len(idx), 200000): res[idx[s:s+200000]] = m.predict(X[s:s+200000], verbose=0).ravel()
            maps.append(res.reshape(H, W))
        return maps, None
    # CNN / QI-CNN: patches of cfg['patch'] around every valid pixel
    size = cfg["patch"]; h = size // 2; ch = cfg["channels"]
    Zc = scaler.transform(enc.reshape(-1, 9)).reshape(H, W, 9)[..., ch]
    Zc = np.where(np.isnan(enc[..., ch]), 0.0, Zc).astype("float32")             # NoData -> scaled median (0), as in training
    padded = np.pad(Zc, ((h, h), (h, h), (0, 0))); maps = []
    win = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(0, 1))   # H,W,C,size,size
    for m in models:
        res = np.full((H, W), np.nan, "float32")
        for r0 in range(0, H, 12):
            r1 = min(H, r0 + 12); vv = valid[r0:r1]
            if not vv.any(): continue
            blk = win[r0:r1][vv].transpose(0, 2, 3, 1)                              # n,size,size,C
            res[r0:r1][vv] = m.predict(np.ascontiguousarray(blk), batch_size=4096, verbose=0).ravel()
        maps.append(res)
    return maps, None

def main():
    import tensorflow as tf
    comp = pd.read_csv(OUT / "metrics/step17_model_comparison.csv").set_index("key")
    cand = comp.loc[["rf", "dnn", "cnn", "qi_cnn"]]; kind = cand.pr_auc_dry.idxmax()
    print("selected by pre-declared rule:", kind, cand.pr_auc_dry.round(4).to_dict(), flush=True)
    w = load_well_status(); y = w.y.values; xy = w[["x_utm", "y_utm"]].values; fold, block, _ = make_folds(w)
    P, C, rc = extract_patches(w); Xp = encode_channels(P); Xc = encode_channels(C); all_idx = np.arange(len(w))
    arr, valid, prof = read_stack(); cfg = DEFAULT_CFG; info = {"selected_model": kind, "rule": "highest pooled OOF PR-AUC among rf/dnn/cnn/qi_cnn",
                                                                "pooled_oof_pr_auc": cand.pr_auc_dry.to_dict()}
    MODEL_DIR.mkdir(exist_ok=True)
    for sub in ("random_forest", "dnn", "cnn", "quantum_inspired"): (MODEL_DIR / sub).mkdir(exist_ok=True)
    # --- fit ALL four final models (saved), map from the selected one ---
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=SEED).fit(Xc, y)
    joblib.dump(rf, MODEL_DIR / "random_forest/rf_potential_step17_final.joblib")
    sc_tab = PatchScaler().fit(Xc); Zc = sc_tab.transform(Xc); joblib.dump(sc_tab, MODEL_DIR / "dnn/step17_tabular_scaler.joblib")
    itr, iva = inner_block_split(all_idx, block, y=y); cw = class_weight(y[itr]); sw = lambda i: np.where(y[i] == 1, cw[1], 1.0)
    dnns = []
    for s in range(3):
        set_seeds(SEED + s); d = build_mlp(9)
        d.fit(Zc[itr], y[itr], sample_weight=sw(itr), validation_data=(Zc[iva], y[iva], sw(iva)), epochs=60, batch_size=128,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)], verbose=0); dnns.append(d)
    dnns[0].save(MODEL_DIR / "dnn/dnn_potential_step17_final.keras")
    sc_p = PatchScaler().fit(Xp); Zp = sc_p.transform(Xp); joblib.dump(sc_p, MODEL_DIR / "cnn/step17_patch_scaler.joblib")
    cnns = []
    for s in range(3):
        set_seeds(SEED + s); m = build_cnn(9, 9); m.fit(crop(Zp, 9), y, epochs=8, batch_size=128, class_weight=class_weight(y), verbose=0); cnns.append(m)
    cnns[0].save(MODEL_DIR / "cnn/cnn_potential_step17_final.keras")
    # QIEA on ALL data (inner buffered 2-fold spatial CV), then refit
    folds = inner_folds(all_idx, xy, y, block); fit = make_fitness(Zp, y, folds)
    q = QIEA(N_BITS, fit, pop_size=6, generations=7, seed=SEED); qb, qf = q.run(); qcfg = decode(qb)
    qis = []
    for s in range(3):
        m, _ = fit_predict(qcfg, Zp, y, all_idx, all_idx[:5], SEED + s); qis.append(m)
    qis[0].save(MODEL_DIR / "quantum_inspired/qi_cnn_potential_step17_final.keras")
    (MODEL_DIR / "quantum_inspired/qi_cnn_selected_config.json").write_text(json.dumps(dict(config=qcfg, bits=[int(b) for b in qb], inner_pr_auc=qf, n_evals=q.n_evals, history=q.history), indent=1, default=float))
    info["qi_final_config"] = qcfg; info["qi_final_inner_pr_auc"] = qf
    # --- map from selected model ---
    if kind == "rf": maps, sd = predict_map("rf", cfg, [rf], None, arr, valid, None)
    elif kind == "dnn": maps, sd = predict_map("dnn", cfg, dnns, sc_tab, arr, valid, None)
    elif kind == "cnn": maps, sd = predict_map("cnn", DEFAULT_CFG, cnns, sc_p, arr, valid, None)
    else: maps, sd = predict_map("qi_cnn", qcfg, qis, sc_p, arr, valid, None)
    pot = 1.0 - np.mean(maps, axis=0)
    if sd is None: sd = np.std(maps, axis=0)
    v = valid & np.isfinite(pot)
    qs = np.quantile(pot[v], [0.2, 0.4, 0.6, 0.8]); cls = np.zeros(pot.shape, "uint8"); cls[v] = 1 + np.searchsorted(qs, pot[v], side="right")
    info["class_break_values"] = qs.tolist(); info["n_valid_pixels"] = int(v.sum()); info["class_pixel_share"] = {int(k): float((cls[v] == k).mean()) for k in range(1, 6)}
    p2 = prof.copy(); p2.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    for name, data, dt in (("Anantapur_Groundwater_Potential_Final.tif", pot, "float32"), ("Anantapur_Groundwater_Potential_Uncertainty.tif", sd, "float32")):
        d = np.where(v, data, -9999.0).astype("float32"); p2["dtype"] = dt
        with rasterio.open(OUT / "maps" / name, "w", **p2) as dst: dst.write(d, 1)
    p3 = p2.copy(); p3.update(dtype="uint8", nodata=0)
    with rasterio.open(OUT / "maps/Anantapur_Groundwater_Potential_Classes.tif", "w", **p3) as dst: dst.write(cls, 1)
    # proxy check at wells (IN-SAMPLE for final model - descriptive only)
    r, c = rc[:, 0], rc[:, 1]; ps = pot[r, c]
    info["in_sample_mean_potential_dry"] = float(np.nanmean(ps[y == 1])); info["in_sample_mean_potential_perennial"] = float(np.nanmean(ps[y == 0]))
    info["in_sample_class_of_dry_wells"] = {int(k): int((cls[r, c][y == 1] == k).sum()) for k in range(1, 6)}
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6)); ext = [prof["transform"] * (0, 0), prof["transform"] * (prof["width"], prof["height"])]
    extent = [ext[0][0] / 1000, ext[1][0] / 1000, ext[1][1] / 1000, ext[0][1] / 1000]
    im = ax[0].imshow(np.where(v, pot, np.nan), cmap="viridis", extent=extent); ax[0].set_title("Groundwater potential index\n(1 − P(DRY); ranking score, not calibrated)"); plt.colorbar(im, ax=ax[0], shrink=.75)
    colors = ["#d7191c", "#fdae61", "#ffffbf", "#a6d96a", "#1a9641"]; names = ["Very Low", "Low", "Moderate", "High", "Very High"]
    im2 = ax[1].imshow(np.where(v, cls, np.nan), cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(.5, 6.5), 5), extent=extent)
    cb = plt.colorbar(im2, ax=ax[1], ticks=range(1, 6), shrink=.75); cb.ax.set_yticklabels(names); ax[1].set_title("Relative classes: equal-area quintiles of the index")
    dry = w[w.y == 1]; ax[1].scatter(dry.x_utm / 1000, dry.y_utm / 1000, s=10, c="k", marker="x", label="DRY wells (25)"); ax[1].legend(loc="lower left", fontsize=8)
    im3 = ax[2].imshow(np.where(v, sd, np.nan), cmap="magma", extent=extent); ax[2].set_title("Uncertainty (SD across ensemble members)"); plt.colorbar(im3, ax=ax[2], shrink=.75)
    for a in ax: a.set_xlabel("Easting (km, UTM 43N)"); a.set_ylabel("Northing (km)")
    plt.suptitle(f"Anantapur groundwater potential — model: {dict(rf='Random Forest', dnn='DNN', cnn='CNN', qi_cnn='Quantum-inspired CNN')[kind]} (trained on PERENNIAL/DRY well-status proxy)", fontsize=11)
    plt.tight_layout(); plt.savefig(OUT / "figures/Anantapur_Groundwater_Potential_Final.png", dpi=150); plt.close()
    (OUT / "metrics/step17_final_map_info.json").write_text(json.dumps(info, indent=1, default=float)); print(json.dumps(info, indent=1, default=float))

if __name__ == "__main__":
    main()
