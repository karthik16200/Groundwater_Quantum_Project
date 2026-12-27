"""
Step 17 (CNN-only, per this session's brief) - single train/validation/test CNN run for the
groundwater-potential CNN. This SUPPLEMENTS the pooled 5-fold spatial-CV comparison already in
outputs/metrics/step17_model_comparison.csv (which remains the primary evidence for model ranking);
this script produces the specific artifacts requested here: a single held-out test set evaluated
exactly once, cnn_metrics.json, training-curve and confusion-matrix figures, and a full-raster
CNN-only prediction map. No quantum-inspired component is used or referenced in this script.

Split (spatially aware, buffered, same machinery as spatial_cv.py):
  - TEST  = spatial_cv fold 0's test blocks (buffered 2 km from anything used in training/validation)
  - VAL   = a block-wise subset of the remaining (fold 0 training) data, held out for early stopping
            and threshold selection only - never used to fit weights
  - TRAIN = everything else

Run: python3 src/models/step17_cnn_final.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
from step17_common import *
from spatial_cv import load_well_status, make_folds, BUFFER_M
from scipy.spatial import cKDTree
import joblib, rasterio, tensorflow as tf
from sklearn.metrics import confusion_matrix
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = ROOT / "outputs"; MODEL_DIR = ROOT / "models/cnn"
PATCH_SIZE = 9   # 9x9 px @ 90 m = 810 m x 810 m window, chosen in Step 17's original CNN run


def make_train_val_test(w, block):
    """TEST = spatial_cv fold-0 test (already 2km-buffered from its training pool).
    VAL = a further block-wise 20% carve-out of the fold-0 TRAINING pool (buffered from TEST already;
    also buffered from the remaining TRAIN by construction since whole blocks move together)."""
    fold, _, splits = make_folds(w)
    train_pool, test_idx = splits[0]
    y = w.y.values
    tr_idx, val_idx = inner_block_split(train_pool, block, frac=0.2, seed=SEED, y=y)
    return tr_idx, val_idx, test_idx


def main():
    set_seeds()
    w = load_well_status(); y = w.y.values
    _, block, _ = make_folds(w)
    tr, va, te = make_train_val_test(w, block)
    print(f"TRAIN n={len(tr)} (DRY={int(y[tr].sum())})  VAL n={len(va)} (DRY={int(y[va].sum())})  TEST n={len(te)} (DRY={int(y[te].sum())})")

    P, C, rc = extract_patches(w)               # (n, 11, 11, 8) raw patches, centre pixel
    Xp = encode_channels(P)                      # -> 9 channels (aspect -> sin/cos), lossless circular encoding
    scaler = PatchScaler().fit(Xp[tr])           # fit scaling on TRAIN ONLY
    Z = scaler.transform(Xp)
    X = crop(Z, PATCH_SIZE)

    cw = class_weight(y[tr])
    print("class weights (0=PERENNIAL,1=DRY):", cw)

    model = build_cnn(PATCH_SIZE, X.shape[-1], f1=16, f2=32, dense=32, dropout=0.3, lr=1e-3)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    hist = model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), sample_weight=np.where(y[tr] == 1, cw[1], 1.0),
                      epochs=100, batch_size=128, class_weight=None, callbacks=[es], verbose=0)
    n_epochs_run = len(hist.history["loss"])
    print(f"trained for {n_epochs_run} epochs (early stopping, best restored)")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "cnn_groundwater_potential_final.keras")
    joblib.dump(scaler, MODEL_DIR / "cnn_final_patch_scaler.joblib")

    # -------- evaluate ONCE on the held-out test set --------
    p_test = model.predict(X[te], verbose=0).ravel()
    thr = 0.5
    yhat = (p_test >= thr).astype(int)
    m = metrics_row(y[te], p_test, thr=thr)
    tn, fp, fn, tp = confusion_matrix(y[te], yhat, labels=[0, 1]).ravel()

    metrics = dict(
        split=dict(n_train=len(tr), dry_train=int(y[tr].sum()), n_val=len(va), dry_val=int(y[va].sum()),
                   n_test=len(te), dry_test=int(y[te].sum())),
        patch_size=PATCH_SIZE, channels=CHANNEL_NAMES, seed=SEED, epochs_run=n_epochs_run, threshold=thr,
        class_weights={"PERENNIAL": cw[0], "DRY": cw[1]},
        balanced_accuracy=m["balanced_accuracy"], precision_dry=m["dry_precision"], recall_dry=m["dry_recall"],
        f1_dry=m["dry_f1"], macro_f1=m["macro_f1"], accuracy=m["accuracy"],
        roc_auc=None if np.isnan(m["roc_auc"]) else m["roc_auc"],
        pr_auc_dry=None if np.isnan(m["pr_auc_dry"]) else m["pr_auc_dry"],
        confusion_matrix=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
    )
    (OUT / "metrics/cnn_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    pd.DataFrame({"sample_id": w.sample_id.values[te], "y_true_dry": y[te], "p_dry": p_test, "y_pred_dry": yhat}
                 ).to_csv(OUT / "predictions/cnn_test_predictions.csv", index=False)
    pd.DataFrame(hist.history).to_csv(OUT / "metrics/cnn_training_history.csv", index=False)

    # -------- figures --------
    plt.figure(figsize=(6, 4))
    plt.plot(hist.history["loss"], label="train loss")
    plt.plot(hist.history["val_loss"], label="val loss")
    plt.axvline(n_epochs_run - es.patience - 1, color="grey", ls=":", label="best epoch (restored)")
    plt.xlabel("epoch"); plt.ylabel("weighted binary cross-entropy"); plt.title("CNN training history (single train/val/test split)")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT / "figures/cnn_training_history.png", dpi=150); plt.close()

    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["PERENNIAL", "DRY"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["PERENNIAL", "DRY"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"CNN confusion matrix - held-out test (n={len(te)}, DRY={int(y[te].sum())})")
    plt.colorbar(im, ax=ax, shrink=0.8); plt.tight_layout(); plt.savefig(OUT / "figures/cnn_confusion_matrix.png", dpi=150); plt.close()

    # -------- full-raster CNN-only prediction map --------
    with rasterio.open(STACK) as s:
        arr = s.read().astype("float32"); prof = s.profile.copy()
    valid = np.all(arr != NODATA, axis=0)
    enc = encode_channels(np.moveaxis(arr, 0, -1))
    Zfull = scaler.transform(enc.reshape(-1, 9)).reshape(*valid.shape, 9)
    Zfull = np.where(np.isnan(enc), 0.0, Zfull).astype("float32")
    h = PATCH_SIZE // 2
    padded = np.pad(Zfull, ((h, h), (h, h), (0, 0)))
    win = np.lib.stride_tricks.sliding_window_view(padded, (PATCH_SIZE, PATCH_SIZE), axis=(0, 1))
    H, W = valid.shape
    pred = np.full((H, W), np.nan, "float32")
    for r0 in range(0, H, 16):
        r1 = min(H, r0 + 16); vv = valid[r0:r1]
        if not vv.any(): continue
        blk = win[r0:r1][vv].transpose(0, 2, 3, 1)
        pred[r0:r1][vv] = model.predict(np.ascontiguousarray(blk), batch_size=4096, verbose=0).ravel()
    v = valid & np.isfinite(pred)
    status = np.where(v, pred, np.nan)   # P(DRY); "CNN groundwater status" score per the well-status proxy

    p2 = prof.copy(); p2.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(OUT / "maps/Anantapur_CNN_Groundwater_Status.tif", "w", **p2) as dst:
        dst.write(np.where(v, status, -9999.0).astype("float32"), 1)
        dst.set_band_description(1, "P(DRY) - CNN groundwater-status score, well-status proxy")

    fig, ax = plt.subplots(figsize=(7, 6))
    tr_ = prof["transform"]
    extent = [tr_.c / 1000, (tr_.c + prof["width"] * tr_.a) / 1000, (tr_.f + prof["height"] * tr_.e) / 1000, tr_.f / 1000]
    im = ax.imshow(status, cmap="RdYlGn_r", extent=extent, vmin=0, vmax=1)
    dryw = w[w.y == 1]
    ax.scatter(dryw.x_utm.values / 1000, dryw.y_utm.values / 1000, s=12, marker="x", c="black", label="DRY wells (25)")
    plt.colorbar(im, ax=ax, label="P(DRY) - higher = lower predicted groundwater status/potential")
    ax.set_xlabel("Easting (km, UTM 43N)"); ax.set_ylabel("Northing (km)")
    ax.set_title("Anantapur - CNN groundwater-status prediction\n(8-band leakage-safe stack, PERENNIAL/DRY proxy)")
    ax.legend(loc="lower left", fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "maps/Anantapur_CNN_Groundwater_Status.png", dpi=150); plt.close()

    with rasterio.open(OUT / "maps/Anantapur_CNN_Groundwater_Status.tif") as s:
        assert s.crs.to_epsg() == 32643 and s.res == (90.0, 90.0) and s.nodata == -9999.0
        a = s.read(1); vv = a[a != s.nodata]
        print(f"map check: CRS={s.crs}, res={s.res}, size={s.width}x{s.height}, valid px={vv.size}, "
              f"P(DRY) range=[{vv.min():.4f}, {vv.max():.4f}]")

    print("\nSaved:")
    print(" ", MODEL_DIR / "cnn_groundwater_potential_final.keras")
    print(" ", OUT / "metrics/cnn_metrics.json")
    print(" ", OUT / "figures/cnn_training_history.png")
    print(" ", OUT / "figures/cnn_confusion_matrix.png")
    print(" ", OUT / "maps/Anantapur_CNN_Groundwater_Status.tif")
    print(" ", OUT / "maps/Anantapur_CNN_Groundwater_Status.png")


if __name__ == "__main__":
    main()
