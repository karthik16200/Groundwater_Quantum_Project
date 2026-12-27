"""
Step 17 - baseline models (RF, DNN, CNN, location-only diagnostic, ablations) under the SAME
buffered spatial block CV. Groundwater-potential only; no well density; target never a feature.
Positive class for metrics = DRY (minority). Score = P(DRY); potential index = 1 - P(DRY).

Run: python3 src/models/step17_run_cv.py
"""
import sys, time, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "validation"))
from step17_common import *
from spatial_cv import load_well_status, make_folds, audit
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

OUT = ROOT / "outputs"
def rf(seed=SEED): return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                                    n_jobs=1, random_state=seed)

def main():
    import tensorflow as tf
    set_seeds()
    w = load_well_status(); y = w.y.values
    fold, block, splits = make_folds(w)
    a = audit(w, fold, block, splits); a.to_csv(OUT / "metrics/step17_cv_fold_audit.csv", index=False)
    P, C, rc = extract_patches(w); Xp = encode_channels(P); Xc = encode_channels(C)   # patches (n,11,11,9), centre (n,9)
    Xlin = C.copy()                                                                    # 8 raw layers (aspect linear) - ablation
    Xloc = w[["x_utm", "y_utm"]].values
    Xnowb = Xc[:, [i for i, n in enumerate(CHANNEL_NAMES) if n != "dist_to_waterbody_m"]]
    oof = pd.DataFrame({"sample_id": w.sample_id, "fold": fold, "block": block, "y_dry": y})
    for m in ["rf", "dnn", "cnn", "location_only_rf", "rf_aspect_linear_8ch", "rf_without_dist_waterbody"]: oof[m] = np.nan
    imp_rows, hist_rows = [], []
    t0 = time.time()
    for k, (tr, te) in enumerate(splits):
        print(f"fold {k}: train {len(tr)} (DRY {y[tr].sum()}) test {len(te)} (DRY {y[te].sum()})", flush=True)
        # scaler for tabular + patches fitted on TRAIN only
        sc_tab = PatchScaler().fit(Xc[tr]); Zc = sc_tab.transform(Xc)
        sc_p = PatchScaler().fit(Xp[tr]); Zp = sc_p.transform(Xp)
        # --- Random Forest (scale-free, but same 9 channels) ---
        m = rf().fit(Xc[tr], y[tr]); oof.loc[te, "rf"] = m.predict_proba(Xc[te])[:, 1]
        pi = permutation_importance(m, Xc[te], y[te], scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1)
        for j, n in enumerate(CHANNEL_NAMES):
            imp_rows.append(dict(fold=k, feature=n, impurity=m.feature_importances_[j], permutation_pr_auc_drop=pi.importances_mean[j]))
        # --- diagnostics / ablations ---
        oof.loc[te, "location_only_rf"] = rf().fit(Xloc[tr], y[tr]).predict_proba(Xloc[te])[:, 1]
        oof.loc[te, "rf_aspect_linear_8ch"] = rf().fit(Xlin[tr], y[tr]).predict_proba(Xlin[te])[:, 1]
        oof.loc[te, "rf_without_dist_waterbody"] = rf().fit(Xnowb[tr], y[tr]).predict_proba(Xnowb[te])[:, 1]
        # --- inner spatial-block validation (early stopping only; test fold untouched) ---
        itr, iva = inner_block_split(tr, block, y=y)
        # --- DNN ---
        set_seeds(SEED + k)
        cw = class_weight(y[itr]); sw = lambda idx: np.where(y[idx] == 1, cw[1], 1.0)
        d = build_mlp(Zc.shape[1])
        h = d.fit(Zc[itr], y[itr], sample_weight=sw(itr), validation_data=(Zc[iva], y[iva], sw(iva)), epochs=60, batch_size=128,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)], verbose=0)
        oof.loc[te, "dnn"] = d.predict(Zc[te], verbose=0).ravel()
        for e, (l, vl) in enumerate(zip(h.history["loss"], h.history["val_loss"])): hist_rows.append(dict(fold=k, epoch=e + 1, loss=l, val_loss=vl))
        # --- CNN baseline (fixed a-priori config, 9x9 patch, 8 epochs, trained on the whole training fold) ---
        set_seeds(SEED + k)
        cnn = build_cnn(9, 9); cnn.fit(crop(Zp, 9)[tr], y[tr], epochs=8, batch_size=128, class_weight=class_weight(y[tr]), verbose=0)
        oof.loc[te, "cnn"] = cnn.predict(crop(Zp, 9)[te], verbose=0).ravel()
        print(f"  done fold {k} at {time.time()-t0:.0f}s", flush=True)
    oof.to_csv(OUT / "predictions/step17_oof_predictions_baselines.csv", index=False)
    pd.DataFrame(imp_rows).to_csv(OUT / "metrics/step17_rf_feature_importance_by_fold.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(OUT / "metrics/step17_dnn_training_history.csv", index=False)
    print("saved OOF predictions")

if __name__ == "__main__":
    main()
