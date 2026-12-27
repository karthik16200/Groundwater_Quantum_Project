"""
Step 21, Part A - Explainability.
Uses only already-trained, already-saved final models (no retraining, no new data).
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/models")); sys.path.insert(0, str(ROOT / "src/validation"))
from step17_common import *
from spatial_cv import load_well_status
import joblib, tensorflow as tf, shap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = ROOT / "outputs"

def main():
    w = load_well_status(); y = w.y.values
    P, C, rc = extract_patches(w)
    Xc = encode_channels(C)  # (n, 9) centre-pixel channels, same order as CHANNEL_NAMES

    # ---------- RF impurity + permutation importance: consolidate existing per-fold file ----------
    imp = pd.read_csv(OUT / "metrics/step17_rf_feature_importance_by_fold.csv")
    agg = imp.groupby("feature").agg(impurity_mean=("impurity", "mean"), impurity_sd=("impurity", "std"),
                                      perm_mean=("permutation_pr_auc_drop", "mean"), perm_sd=("permutation_pr_auc_drop", "std")
                                      ).reindex(CHANNEL_NAMES)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    order = agg.impurity_mean.sort_values().index
    ax[0].barh(order, agg.loc[order, "impurity_mean"], xerr=agg.loc[order, "impurity_sd"], color="#4c72b0")
    ax[0].set_title("RF impurity importance\n(mean +/- sd across 5 spatial folds)"); ax[0].set_xlabel("Importance")
    order2 = agg.perm_mean.sort_values().index
    ax[1].barh(order2, agg.loc[order2, "perm_mean"], xerr=agg.loc[order2, "perm_sd"], color="#55a868")
    ax[1].set_title("RF permutation importance\n(mean PR-AUC drop, +/- sd across folds)"); ax[1].set_xlabel("PR-AUC drop when permuted")
    plt.tight_layout(); plt.savefig(OUT / "figures/step21_rf_importance.png", dpi=150); plt.close()
    agg.to_csv(OUT / "metrics/step21_rf_importance_consolidated.csv")

    # ---------- SHAP (TreeExplainer) on the final RF, fit on ALL wells, evaluated on ALL wells ----------
    rf = joblib.load(ROOT / "models/random_forest/rf_potential_step17_final.joblib")
    expl = shap.TreeExplainer(rf)
    sv = expl.shap_values(Xc)
    sv1 = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)  # class-1 (DRY) contributions
    shap.summary_plot(sv1, Xc, feature_names=CHANNEL_NAMES, show=False, max_display=9)
    plt.title("SHAP summary - RF, P(DRY) output\n(fit on all 6,076 wells; in-sample - see limitations)")
    plt.tight_layout(); plt.savefig(OUT / "figures/step21_shap_summary_rf.png", dpi=150); plt.close()
    mean_abs_shap = pd.Series(np.abs(sv1).mean(axis=0), index=CHANNEL_NAMES).sort_values(ascending=False)
    mean_abs_shap.to_csv(OUT / "metrics/step21_shap_mean_abs_rf.csv", header=["mean_abs_shap"])
    print("SHAP mean |value| (RF, DRY class):\n", mean_abs_shap.round(4))

    # ---------- CNN interpretation: occlusion + input-gradient saliency (single-split final CNN) ----------
    cnn = tf.keras.models.load_model(ROOT / "models/cnn/cnn_groundwater_potential_final.keras")
    scaler = joblib.load(ROOT / "models/cnn/cnn_final_patch_scaler.joblib")
    Xp = encode_channels(P)
    Z = crop(scaler.transform(Xp), PATCH_SIZE := 9)
    base = cnn.predict(Z, verbose=0).ravel()

    # (a) Occlusion: zero one channel (median in scaled space) at a time, across ALL wells
    occl_drop = {}
    for i, name in enumerate(CHANNEL_NAMES):
        Zo = Z.copy(); Zo[..., i] = 0.0
        p = cnn.predict(Zo, verbose=0).ravel()
        occl_drop[name] = float(np.mean(np.abs(p - base)))

    # (b) Input-gradient saliency: mean |dP(DRY)/dchannel| at the centre pixel, averaged over wells
    Zt = tf.convert_to_tensor(Z)
    with tf.GradientTape() as tape:
        tape.watch(Zt)
        pred = cnn(Zt, training=False)
    grads = tape.gradient(pred, Zt).numpy()  # (n, 9, 9, 9)
    centre = grads.shape[1] // 2
    centre_grad = np.abs(grads[:, centre, centre, :]).mean(axis=0)
    patch_grad = np.abs(grads).mean(axis=(0, 1, 2))

    cnn_imp = pd.DataFrame({"channel": CHANNEL_NAMES, "occlusion_mean_abs_pred_change": [occl_drop[c] for c in CHANNEL_NAMES],
                            "input_grad_centre_pixel": centre_grad, "input_grad_whole_patch": patch_grad})
    cnn_imp.to_csv(OUT / "metrics/step21_cnn_channel_importance.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    o = cnn_imp.sort_values("occlusion_mean_abs_pred_change")
    ax[0].barh(o.channel, o.occlusion_mean_abs_pred_change, color="#c44e52")
    ax[0].set_title("CNN occlusion sensitivity\n(mean |change in P(DRY)| when channel zeroed)"); ax[0].set_xlabel("Mean |Δ prediction|")
    g = cnn_imp.sort_values("input_grad_centre_pixel")
    ax[1].barh(g.channel, g.input_grad_centre_pixel, color="#8172b2")
    ax[1].set_title("CNN input-gradient saliency\n(mean |∂P(DRY)/∂channel|, centre pixel)"); ax[1].set_xlabel("Mean |gradient|")
    plt.tight_layout(); plt.savefig(OUT / "figures/step21_cnn_importance.png", dpi=150); plt.close()
    print("\nCNN channel importance:\n", cnn_imp.round(5).to_string())

if __name__ == "__main__":
    main()
