"""Step 21, Part B - Uncertainty. All quantities computed from actual saved results; nothing invented."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/models")); sys.path.insert(0, str(ROOT / "src/validation"))
from step17_common import *
from spatial_cv import load_well_status
import joblib, rasterio
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = ROOT / "outputs"

def main():
    # 1) Spatial-fold variation (already-computed per-fold metrics; report dispersion, not re-derive)
    pf = pd.read_csv(OUT / "metrics/step17_model_comparison_per_fold.csv")
    fold_var = pf.groupby("model").agg(roc_mean=("roc_auc", "mean"), roc_sd=("roc_auc", "std"),
                                       roc_min=("roc_auc", "min"), roc_max=("roc_auc", "max"),
                                       pr_mean=("pr_auc_dry", "mean"), pr_sd=("pr_auc_dry", "std"),
                                       pr_min=("pr_auc_dry", "min"), pr_max=("pr_auc_dry", "max"))
    main4 = ["Random Forest", "DNN (MLP)", "CNN (baseline, spatial patches)", "Quantum-inspired CNN (QIEA-optimised)"]
    fold_var = fold_var.reindex(main4)
    fold_var.to_csv(OUT / "metrics/step21_fold_variation.csv")
    print("Spatial-fold variation (uncertainty source 1):\n", fold_var.round(3).to_string())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (m, r) in enumerate(fold_var.iterrows()):
        ax.errorbar(i, r.pr_mean, yerr=[[r.pr_mean - r.pr_min], [r.pr_max - r.pr_mean]], fmt="o", capsize=5, label=m.split(" (")[0])
    ax.set_xticks(range(len(fold_var))); ax.set_xticklabels([m.split(" (")[0] for m in fold_var.index], rotation=15)
    ax.set_ylabel("PR-AUC (DRY)"); ax.set_title("Uncertainty source 1: across-fold variation in PR-AUC\n(error bars = min-max across 5 spatial folds)")
    plt.tight_layout(); plt.savefig(OUT / "figures/step21_fold_variation.png", dpi=150); plt.close()

    # 2) Model disagreement (OOF predictions already computed)
    o = pd.read_csv(OUT / "predictions/step17_oof_predictions_all.csv")
    models = ["rf", "dnn", "cnn", "qi_cnn"]
    o["pred_sd_across_models"] = o[models].std(axis=1)
    o["pred_mean_across_models"] = o[models].mean(axis=1)
    corr = o[models].corr(method="spearman")
    corr.to_csv(OUT / "metrics/step21_model_prediction_correlation.csv")
    disagree_summary = dict(mean_sd=float(o.pred_sd_across_models.mean()), max_sd=float(o.pred_sd_across_models.max()),
                            n_high_disagreement_sd_gt_0_2=int((o.pred_sd_across_models > 0.2).sum()))
    print("\nModel disagreement (uncertainty source 2):", disagree_summary)
    print("Spearman correlation between models' P(DRY) scores:\n", corr.round(3).to_string())
    o[["sample_id", "y_dry"] + models + ["pred_mean_across_models", "pred_sd_across_models"]].to_csv(
        OUT / "predictions/step21_model_disagreement_per_well.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(o.pred_mean_across_models, o.pred_sd_across_models, s=10, alpha=0.4, c=np.where(o.y_dry == 1, "red", "steelblue"))
    ax.set_xlabel("Mean P(DRY) across RF/DNN/CNN/QI-CNN"); ax.set_ylabel("SD across the 4 models")
    ax.set_title("Uncertainty source 2: model disagreement per well\n(red = actual DRY wells)")
    plt.tight_layout(); plt.savefig(OUT / "figures/step21_model_disagreement.png", dpi=150); plt.close()

    # 3) Multiple-seed variation (DNN ensemble SD map, already computed in the Step 18 uncertainty fix)
    with rasterio.open(OUT / "maps/Anantapur_Groundwater_Potential_Uncertainty.tif") as s:
        sd_map = s.read(1); v = sd_map != s.nodata
    seed_summary = dict(mean=float(sd_map[v].mean()), p50=float(np.percentile(sd_map[v], 50)),
                        p95=float(np.percentile(sd_map[v], 95)), max=float(sd_map[v].max()))
    print("\n3-seed DNN ensemble SD over the district (uncertainty source 3):", seed_summary)

    # RF per-tree prediction SD, computed fresh here (legitimate - RF already has 300 trees, just reading tree outputs)
    w = load_well_status(); P, C, rc = extract_patches(w); Xc = encode_channels(C)
    rf = joblib.load(ROOT / "models/random_forest/rf_potential_step17_final.joblib")
    tree_preds = np.stack([t.predict_proba(Xc)[:, 1] for t in rf.estimators_])
    rf_sd = tree_preds.std(axis=0)
    print("RF per-tree prediction SD at the 6,076 wells: mean=%.4f, p95=%.4f, max=%.4f" % (rf_sd.mean(), np.percentile(rf_sd, 95), rf_sd.max()))
    pd.DataFrame({"sample_id": w.sample_id, "rf_tree_pred_sd": rf_sd}).to_csv(OUT / "metrics/step21_rf_tree_sd.csv", index=False)

    # 4) Data sparsity / extrapolation: distance from every valid pixel to the nearest LABELLED well
    with rasterio.open(STACK) as s:
        prof = s.profile.copy(); valid = np.all(s.read() != NODATA, axis=0)
    rows, cols = np.where(valid)
    xs, ys = rasterio.transform.xy(prof["transform"], rows, cols)
    pix_xy = np.column_stack([xs, ys])
    well_xy = w[["x_utm", "y_utm"]].values
    tree = cKDTree(well_xy)
    dist, _ = tree.query(pix_xy, k=1)
    extrap = np.full(valid.shape, np.nan, "float32"); extrap[rows, cols] = dist
    extrap_summary = dict(median_m=float(np.median(dist)), p90_m=float(np.percentile(dist, 90)),
                          p99_m=float(np.percentile(dist, 99)), max_m=float(dist.max()),
                          pct_pixels_over_5km=float((dist > 5000).mean() * 100))
    print("\nDistance to nearest labelled well (uncertainty source 4, extrapolation):", extrap_summary)

    p2 = prof.copy(); p2.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(OUT / "maps/Anantapur_Extrapolation_Distance_to_Nearest_Well.tif", "w", **p2) as dst:
        dst.write(np.where(valid, extrap, -9999.0).astype("float32"), 1)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    tr = prof["transform"]
    extent = [tr.c / 1000, (tr.c + prof["width"] * tr.a) / 1000, (tr.f + prof["height"] * tr.e) / 1000, tr.f / 1000]
    im = ax.imshow(np.where(valid, extrap, np.nan) / 1000, cmap="inferno", extent=extent)
    plt.colorbar(im, ax=ax, label="Distance to nearest labelled well (km)")
    ax.scatter(well_xy[:, 0] / 1000, well_xy[:, 1] / 1000, s=1, c="cyan", alpha=0.3, label="labelled wells")
    ax.set_title("Uncertainty source 4: extrapolation distance\n(far from any labelled well = less trustworthy prediction)")
    ax.legend(loc="lower left", fontsize=8); ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
    plt.tight_layout(); plt.savefig(OUT / "figures/step21_extrapolation_distance.png", dpi=150); plt.close()

    summary = dict(fold_variation=json.loads(fold_var.to_json(orient="index")), model_disagreement=disagree_summary,
                   dnn_3seed_ensemble_sd=seed_summary, rf_tree_sd=dict(mean=float(rf_sd.mean()), p95=float(np.percentile(rf_sd, 95)), max=float(rf_sd.max())),
                   extrapolation_distance_to_labelled_well=extrap_summary)
    (OUT / "metrics/step21_uncertainty_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\nSaved outputs/metrics/step21_uncertainty_summary.json")

if __name__ == "__main__":
    main()
