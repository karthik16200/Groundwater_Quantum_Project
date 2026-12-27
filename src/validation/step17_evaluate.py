"""Pool out-of-fold predictions -> metrics tables, CIs, per-fold results, figures. No model is re-tuned here."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src/models"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from step17_common import metrics_row, block_bootstrap_ci

OUT = ROOT / "outputs"
MODELS = [("rf", "Random Forest"), ("dnn", "DNN (MLP)"), ("cnn", "CNN (baseline, spatial patches)"),
          ("qi_cnn", "Quantum-inspired CNN (QIEA-optimised)"), ("random_search_cnn", "CNN, budget-matched random search (control)"),
          ("location_only_rf", "DIAGNOSTIC: location-only RF (x,y)"), ("rf_aspect_linear_8ch", "ABLATION: RF, literal 8 channels (aspect linear)"),
          ("rf_without_dist_waterbody", "ABLATION: RF without dist_to_waterbody")]

def main():
    b = pd.read_csv(OUT / "predictions/step17_oof_predictions_baselines.csv")
    q = pd.read_csv(OUT / "predictions/step17_oof_predictions_qi.csv")
    o = b.merge(q[["sample_id", "qi_cnn", "random_search_cnn"]], on="sample_id"); o.to_csv(OUT / "predictions/step17_oof_predictions_all.csv", index=False)
    y = o.y_dry.values; rows, cms, perfold = [], [], []
    for key, name in MODELS:
        p = o[key].values; r = metrics_row(y, p); ci = block_bootstrap_ci(y, p, o.block.values, n=500)
        r.update(model=name, key=key, roc_auc_ci_lo=ci["roc_auc_ci"][0], roc_auc_ci_hi=ci["roc_auc_ci"][1], pr_auc_ci_lo=ci["pr_auc_ci"][0], pr_auc_ci_hi=ci["pr_auc_ci"][1])
        rows.append(r)
        for k in range(5):
            m = o.fold.values == k
            pf = metrics_row(y[m], p[m]); pf.update(model=name, fold=k, n_dry=int(y[m].sum())); perfold.append(pf)
    M = pd.DataFrame(rows); cols = ["model", "roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi", "pr_auc_dry", "pr_auc_ci_lo", "pr_auc_ci_hi", "balanced_accuracy", "macro_f1",
                                    "dry_precision", "dry_recall", "dry_f1", "dry_recall_top5pct", "accuracy", "tn", "fp", "fn", "tp", "threshold", "key"]
    M[cols].to_csv(OUT / "metrics/step17_model_comparison.csv", index=False)
    pd.DataFrame(perfold).to_csv(OUT / "metrics/step17_model_comparison_per_fold.csv", index=False)
    print(M[["model", "roc_auc", "pr_auc_dry", "balanced_accuracy", "macro_f1", "dry_precision", "dry_recall", "dry_recall_top5pct"]].round(3).to_string())
    print("prevalence PR-AUC baseline:", round(y.mean(), 4))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for key, name in MODELS[:5] + MODELS[5:6]:
        f, t, _ = roc_curve(y, o[key]); ax[0].plot(f, t, label=name.split(" (")[0] if "DIAG" not in name else "location-only (diagnostic)", ls="--" if "DIAG" in name else "-")
        pr, rc, _ = precision_recall_curve(y, o[key]); ax[1].plot(rc, pr, ls="--" if "DIAG" in name else "-")
    ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set(xlabel="False positive rate", ylabel="True positive rate (DRY)", title="Pooled out-of-fold ROC (25 DRY)"); ax[0].legend(fontsize=7)
    ax[1].axhline(y.mean(), color="k", ls=":"); ax[1].set(xlabel="Recall (DRY)", ylabel="Precision (DRY)", title=f"Pooled out-of-fold PR (prevalence={y.mean():.4f})")
    plt.tight_layout(); plt.savefig(OUT / "figures/step17_roc_pr_curves.png", dpi=140); plt.close()
    h = pd.read_csv(OUT / "metrics/step17_dnn_training_history.csv")
    plt.figure(figsize=(6, 4))
    for k, g in h.groupby("fold"): plt.plot(g.epoch, g.loss, alpha=.7, label=f"train f{k}"); plt.plot(g.epoch, g.val_loss, "--", alpha=.7, label=f"val f{k}")
    plt.xlabel("epoch"); plt.ylabel("weighted BCE"); plt.title("DNN training curves (5 spatial folds)"); plt.legend(fontsize=6, ncol=2); plt.tight_layout()
    plt.savefig(OUT / "figures/step17_dnn_training_curves.png", dpi=140); plt.close()
    imp = pd.read_csv(OUT / "metrics/step17_rf_feature_importance_by_fold.csv").groupby("feature").agg(impurity_mean=("impurity", "mean"), impurity_sd=("impurity", "std"),
            perm_pr_auc_drop_mean=("permutation_pr_auc_drop", "mean"), perm_sd=("permutation_pr_auc_drop", "std")).sort_values("impurity_mean", ascending=False)
    imp.to_csv(OUT / "metrics/step17_rf_feature_importance.csv"); print(imp.round(4))
    cps = sorted((OUT / "metrics/step17_qi_checkpoints").glob("fold*.json")); 
    if cps:
        fig, ax = plt.subplots(1, 1, figsize=(6, 4)); rows = []
        for c in cps:
            r = json.loads(c.read_text()); ax.plot([h["cumulative_evals"] for h in r["qi_history"]], [h["best_fitness"] for h in r["qi_history"]], "b-", alpha=.5)
            ax.plot([h["cumulative_evals"] for h in r["rs_history"]], [h["best_fitness"] for h in r["rs_history"]], "r-", alpha=.5)
            rows.append(dict(fold=r["fold"], n_evals=r["n_evals"], qiea_inner_pr_auc=r["qi_inner_fitness"], random_inner_pr_auc=r["rs_inner_fitness"],
                             qiea_outer_test_roc=r["qi_test_roc"], random_outer_test_roc=r["rs_test_roc"], qiea_layers="+".join(r["qi_config"]["layers"]),
                             qiea_patch=r["qi_config"]["patch"], qiea_f1=r["qi_config"]["f1"], qiea_f2=r["qi_config"]["f2"], qiea_dense=r["qi_config"]["dense"],
                             qiea_dropout=r["qi_config"]["dropout"], qiea_lr=r["qi_config"]["lr"], rs_patch=r["rs_config"]["patch"], rs_layers="+".join(r["rs_config"]["layers"])))
        ax.plot([], [], "b-", label="QIEA (per fold)"); ax.plot([], [], "r-", label="random search (per fold)")
        ax.set(xlabel="distinct fitness evaluations", ylabel="best inner PR-AUC so far", title="Optimiser convergence (inner CV fitness)"); ax.legend(); plt.tight_layout()
        plt.savefig(OUT / "figures/step17_qiea_vs_random_convergence.png", dpi=140); plt.close()
        pd.DataFrame(rows).to_csv(OUT / "metrics/step17_qiea_selected_configs.csv", index=False)
        print(pd.DataFrame(rows).round(3).to_string())

if __name__ == "__main__":
    main()
