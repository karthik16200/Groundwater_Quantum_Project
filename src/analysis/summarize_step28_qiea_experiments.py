"""Aggregate only complete, predeclared Step 28 seed replicates."""
from __future__ import annotations
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "outputs/metrics"
C = M / "step28_checkpoints"
P = ROOT / "outputs/predictions"
F = ROOT / "outputs/figures"
K = ROOT / "outputs/configs"
COMPLETE_SEEDS = [2027, 31415]
PARTIAL_SEEDS = {27182: [0, 1]}
FOLDS = range(5)


def ci_hierarchical(values, n_boot=10000, seed=2801):
    """Resample seed IDs and folds separately; descriptive with only two seeds."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if x.shape != (len(COMPLETE_SEEDS), 5):
        raise ValueError(f"Expected complete 2x5 paired array, got {x.shape}")
    sims = np.empty(n_boot)
    for i in range(n_boot):
        si = rng.integers(0, x.shape[0], x.shape[0])
        fi = rng.integers(0, x.shape[1], x.shape[1])
        sims[i] = x[np.ix_(si, fi)].mean()
    return float(np.quantile(sims, .025)), float(np.quantile(sims, .975))


def main():
    summary, predictions, traces = [], [], []
    complete_info=[]
    for seed in COMPLETE_SEEDS:
        folds=[]
        for fold in FOLDS:
            p=C/f"seed{seed}_fold{fold}.json"
            if not p.is_file(): raise FileNotFoundError(f"Incomplete predeclared seed {seed}, fold {fold}: {p}")
            d=json.loads(p.read_text(encoding="utf-8"))
            if len(d["summary"]) != 4: raise ValueError(f"Bad checkpoint row count: {p}")
            folds.append(fold); summary.extend(d["summary"]); predictions.extend(d["predictions"]); traces.extend(d["traces"])
        complete_info.append({"seed":seed,"folds_completed":len(folds),"fold_ids":";".join(map(str,folds)),"status":"complete; included"})
    for seed, folds in PARTIAL_SEEDS.items():
        complete_info.append({"seed":seed,"folds_completed":len(folds),"fold_ids":";".join(map(str,folds)),"status":"partial; excluded from final comparison"})

    s=pd.DataFrame(summary).sort_values(["seed","fold","method"])
    pred=pd.DataFrame(predictions).sort_values(["seed","fold","method","sample_id"])
    tr=pd.DataFrame(traces).sort_values(["seed","fold","method","event"])
    s.to_csv(M/"step28_run_summary.csv",index=False)
    pred.to_csv(P/"step28_outer_predictions.csv",index=False)
    tr.to_csv(M/"step28_search_trace.csv",index=False)
    pd.DataFrame(complete_info).to_csv(M/"step28_seed_completion.csv",index=False)

    numeric=["roc_auc","pr_auc_dry","balanced_accuracy","macro_f1","dry_precision","dry_recall",
             "inner_objective_pr_auc","search_unique_config_evaluations","search_cnn_fit_evaluations",
             "search_time_seconds","outer_refit_time_seconds"]
    rows=[]
    for method,g in s.groupby("method",sort=False):
        row={"method":method,"seed_fold_runs":len(g)}
        for col in numeric:
            v=pd.to_numeric(g[col],errors="coerce").dropna().to_numpy(float)
            row[f"{col}_mean"]=float(v.mean()) if len(v) else np.nan
            row[f"{col}_sd"]=float(v.std(ddof=1)) if len(v)>1 else np.nan
        rows.append(row)
    sm=pd.DataFrame(rows)
    sm.to_csv(M/"step28_method_summary.csv",index=False)

    comparisons=[]
    for metric in ["pr_auc_dry","roc_auc","balanced_accuracy","macro_f1","dry_recall"]:
        pivot=s.pivot(index=["seed","fold"],columns="method",values=metric)
        for a,b in [("qiea","random_search"),("qiea","qiea_no_mutation"),("qiea","fixed_cnn"),("random_search","fixed_cnn")]:
            delta=(pivot[a]-pivot[b]).unstack("fold").reindex(index=COMPLETE_SEEDS,columns=list(FOLDS)).to_numpy(float)
            lo,hi=ci_hierarchical(delta,seed=2801+len(comparisons))
            comparisons.append({"metric":metric,"comparison":f"{a} minus {b}","mean_paired_difference":float(delta.mean()),
                                "sd_across_10_seed_fold_pairs":float(delta.ravel().std(ddof=1)),
                                "hierarchical_bootstrap_95ci_low":lo,"hierarchical_bootstrap_95ci_high":hi,
                                "n_seed_fold_pairs":int(np.isfinite(delta).sum()),
                                "interpretation":"exploratory; resamples two optimizer seeds and five shared spatial folds"})
    pd.DataFrame(comparisons).to_csv(M/"step28_paired_comparisons.csv",index=False)

    # Candidate-level convergence trace, using actual unique evaluated configurations.
    conv=[]
    for (seed,fold,method),g in tr.groupby(["seed","fold","method"],sort=False):
        best=-np.inf; valid_fits=0
        for _,r in g.sort_values("event").iterrows():
            best=max(best,float(r["inner_pr_auc_mean"]))
            valid_fits+=int(r["valid_cnn_evaluations"])
            conv.append({"seed":seed,"fold":fold,"method":method,"evaluation":int(r["event"]),
                         "cumulative_best_inner_pr_auc":best,"cumulative_inner_cnn_fits":valid_fits})
    cv=pd.DataFrame(conv)
    cv.to_csv(M/"step28_convergence.csv",index=False)

    # Selected-configuration stability across the ten complete fold-seed selections.
    configs=[]
    for method,g in s[s.method.isin(["random_search","qiea","qiea_no_mutation"])].groupby("method"):
        parsed=[json.loads(x) for x in g.selected_configuration]
        keys=[json.dumps(x,sort_keys=True) for x in parsed]
        modal=max(pd.Series(keys).value_counts()) if keys else 0
        layer_sets=[set(x.get("layers",[])) for x in parsed]
        jacc=[len(a&b)/len(a|b) if a|b else 1.0 for a,b in combinations(layer_sets,2)]
        configs.append({"method":method,"selected_configurations":len(parsed),"unique_exact_configs":len(set(keys)),
                        "modal_exact_config_count":int(modal),"modal_exact_config_fraction":float(modal/len(parsed)),
                        "mean_pairwise_layer_jaccard":float(np.mean(jacc)) if jacc else np.nan})
    pd.DataFrame(configs).to_csv(M/"step28_configuration_stability.csv",index=False)

    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    colors={"qiea":"#285f8f","random_search":"#d17b28","qiea_no_mutation":"#53845a"}
    for method,color in colors.items():
        z=cv[cv.method==method].groupby("evaluation").cumulative_best_inner_pr_auc.agg(["mean","std"]).reset_index()
        x=z.evaluation.to_numpy(float); y=z["mean"].to_numpy(float); sd=z["std"].fillna(0).to_numpy(float)
        ax.plot(x,y,marker="o",label=method.replace("_"," "),color=color)
        ax.fill_between(x,y-sd,y+sd,alpha=.14,color=color)
    ax.set(xlabel="Unique configuration evaluations",ylabel="Best inner DRY PR-AUC so far",title="Step 28 search convergence (mean ± SD)")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(F/"step28_search_convergence.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    order=["fixed_cnn","random_search","qiea","qiea_no_mutation"]
    vals=[s.loc[s.method==m,"pr_auc_dry"].dropna().to_numpy() for m in order]
    ax.boxplot(vals,tick_labels=[m.replace("_","\n") for m in order],showmeans=True)
    ax.set(ylabel="Outer-fold DRY average precision",title="Step 28 held-out performance")
    ax.grid(axis="y",alpha=.25);fig.tight_layout();fig.savefig(F/"step28_outer_pr_auc.png",dpi=180);plt.close(fig)

    (K/"step28_qiea_experiment.json").write_text(json.dumps({
        "step":28,"predeclared_seeds":[2027,31415,27182],"complete_analysis_seeds":COMPLETE_SEEDS,
        "partial_seed":27182,"partial_folds_completed":[0,1],"partial_seed_excluded_from_final_comparison":True,
        "outer_folds":5,"inner_folds":2,"maximum_unique_configurations_per_search":8,
        "qiea_population":4,"qiea_generations":2,"epochs_per_cnn_fit":8,
        "fixed_configuration":{"channels":"all 9 encoded channels","patch":9,"f1":16,"f2":32,"dense":32,"dropout":0.3,"learning_rate":0.001,"batch_size":128},
        "search_space":"Existing Step 17 15-bit layer-mask/patch/filter/dense/dropout/learning-rate space",
        "primary_objective":"Mean DRY average precision across two inner buffered spatial folds",
        "ablation":"Existing QIEA with p_mutate=0; angle-rotation mechanism retained",
        "outer_test_used_for_search":False,"outer_split":"Step 17 five-fold 5 km spatial blocks with 2 km buffer",
        "scaling":"Scaler refit on each inner-training subset, and on full outer-training set for outer refit",
        "ci_method":"Two-way hierarchical bootstrap over the two complete optimizer seeds and five common spatial folds; exploratory",
        "no_quantum_claims":"Classical QIEA; no quantum hardware, speedup or advantage claim"
    },indent=2),encoding="utf-8")
    print(f"Saved {len(s)} method-fold rows, {len(pred)} outer predictions, {len(tr)} search candidates.")
    print(sm[["method","pr_auc_dry_mean","pr_auc_dry_sd","roc_auc_mean","search_time_seconds_mean","search_cnn_fit_evaluations_mean"]].to_string(index=False))


if __name__=="__main__": main()
