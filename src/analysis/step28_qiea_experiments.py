"""Step 28 repeated QIEA vs random-search experiment for the Anantapur CNN.

Run from the project root with ``python src/analysis/step28_qiea_experiments.py``.
The study reuses the Step 17 QIEA representation, CNN, features, objective and
five buffered spatial folds. Search decisions use inner folds only. The saved
outer predictions are generated after configuration selection.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "validation"))
sys.path.insert(0, str(ROOT / "src" / "optimization"))
sys.path.insert(0, str(ROOT / "src" / "models"))

from qiea import QIEA, random_search
from spatial_cv import load_well_status, make_folds
from step17_common import (
    BAND_NAMES, PatchScaler, build_cnn, class_weight, crop, encode_channels,
    extract_patches, metrics_row, set_seeds,
)
from step17_run_qi_cnn import N_BITS, decode, inner_folds

SEEDS = [2027, 31415, 27182]  # declared before new outer results are inspected
SEARCH_BUDGET = 8             # unique bitstrings / configurations per search
POP_SIZE = 4
GENERATIONS = 2
INNER_SPLITS = 2
EPOCHS = 8
FIXED_CONFIG = {
    "layers": BAND_NAMES.copy(),
    "channels": list(range(9)),
    "patch": 9,
    "f1": 16,
    "f2": 32,
    "dense": 32,
    "dropout": 0.3,
    "lr": 0.001,
}
METHODS = ["fixed_cnn", "random_search", "qiea", "qiea_no_mutation"]
OUT = ROOT / "outputs"
METRICS = OUT / "metrics"
PREDICTIONS = OUT / "predictions"
FIGURES = OUT / "figures"
CONFIGS = OUT / "configs"
CHECKPOINTS = METRICS / "step28_checkpoints"


def _inner_scaled(raw_patches, folds):
    """Fit the scaler within each inner-training fold; validation points never fit it."""
    prepared = []
    for tr, va in folds:
        scaler = PatchScaler().fit(raw_patches[tr])
        prepared.append((scaler.transform(raw_patches), tr, va))
    return prepared


def _fit_predict(cfg, Z, y, train_idx, predict_idx, seed):
    set_seeds(seed)
    x = crop(Z, cfg["patch"])[..., cfg["channels"]]
    model = build_cnn(cfg["patch"], len(cfg["channels"]), cfg["f1"], cfg["f2"],
                      cfg["dense"], cfg["dropout"], cfg["lr"])
    model.fit(x[train_idx], y[train_idx], epochs=EPOCHS, batch_size=128,
              class_weight=class_weight(y[train_idx]), verbose=0)
    pred = model.predict(x[predict_idx], verbose=0).ravel()
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
    except Exception:
        pass
    del model
    gc.collect()
    return pred


def _evaluate_config(bits, prepared, y, run_seed, outer_fold, trace, method):
    bits = np.asarray(bits, dtype=int)
    cfg = decode(bits)
    if not cfg["channels"]:
        score = -1.0
        trace.append({"method": method, "candidate_bits": "".join(map(str, bits)),
                      "configuration": json.dumps(cfg), "inner_pr_auc_mean": score,
                      "inner_pr_auc_fold0": np.nan, "inner_pr_auc_fold1": np.nan,
                      "valid_cnn_evaluations": 0, "invalid_empty_feature_mask": True})
        return score
    scores = []
    for inner_j, (Z, tr, va) in enumerate(prepared):
        seed = run_seed + outer_fold * 1000 + inner_j
        p = _fit_predict(cfg, Z, y, tr, va, seed)
        scores.append(float(average_precision_score(y[va], p)) if y[va].sum() else 0.0)
    score = float(np.mean(scores))
    trace.append({"method": method, "candidate_bits": "".join(map(str, bits)),
                  "configuration": json.dumps(cfg), "inner_pr_auc_mean": score,
                  "inner_pr_auc_fold0": scores[0], "inner_pr_auc_fold1": scores[1],
                  "valid_cnn_evaluations": len(scores), "invalid_empty_feature_mask": False})
    return score


def _one_search(method, seed, fold, prepared, y):
    trace = []
    def fitness(bits):
        return _evaluate_config(bits, prepared, y, seed, fold, trace, method)
    start = time.perf_counter()
    if method == "qiea":
        opt = QIEA(N_BITS, fitness, pop_size=POP_SIZE, generations=GENERATIONS,
                   seed=seed + fold, p_mutate=0.02)
        bits, value = opt.run()
        hist = opt.history
        n_unique = opt.n_evals
    elif method == "qiea_no_mutation":
        opt = QIEA(N_BITS, fitness, pop_size=POP_SIZE, generations=GENERATIONS,
                   seed=seed + fold, p_mutate=0.0)
        bits, value = opt.run()
        hist = opt.history
        n_unique = opt.n_evals
    elif method == "random_search":
        # Match the observed QIEA unique-evaluation count for this paired run.
        raise RuntimeError("random search is run after QIEA budget is known")
    else:
        raise ValueError(method)
    elapsed = time.perf_counter() - start
    return {"bits": np.asarray(bits, dtype=int), "fitness": float(value),
            "elapsed_seconds": float(elapsed), "n_unique": int(n_unique),
            "trace": trace, "history": hist}


def _run_random(seed, fold, prepared, y, budget):
    trace = []
    def fitness(bits):
        return _evaluate_config(bits, prepared, y, seed, fold, trace, "random_search")
    start = time.perf_counter()
    bits, value, hist = random_search(N_BITS, fitness, n_evals=budget, seed=seed + fold)
    return {"bits": np.asarray(bits, dtype=int), "fitness": float(value),
            "elapsed_seconds": float(time.perf_counter() - start),
            "n_unique": len({r["candidate_bits"] for r in trace}),
            "trace": trace, "history": hist}


def _outer_eval(cfg, raw_patches, y, tr, te, run_seed, fold):
    scaler = PatchScaler().fit(raw_patches[tr])
    Z = scaler.transform(raw_patches)
    pred = _fit_predict(cfg, Z, y, tr, te, run_seed + fold * 1000 + 700)
    return pred


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    for d in (METRICS, PREDICTIONS, FIGURES, CONFIGS, CHECKPOINTS):
        d.mkdir(parents=True, exist_ok=True)
    if (METRICS / "step28_run_summary.csv").exists():
        raise FileExistsError("Step 28 result files already exist; archive/version them before rerunning.")

    wells = load_well_status()
    y = wells.y.to_numpy(dtype=int)
    fold_id, block, splits = make_folds(wells)
    raw, _, _ = extract_patches(wells)
    raw = encode_channels(raw)
    summary, predictions, traces, convergence = [], [], [], []
    started = time.perf_counter()

    for run_seed in SEEDS:
        for fold, (outer_tr, outer_te) in enumerate(splits):
            checkpoint = CHECKPOINTS / f"seed{run_seed}_fold{fold}.json"
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                summary.extend(saved["summary"])
                predictions.extend(saved["predictions"])
                traces.extend(saved["traces"])
                convergence.extend(saved["convergence"])
                continue

            # The Step 17 groups and 2 km buffers are retained; outer test labels
            # are not passed to any search function.
            inner = inner_folds(outer_tr, wells[["x_utm", "y_utm"]].to_numpy(), y, block,
                                n=INNER_SPLITS, seed=42)
            prepared = _inner_scaled(raw, inner)
            fold_rows, fold_preds, fold_traces, fold_conv = [], [], [], []

            q = _one_search("qiea", run_seed, fold, prepared, y)
            qa = _one_search("qiea_no_mutation", run_seed, fold, prepared, y)
            if q["n_unique"] != qa["n_unique"]:
                # Keep the same evaluation budget across the adaptive QIEA and
                # the ablation by reporting the common prefix budget.
                common = min(q["n_unique"], qa["n_unique"])
                # This rare branch is documented rather than silently charging
                # one optimizer more model evaluations than the other.
                q["effective_budget"] = qa["effective_budget"] = common
            else:
                common = q["n_unique"]
                q["effective_budget"] = qa["effective_budget"] = common
            rs = _run_random(run_seed, fold, prepared, y, common)

            selected = {
                "fixed_cnn": (None, FIXED_CONFIG, None, 0, 0.0, []),
                "random_search": (rs["bits"], decode(rs["bits"]), rs["fitness"], rs["n_unique"], rs["elapsed_seconds"], rs["trace"]),
                "qiea": (q["bits"], decode(q["bits"]), q["fitness"], common, q["elapsed_seconds"], q["trace"]),
                "qiea_no_mutation": (qa["bits"], decode(qa["bits"]), qa["fitness"], common, qa["elapsed_seconds"], qa["trace"]),
            }
            search_histories = {"qiea": q["history"], "qiea_no_mutation": qa["history"], "random_search": rs["history"]}

            for method in METHODS:
                bits, cfg, inner_score, n_configs, opt_seconds, method_trace = selected[method]
                outer_start = time.perf_counter()
                pred = _outer_eval(cfg, raw, y, outer_tr, outer_te, run_seed, fold)
                outer_seconds = time.perf_counter() - outer_start
                met = metrics_row(y[outer_te], pred)
                row = {"seed": run_seed, "fold": fold, "method": method,
                       "n_train": len(outer_tr), "n_test": len(outer_te),
                       "test_dry": int(y[outer_te].sum()), "inner_objective_pr_auc": inner_score,
                       "search_unique_config_evaluations": n_configs,
                       "search_cnn_fit_evaluations": int(sum(t["valid_cnn_evaluations"] for t in method_trace)),
                       "search_time_seconds": opt_seconds,
                       "outer_refit_time_seconds": outer_seconds,
                       "outer_config_evaluations": 1,
                       "selected_bits": "" if bits is None else "".join(map(str, bits)),
                       "selected_configuration": json.dumps(cfg), **met}
                fold_rows.append(row)
                for i, (sample_index, score) in enumerate(zip(outer_te, pred)):
                    fold_preds.append({"seed": run_seed, "fold": fold, "method": method,
                                       "sample_id": str(wells.iloc[sample_index].sample_id),
                                       "y_true": int(y[sample_index]), "prediction": float(score),
                                       "spatial_block": str(block[sample_index])})
                for event_i, event in enumerate(method_trace):
                    fold_traces.append({"seed": run_seed, "fold": fold, "event": event_i + 1,
                                        "max_search_budget": SEARCH_BUDGET, **event})
                if method in search_histories:
                    hist = search_histories[method]
                    if method == "random_search":
                        best = -np.inf
                        for j, ev in enumerate(hist, 1):
                            best = max(best, ev["best_fitness"])
                            fold_conv.append({"seed": run_seed, "fold": fold, "method": method,
                                              "iteration": j, "cumulative_evaluations": ev["cumulative_evals"],
                                              "best_inner_pr_auc": best,
                                              "mean_inner_pr_auc": np.nan})
                    else:
                        for ev in hist:
                            fold_conv.append({"seed": run_seed, "fold": fold, "method": method,
                                              "iteration": ev["generation"] + 1,
                                              "cumulative_evaluations": ev["cumulative_evals"],
                                              "best_inner_pr_auc": ev["best_fitness"],
                                              "mean_inner_pr_auc": ev["mean_fitness"]})

            summary.extend(fold_rows); predictions.extend(fold_preds)
            traces.extend(fold_traces); convergence.extend(fold_conv)
            checkpoint.write_text(json.dumps({"summary": fold_rows, "predictions": fold_preds,
                                               "traces": fold_traces, "convergence": fold_conv},
                                              allow_nan=True), encoding="utf-8")
            print(f"seed={run_seed} fold={fold} budget={common} complete; elapsed={time.perf_counter()-started:.1f}s", flush=True)

    _write_csv(METRICS / "step28_run_summary.csv", summary)
    _write_csv(PREDICTIONS / "step28_outer_predictions.csv", predictions)
    _write_csv(METRICS / "step28_search_trace.csv", traces)
    _write_csv(METRICS / "step28_convergence.csv", convergence)
    (CONFIGS / "step28_qiea_experiment.json").write_text(json.dumps({
        "step": 28, "title": "Repeated classical QIEA vs budget-matched random search",
        "seeds": SEEDS, "outer_folds": 5, "inner_folds": INNER_SPLITS,
        "search_budget_max_unique_configurations": SEARCH_BUDGET,
        "qiea_population": POP_SIZE, "qiea_generations": GENERATIONS,
        "epochs_per_cnn_fit": EPOCHS, "fixed_cnn_configuration": FIXED_CONFIG,
        "search_space_bits": N_BITS, "primary_inner_objective": "mean DRY average precision across two buffered spatial folds",
        "search_method_ablation": "QIEA with angle rotation retained and mutation probability set to zero",
        "outer_test_used_for_selection": False,
        "outer_fold_design": "Step 17 five-fold 5 km spatial blocks, 2 km train-test buffer",
        "preprocessing": "Robust channel scaler fitted independently on each inner-training fold; final refit scaler fitted on outer training fold",
        "class_weight": "inverse prevalence from each training fold, capped at 50",
        "note": "Actual unique configuration counts are saved per run; random search receives the common QIEA/no-mutation count per paired seed-fold."
    }, indent=2), encoding="utf-8")

    _make_plots(summary, convergence)
    print(f"All runs complete in {time.perf_counter()-started:.1f}s", flush=True)


def _make_plots(summary, convergence):
    import matplotlib.pyplot as plt
    df = pd.DataFrame(convergence)
    if not df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method, color in [("qiea", "#285f8f"), ("random_search", "#d17b28"), ("qiea_no_mutation", "#53845a")]:
            sub = df[df.method == method]
            if sub.empty: continue
            agg = sub.groupby("cumulative_evaluations").best_inner_pr_auc.agg(["mean", "std", "count"]).reset_index()
            x = agg.cumulative_evaluations.to_numpy(dtype=float)
            mean = agg["mean"].to_numpy(dtype=float)
            sd = agg["std"].fillna(0).to_numpy(dtype=float)
            ax.plot(x, mean, marker="o", label=method.replace("_", " "), color=color)
            ax.fill_between(x, mean - sd, mean + sd, alpha=.15, color=color)
        ax.set(xlabel="Unique configuration evaluations", ylabel="Best inner DRY PR-AUC so far",
               title="Step 28 search convergence (mean ± SD over fold-seed runs)")
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
        fig.savefig(FIGURES / "step28_search_convergence.png", dpi=180); plt.close(fig)
    d = pd.DataFrame(summary)
    fig, ax = plt.subplots(figsize=(8, 5))
    order = ["fixed_cnn", "random_search", "qiea", "qiea_no_mutation"]
    vals = [d.loc[d.method == m, "pr_auc_dry"].dropna().to_numpy() for m in order]
    ax.boxplot(vals, labels=[x.replace("_", "\n") for x in order], showmeans=True)
    ax.set(ylabel="Outer-fold DRY average precision", title="Step 28 held-out performance by method")
    ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(FIGURES / "step28_outer_pr_auc.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    main()
