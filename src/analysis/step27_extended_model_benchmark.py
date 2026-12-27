"""Step 27: leakage-aware extended spatial benchmark for groundwater potential.

Reuses the verified Step 17 out-of-fold classification predictions and adds a
histogram gradient-boosting baseline under the same buffered spatial folds.
For the separate CGWB depth task, it adds a nested, spatially tuned
HistGradientBoostingRegressor on the Step 26 November target. Existing
Step 17/26 artifacts are read-only; all Step 27 outputs are versioned.

Run from the project root:
    python src/analysis/step27_extended_model_benchmark.py
"""
from __future__ import annotations

import hashlib
import itertools
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
    precision_recall_fscore_support, r2_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "validation"))
sys.path.insert(0, str(ROOT / "src" / "analysis"))

from spatial_cv import load_well_status, make_folds, audit as audit_classification_folds  # noqa: E402
from step26_groundwater_target_analysis import (  # noqa: E402
    FEATURES as DEPTH_FEATURES,
    load_data as load_depth_data,
    station_targets,
    build_spatial_folds as build_depth_blocks,
    BLOCK_M as DEPTH_BLOCK_M,
)

OUT_METRICS = ROOT / "outputs" / "metrics"
OUT_PRED = ROOT / "outputs" / "predictions"
OUT_CONFIG = ROOT / "outputs" / "configs"
OUT_LOGS = ROOT / "outputs" / "logs"
SEED = 42
N_FOLDS = 5
N_BOOT = 500
CLASS_THR = 0.5

CLASS_GRID = [
    {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": leaf,
     "min_samples_leaf": leaf_min, "l2_regularization": l2}
    for leaf, leaf_min, l2 in itertools.product([7, 15], [5, 10], [0.0, 1.0])
]
REG_GRID = [
    {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": leaf,
     "min_samples_leaf": leaf_min, "l2_regularization": l2}
    for leaf, leaf_min, l2 in itertools.product([5, 10], [5, 10], [1.0])
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def ensure_output_dirs() -> None:
    for path in (OUT_METRICS, OUT_PRED, OUT_CONFIG, OUT_LOGS):
        path.mkdir(parents=True, exist_ok=True)


def positive_weights(y: np.ndarray) -> np.ndarray:
    n_pos = max(int(np.sum(y == 1)), 1)
    n_neg = int(np.sum(y == 0))
    weight = min(n_neg / n_pos, 50.0)
    return np.where(y == 1, weight, 1.0).astype(float)


def classification_inner_folds(idx: np.ndarray, xy: np.ndarray, y: np.ndarray,
                                block: np.ndarray, n_splits: int = 2):
    """Match Step 17 QI-CNN inner folds: grouped blocks plus its 2 km buffer."""
    sg = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    tree = cKDTree(xy[idx])
    splits = []
    for inner_train, inner_val in sg.split(idx, y[idx], groups=block[idx]):
        near = set(np.concatenate(tree.query_ball_point(xy[idx[inner_val]], r=2000)))
        train = idx[[i for i in inner_train if i not in near]]
        val = idx[inner_val]
        splits.append((train, val))
    return splits


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = CLASS_THR) -> dict:
    hard = (p >= threshold).astype(int)
    cm = confusion_matrix(y, hard, labels=[0, 1])
    per_p, per_r, per_f, per_n = precision_recall_fscore_support(
        y, hard, labels=[0, 1], zero_division=0
    )
    return {
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "pr_auc_dry": float(average_precision_score(y, p)) if np.sum(y == 1) else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, hard)),
        "macro_f1": float(f1_score(y, hard, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, hard)),
        "threshold": float(threshold),
        "precision_perennial": float(per_p[0]), "recall_perennial": float(per_r[0]),
        "f1_perennial": float(per_f[0]), "support_perennial": int(per_n[0]),
        "precision_dry": float(per_p[1]), "recall_dry": float(per_r[1]),
        "f1_dry": float(per_f[1]), "support_dry": int(per_n[1]),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
    }


def bootstrap_classification_ci(y: np.ndarray, p: np.ndarray, block: np.ndarray,
                                n_boot: int = N_BOOT) -> dict:
    rng = np.random.RandomState(SEED)
    unique = np.unique(block)
    by_block = {b: np.flatnonzero(block == b) for b in unique}
    aucs, aps = [], []
    for _ in range(n_boot):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([by_block[b] for b in chosen])
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
        aps.append(average_precision_score(y[idx], p[idx]))

    def ci(values):
        if not values:
            return (np.nan, np.nan)
        return tuple(float(x) for x in np.percentile(values, [2.5, 97.5]))
    return {"roc_auc_ci_low": ci(aucs)[0], "roc_auc_ci_high": ci(aucs)[1],
            "pr_auc_ci_low": ci(aps)[0], "pr_auc_ci_high": ci(aps)[1],
            "bootstrap_valid_replicates": len(aucs)}


def evaluate_classification_predictions(pred: pd.DataFrame, model_cols: dict[str, str],
                                        block: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = pred.y_true.to_numpy(dtype=int)
    pooled_rows, fold_rows, cm_rows = [], [], []
    for model_name, col in model_cols.items():
        p = pred[col].to_numpy(dtype=float)
        pooled = classification_metrics(y, p)
        pooled.update(bootstrap_classification_ci(y, p, block))
        fold_stats = []
        for fold in sorted(pred.fold.unique()):
            m = pred.fold.to_numpy() == fold
            row = classification_metrics(y[m], p[m])
            row.update(model=model_name, fold=int(fold), n_test=int(m.sum()),
                       n_blocks=int(pred.loc[m, "block"].nunique()))
            fold_rows.append(row)
            cm_rows.append({"task": "classification", "model": model_name,
                            "fold": int(fold), "tn": row["tn"], "fp": row["fp"],
                            "fn": row["fn"], "tp": row["tp"],
                            "n_perennial": row["support_perennial"], "n_dry": row["support_dry"]})
            fold_stats.append(row)
        cm_rows.append({"task": "classification", "model": model_name,
                        "fold": "pooled_oof", "tn": pooled["tn"], "fp": pooled["fp"],
                        "fn": pooled["fn"], "tp": pooled["tp"],
                        "n_perennial": pooled["support_perennial"], "n_dry": pooled["support_dry"]})
        for metric in ["roc_auc", "pr_auc_dry", "balanced_accuracy", "macro_f1",
                       "precision_perennial", "recall_perennial", "precision_dry", "recall_dry"]:
            values = [r[metric] for r in fold_stats if np.isfinite(r[metric])]
            pooled[f"{metric}_fold_mean"] = float(np.mean(values)) if values else np.nan
            pooled[f"{metric}_fold_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
        pooled.update(task="classification", model=model_name, target="SOI_well_status_proxy",
                      n_observations=int(len(y)), n_perennial=int(np.sum(y == 0)), n_dry=int(np.sum(y == 1)),
                      cv_design="5-fold 5-km spatial blocks; 2-km train-test buffer; Step 17 OOF",
                      prediction_threshold=CLASS_THR)
        pooled_rows.append(pooled)
    return pd.DataFrame(pooled_rows), pd.DataFrame(fold_rows), pd.DataFrame(cm_rows)


def run_classification_hgb(w: pd.DataFrame, fold: np.ndarray, block: np.ndarray,
                           splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    features = ["elevation_m", "slope_deg", "profile_curvature", "twi",
                "drainage_density_km_per_km2", "dist_to_drainage_m",
                "dist_to_waterbody_m", "aspect_sin", "aspect_cos"]
    X = w[features].to_numpy(dtype=float)
    y = w.y.to_numpy(dtype=int)
    xy = w[["x_utm", "y_utm"]].to_numpy(dtype=float)
    p_oof = np.full(len(w), np.nan)
    tuning_rows, config_by_fold = [], {}
    for outer_fold, (outer_train, outer_test) in enumerate(splits):
        inner = classification_inner_folds(outer_train, xy, y, block, n_splits=2)
        usable = [(tr, va) for tr, va in inner if len(tr) and len(va) and np.sum(y[tr] == 1) > 0]
        if not usable:
            raise RuntimeError(f"No usable inner training fold for classification outer fold {outer_fold}")
        scored = []
        for cfg_id, cfg in enumerate(CLASS_GRID):
            fold_scores = []
            for inner_id, (itr, iva) in enumerate(usable):
                model = HistGradientBoostingClassifier(**cfg, random_state=SEED + outer_fold)
                model.fit(X[itr], y[itr], sample_weight=positive_weights(y[itr]))
                p = model.predict_proba(X[iva])[:, 1]
                ap = float(average_precision_score(y[iva], p)) if np.sum(y[iva] == 1) else 0.0
                fold_scores.append(ap)
                tuning_rows.append({"outer_fold": outer_fold, "config_id": cfg_id,
                                    "inner_fold": inner_id, "n_inner_train": len(itr),
                                    "n_inner_validation": len(iva), "inner_train_dry": int(y[itr].sum()),
                                    "inner_validation_dry": int(y[iva].sum()),
                                    "average_precision_dry": ap, **cfg})
            scored.append((float(np.mean(fold_scores)), cfg_id, cfg))
        best_score, best_id, best_cfg = max(scored, key=lambda item: (item[0], -item[1]))
        final = HistGradientBoostingClassifier(**best_cfg, random_state=SEED + outer_fold)
        final.fit(X[outer_train], y[outer_train], sample_weight=positive_weights(y[outer_train]))
        p_oof[outer_test] = final.predict_proba(X[outer_test])[:, 1]
        config_by_fold[str(outer_fold)] = {"config_id": best_id, **best_cfg,
                                           "inner_mean_average_precision_dry": best_score,
                                           "outer_train_n": int(len(outer_train)),
                                           "outer_train_dry": int(y[outer_train].sum()),
                                           "outer_test_n": int(len(outer_test)),
                                           "outer_test_dry": int(y[outer_test].sum())}
        print(f"classification HGB outer fold {outer_fold + 1}/5 complete", flush=True)
    if not np.isfinite(p_oof).all():
        raise RuntimeError("Some classification samples lack an HGB outer-fold prediction")
    hgb = pd.DataFrame({"sample_id": w.sample_id.astype(str), "fold": fold,
                        "block": block.astype(str), "y_true": y,
                        "hist_gradient_boosting": p_oof})
    return hgb, pd.DataFrame(tuning_rows), config_by_fold


def regression_inner_splits(train: np.ndarray, blocks: np.ndarray, n_splits: int = 3):
    n_groups = len(np.unique(blocks[train]))
    if n_groups < n_splits:
        raise ValueError(f"Need at least {n_splits} spatial blocks in inner training; found {n_groups}")
    splitter = GroupKFold(n_splits=n_splits)
    return [(train[a], train[b]) for a, b in splitter.split(train, groups=blocks[train])]


def run_depth_hgb() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    observations, features = load_depth_data()
    targets, _ = station_targets(observations, features)
    target_name = "T_C_postmonsoon_Nov_mean_1998_2016"
    target = targets[["WLCODE", target_name]].dropna().reset_index(drop=True)
    by_station = features.set_index("WLCODE").loc[target.WLCODE].reset_index()
    blocks_all, xy_all = build_depth_blocks(by_station, np.arange(len(by_station)), SEED)
    blocks = np.asarray(blocks_all, dtype=object)
    y = target[target_name].to_numpy(dtype=float)
    X = by_station[DEPTH_FEATURES].to_numpy(dtype=float)
    predictions, tuning_rows, repeat_rows = [], [], []
    selected = {}
    repeat_folds = []
    for repeat in range(5):
        unique = np.unique(blocks)
        rng = np.random.RandomState(SEED + repeat)
        rng.shuffle(unique)
        assignment = {b: i % N_FOLDS for i, b in enumerate(unique)}
        fold_ids = np.asarray([assignment[b] for b in blocks])
        repeat_folds.append(fold_ids)
        oof = np.full(len(y), np.nan)
        base = np.full(len(y), np.nan)
        for outer_fold in range(N_FOLDS):
            train = np.flatnonzero(fold_ids != outer_fold)
            test = np.flatnonzero(fold_ids == outer_fold)
            inner = regression_inner_splits(train, blocks, n_splits=2)
            scored = []
            for cfg_id, cfg in enumerate(REG_GRID):
                fold_mae = []
                for inner_id, (itr, iva) in enumerate(inner):
                    model = HistGradientBoostingRegressor(**cfg, random_state=SEED + repeat)
                    model.fit(X[itr], y[itr])
                    pred = model.predict(X[iva])
                    mae = float(mean_absolute_error(y[iva], pred))
                    fold_mae.append(mae)
                    tuning_rows.append({"repeat": repeat, "outer_fold": outer_fold,
                                        "config_id": cfg_id, "inner_fold": inner_id,
                                        "n_inner_train": len(itr), "n_inner_validation": len(iva),
                                        "inner_mae_m": mae, **cfg})
                scored.append((float(np.mean(fold_mae)), cfg_id, cfg))
            best_mae, best_id, best_cfg = min(scored, key=lambda item: (item[0], item[1]))
            model = HistGradientBoostingRegressor(**best_cfg, random_state=SEED + repeat)
            model.fit(X[train], y[train])
            oof[test] = model.predict(X[test])
            base[test] = float(np.mean(y[train]))
            selected[f"repeat_{repeat}_fold_{outer_fold}"] = {
                "config_id": best_id, **best_cfg, "inner_mean_mae_m": best_mae,
                "train_n": int(len(train)), "test_n": int(len(test)),
                "train_blocks": int(np.unique(blocks[train]).size),
                "test_blocks": int(np.unique(blocks[test]).size),
            }
            print(f"depth HGB repeat {repeat + 1}/5 fold {outer_fold + 1}/5 complete", flush=True)
        if not np.isfinite(oof).all() or not np.isfinite(base).all():
            raise RuntimeError(f"Incomplete depth OOF predictions for repeat {repeat}")
        skill = 1.0 - np.square(y - oof).sum() / np.square(y - base).sum()
        repeat_rows.append({"task": "depth_regression", "model": "HistGradientBoostingRegressor",
                            "target": target_name, "repeat": repeat, "n_stations": len(y),
                            "r2": float(r2_score(y, oof)), "mae_m": float(mean_absolute_error(y, oof)),
                            "rmse_m": float(mean_squared_error(y, oof) ** 0.5),
                            "skill_vs_train_mean": float(skill)})
        for i, station in enumerate(target.WLCODE.astype(str)):
            predictions.append({"repeat": repeat, "fold": int(fold_ids[i]), "WLCODE": station,
                                "spatial_block": str(blocks[i]), "observed_m_bgl": float(y[i]),
                                "predicted_m_bgl": float(oof[i]), "train_mean_baseline_m_bgl": float(base[i])})
    pred_df = pd.DataFrame(predictions)
    tune_df = pd.DataFrame(tuning_rows)
    repeat_df = pd.DataFrame(repeat_rows)
    return pred_df, tune_df, repeat_df, {
        "target": target_name, "n_stations": int(len(target)),
        "n_spatial_blocks": int(np.unique(blocks).size), "outer_repeats": 5,
        "outer_folds": 5, "block_width_m": int(DEPTH_BLOCK_M),
        "features": DEPTH_FEATURES, "selected_configs": selected,
    }


def summary_depth_rows(step26: pd.DataFrame, hgb_repeats: pd.DataFrame) -> pd.DataFrame:
    target = "T_C_postmonsoon_Nov_mean_1998_2016"
    base = step26.loc[step26.target == target].copy()
    if set(base.model) != {"train_mean_baseline", "random_forest", "ridge", "location_only_rf"}:
        raise ValueError("Step 26 regression baseline rows are incomplete or changed")
    rows = []
    mapping = {"train_mean_baseline": "Training-mean baseline",
               "random_forest": "Random Forest (Step 26)", "ridge": "Ridge (Step 26)",
               "location_only_rf": "Location-only RF diagnostic (Step 26)"}
    for r in base.itertuples(index=False):
        rows.append({"task": "depth_regression", "model": mapping[r.model], "target": target,
                     "n_observations": int(r.n_stations), "n_stations": int(r.n_stations),
                     "n_spatial_blocks": int(r.n_spatial_blocks), "cv_repeats": int(r.cv_repeats),
                     "cv_r2_mean": float(r.pooled_r2_mean), "cv_r2_sd": float(r.pooled_r2_sd),
                     "mae_m": float(r.mae_m), "rmse_m": float(r.rmse_m),
                     "skill_vs_train_mean": float(r.skill_vs_train_mean),
                     "cv_design": "Step 26: 5 repeats x 5 folds; 20-km spatial blocks; station-level T_C"})
    rows.append({"task": "depth_regression", "model": "HistGradientBoostingRegressor",
                 "target": target, "n_observations": int(hgb_repeats.n_stations.iloc[0]),
                 "n_stations": int(hgb_repeats.n_stations.iloc[0]), "n_spatial_blocks": int(base.n_spatial_blocks.iloc[0]),
                 "cv_repeats": int(hgb_repeats.repeat.nunique()),
                 "cv_r2_mean": float(hgb_repeats.r2.mean()), "cv_r2_sd": float(hgb_repeats.r2.std(ddof=1)),
                 "mae_m": float(hgb_repeats.mae_m.mean()), "rmse_m": float(hgb_repeats.rmse_m.mean()),
                 "skill_vs_train_mean": float(hgb_repeats.skill_vs_train_mean.mean()),
                 "cv_design": "Step 27 nested tuning: same Step 26 five repeats x five 20-km spatial folds"})
    return pd.DataFrame(rows)


def main() -> None:
    ensure_output_dirs()
    status_path = ROOT / "data" / "processed" / "final_groundwater_features_v2.csv"
    depth_features_path = ROOT / "data" / "processed" / "groundwater_depth_regression_dataset.csv"
    stack_path = ROOT / "gis" / "derived" / "Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif"
    baseline_path = OUT_PRED / "step17_oof_predictions_baselines.csv"
    qi_path = OUT_PRED / "step17_oof_predictions_qi.csv"
    class_result_path = OUT_METRICS / "step27_extended_model_comparison.csv"
    inputs = [status_path, depth_features_path, stack_path, baseline_path, qi_path,
              OUT_METRICS / "step26_station_target_spatial_cv_metrics.csv",
              OUT_METRICS / "step17_qiea_selected_configs.csv"]
    inputs.extend((OUT_METRICS / "step17_qi_checkpoints" / f"fold{k}.json") for k in range(N_FOLDS))

    w = load_well_status()
    fold, block, splits = make_folds(w)
    fold_audit = audit_classification_folds(w, fold, block, splits)
    if int(w.y.sum()) != 25 or len(w) != 6076:
        raise ValueError(f"Unexpected current target: {len(w)} rows, {int(w.y.sum())} DRY")
    if fold_audit.test_dry.sum() != int(w.y.sum()):
        raise ValueError("Spatial test folds do not contain each DRY sample exactly once")

    # Verify that saved Step 17 predictions belong to precisely this current target/fold scheme.
    saved_base = pd.read_csv(baseline_path, dtype={"sample_id": "string"})
    saved_qi = pd.read_csv(qi_path, dtype={"sample_id": "string"})
    base = saved_base.merge(saved_qi, on=["sample_id", "fold"], how="outer", validate="one_to_one")
    if len(base) != len(w) or base.sample_id.duplicated().any():
        raise ValueError("Step 17 OOF predictions do not cover the current well-status samples exactly once")
    expected = pd.DataFrame({"sample_id": w.sample_id.astype(str), "fold_expected": fold,
                             "block_expected": block.astype(str), "y_expected": w.y.to_numpy(dtype=int)})
    verified = expected.merge(base, on="sample_id", how="left", validate="one_to_one")
    if verified.fold.isna().any() or not np.array_equal(verified.fold.to_numpy(dtype=int), verified.fold_expected.to_numpy()):
        raise ValueError("Saved Step 17 prediction fold IDs differ from the regenerated Step 17 folds")
    if not np.array_equal(verified.y_dry.to_numpy(dtype=int), verified.y_expected.to_numpy(dtype=int)):
        raise ValueError("Saved Step 17 labels differ from the current target")
    if not np.array_equal(verified.block.astype(str).to_numpy(), verified.block_expected.astype(str).to_numpy()):
        raise ValueError("Saved Step 17 spatial block IDs differ from regenerated blocks")
    core_cols = {"Random Forest": "rf", "DNN (MLP)": "dnn",
                 "CNN (baseline, spatial patches)": "cnn",
                 "Quantum-inspired CNN (QIEA-optimised)": "qi_cnn",
                 "CNN, budget-matched random search (control)": "random_search_cnn"}
    for col in core_cols.values():
        if base[col].isna().any():
            raise ValueError(f"Saved Step 17 OOF prediction column {col} is incomplete")

    # Add the new, nested spatially tuned histogram-boosting classifier.
    class_hgb, class_tuning, class_configs = run_classification_hgb(w, fold, block, splits)
    pred = verified[["sample_id", "fold", "block_expected", "y_dry"]].rename(
        columns={"block_expected": "block", "y_dry": "y_true"})
    pred = pred.merge(base[["sample_id", *core_cols.values()]], on="sample_id", validate="one_to_one")
    pred = pred.merge(class_hgb[["sample_id", "hist_gradient_boosting"]], on="sample_id", validate="one_to_one")
    model_cols = {**core_cols, "HistGradientBoostingClassifier": "hist_gradient_boosting"}
    class_summary, class_folds, class_cms = evaluate_classification_predictions(
        pred, model_cols, pred.block.to_numpy(dtype=str))

    # Separate real-depth regression benchmark on the predeclared Step 26 T_C target.
    depth_oof, depth_tuning, depth_repeat, depth_config = run_depth_hgb()
    step26_metrics = pd.read_csv(OUT_METRICS / "step26_station_target_spatial_cv_metrics.csv")
    depth_summary = summary_depth_rows(step26_metrics, depth_repeat)
    qi_search_configs = []
    for k in range(N_FOLDS):
        checkpoint_path = OUT_METRICS / "step17_qi_checkpoints" / f"fold{k}.json"
        checkpoint = json.loads(checkpoint_path.read_text())
        qi_search_configs.append({
            "fold": k, "n_evals_per_method": int(checkpoint["n_evals"]),
            "qi_inner_pr_auc": float(checkpoint["qi_inner_fitness"]),
            "random_search_inner_pr_auc": float(checkpoint["rs_inner_fitness"]),
            "qi_config": checkpoint["qi_config"],
            "random_search_config": checkpoint["rs_config"],
        })
    depth_summary["n_perennial"] = pd.NA
    depth_summary["n_dry"] = pd.NA
    depth_summary["roc_auc"] = np.nan
    depth_summary["pr_auc_dry"] = np.nan
    depth_summary["balanced_accuracy"] = np.nan
    depth_summary["macro_f1"] = np.nan
    depth_summary["classification_note"] = "Not applicable to continuous CGWB depth target"
    class_summary["cv_r2_mean"] = np.nan
    class_summary["cv_r2_sd"] = np.nan
    class_summary["mae_m"] = np.nan
    class_summary["rmse_m"] = np.nan
    class_summary["skill_vs_train_mean"] = np.nan
    class_summary["n_stations"] = pd.NA
    class_summary["n_spatial_blocks"] = pd.NA
    class_summary["cv_repeats"] = 1
    class_summary["classification_note"] = (
        "SOI well-status proxy; 25 clustered DRY wells; threshold=0.5; no direct depth label"
    )
    comparison = pd.concat([class_summary, depth_summary], ignore_index=True, sort=False)
    comparison.to_csv(class_result_path, index=False)
    class_folds.to_csv(OUT_METRICS / "step27_classification_fold_metrics.csv", index=False)
    class_cms.to_csv(OUT_METRICS / "step27_classification_confusion_matrices.csv", index=False)
    class_tuning.to_csv(OUT_METRICS / "step27_hgb_classification_inner_tuning.csv", index=False)
    depth_repeat.to_csv(OUT_METRICS / "step27_depth_regression_repeat_metrics.csv", index=False)
    depth_tuning.to_csv(OUT_METRICS / "step27_hgb_regression_inner_tuning.csv", index=False)
    pred.to_csv(OUT_PRED / "step27_classification_oof_predictions.csv", index=False)
    depth_oof.to_csv(OUT_PRED / "step27_depth_regression_oof.csv", index=False)

    config = {
        "step": 27,
        "project_title": "Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential",
        "study_area": "Anantapur District, Andhra Pradesh, India",
        "classification": {
            "target": "SOI well-status proxy; y=1 DRY and y=0 PERENNIAL",
            "feature_table": str(status_path.relative_to(ROOT)),
            "feature_table_sha256": sha256(status_path),
            "cnn_stack": str(stack_path.relative_to(ROOT)), "cnn_stack_sha256": sha256(stack_path),
            "outer_validation": "Reused Step 17 five-fold 5-km spatial blocks with 2-km train-test buffer",
            "existing_predictions": "Step 17 saved OOF values verified against regenerated sample IDs, labels, blocks and folds",
            "existing_models": {
                "Random Forest": {"source": "src/models/step17_run_cv.py", "configuration": "300 trees; min_samples_leaf=3; balanced_subsample; 9 center channels"},
                "DNN (MLP)": {"source": "src/models/step17_run_cv.py", "configuration": "32/16 hidden units, dropout=0.3, Adam 0.001; up to 60 epochs with inner block early stopping"},
                "CNN (baseline, spatial patches)": {"source": "src/models/step17_run_cv.py", "configuration": "9x9 patches; 16/32 conv filters; dense=32; dropout=0.3; Adam 0.001; 8 epochs"},
                "Quantum-inspired CNN (QIEA-optimised)": {"source": "src/models/step17_run_qi_cnn.py and outputs/metrics/step17_qi_checkpoints/fold*.json", "configuration": "Nested QIEA run; 42 evaluations per outer fold; PR-AUC fitness"},
                "CNN, budget-matched random search (control)": {"source": "src/models/step17_run_qi_cnn.py and outputs/metrics/step17_qi_checkpoints/fold*.json", "configuration": "Nested random-search control; same 42 evaluations per outer fold"},
            },
            "step17_nested_search_configs_by_fold": qi_search_configs,
            "new_model": "HistGradientBoostingClassifier",
            "new_model_source": "src/analysis/step27_extended_model_benchmark.py",
            "feature_columns": ["elevation_m", "slope_deg", "profile_curvature", "twi",
                                "drainage_density_km_per_km2", "dist_to_drainage_m",
                                "dist_to_waterbody_m", "aspect_sin", "aspect_cos"],
            "tuning": "8 predeclared configurations; two inner StratifiedGroupKFold spatial-block folds with the Step 17 2-km buffer; select mean DRY average precision; refit on outer training fold",
            "grid": CLASS_GRID,
            "selected_configs_by_outer_fold": class_configs,
            "class_weight": "training-fold-only inverse prevalence, capped at 50; threshold fixed at 0.5 to match Step 17",
            "fold_counts": fold_audit.to_dict(orient="records"),
        },
        "depth_regression": {
            "target": depth_config["target"],
            "feature_table": str(depth_features_path.relative_to(ROOT)),
            "feature_table_sha256": sha256(depth_features_path),
            "n_stations": depth_config["n_stations"], "n_spatial_blocks": depth_config["n_spatial_blocks"],
            "unit": "m below ground level",
            "validation": "Same Step 26 five repeats x five 20-km spatial-block folds; all observations are one T_C aggregate per station; inner 2-fold GroupKFold by spatial block selects minimum MAE",
            "new_model": "HistGradientBoostingRegressor",
            "feature_columns": DEPTH_FEATURES, "grid": REG_GRID,
            "selected_configs_by_repeat_and_fold": depth_config["selected_configs"],
            "baseline_metrics_source": "outputs/metrics/step26_station_target_spatial_cv_metrics.csv; read and retained without edits",
        },
        "software": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
    }
    config_path = OUT_CONFIG / "step27_model_configurations.json"
    config_path.write_text(json.dumps(config, indent=2, allow_nan=False, default=lambda x: int(x) if isinstance(x, np.integer) else float(x)))
    run_log = {
        "step": 27, "status": "complete", "classification_rows": int(len(pred)),
        "classification_dry": int(pred.y_true.sum()), "classification_models": list(model_cols),
        "depth_oof_rows": int(len(depth_oof)), "depth_stations": int(depth_oof.WLCODE.nunique()),
        "classification_results": str(class_result_path.relative_to(ROOT)),
        "config_file": str(config_path.relative_to(ROOT)),
    }
    (OUT_LOGS / "step27_benchmark_run.json").write_text(json.dumps(run_log, indent=2))
    print(json.dumps(run_log, indent=2))
    print("Classification OOF results:")
    print(class_summary[["model", "roc_auc", "pr_auc_dry", "balanced_accuracy", "macro_f1",
                         "precision_dry", "recall_dry", "f1_dry"]].round(4).to_string(index=False))
    print("Depth regression repeated spatial-CV results:")
    print(depth_summary[["model", "cv_r2_mean", "cv_r2_sd", "mae_m", "rmse_m", "skill_vs_train_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        main()
