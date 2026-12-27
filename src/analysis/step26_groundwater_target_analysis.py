"""Step 26: CGWB target and temporal analysis for groundwater depth.

This analysis uses only the real CGWB station observations already present in
the project. It keeps groundwater-depth regression separate from the SOI
PERENNIAL/DRY proxy classification. Repeated measurements are evaluated with
all readings from a station kept together in each validation fold.

Run from the project root:
    python src/analysis/step26_groundwater_target_analysis.py

Outputs are new Step 26 files under outputs/metrics and outputs/figures. No
Step 17 result, model, map, prediction, or input table is overwritten.
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[2]
OBS_PATH = ROOT / "data/groundwater/Anantapur_CGWB_WaterLevel_long.csv"
FEATURE_PATH = ROOT / "data/processed/groundwater_depth_regression_dataset.csv"
BOUNDARY_PATH = ROOT / "gis/boundaries/Anantapur_District_Boundary.geojson"
OUT_METRICS = ROOT / "outputs/metrics"
OUT_FIGURES = ROOT / "outputs/figures"
SEED = 42
K = 5
REPEATS = 5
BLOCK_M = 20_000

FEATURES = [
    "elevation_m", "slope_deg", "profile_curvature", "twi",
    "drainage_density_km_per_km2", "dist_to_drainage_m",
    "dist_to_waterbody_m", "aspect_sin", "aspect_cos",
]
SEASON_NAMES = {1: "January (winter)", 5: "May (pre-monsoon)",
                8: "August (monsoon)", 11: "November (post-monsoon)"}


def load_data():
    obs = pd.read_csv(OBS_PATH)
    obs["date"] = pd.to_datetime(obs["quarter"], format="%b %Y", errors="coerce")
    if obs["date"].isna().any():
        raise ValueError("Some CGWB quarter labels could not be parsed as dates")
    obs["year"] = obs["date"].dt.year.astype(int)
    obs["month"] = obs["date"].dt.month.astype(int)
    obs["season"] = obs["month"].map(SEASON_NAMES)
    features = pd.read_csv(FEATURE_PATH).rename(columns={"sample_id": "WLCODE"})
    if features["WLCODE"].duplicated().any():
        raise ValueError("The station feature table has duplicate WLCODE rows")
    return obs, features


def station_targets(obs: pd.DataFrame, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = obs.sort_values(["WLCODE", "date"])
    latest = ordered.groupby("WLCODE", as_index=False).tail(1).set_index("WLCODE")
    target = pd.DataFrame(index=features.set_index("WLCODE").index)
    target["T_A_latest_reading"] = latest["depth_to_water_m"]
    target["T_D_all_readings_mean"] = obs.groupby("WLCODE")["depth_to_water_m"].mean()
    for month, name in [(5, "May"), (11, "Nov")]:
        subset = obs[(obs["month"] == month) & obs["year"].between(1998, 2016)]
        stats = subset.groupby("WLCODE")["depth_to_water_m"].agg(["mean", "count"])
        col = "T_B_premonsoon_May_mean_1998_2016" if month == 5 else "T_C_postmonsoon_Nov_mean_1998_2016"
        target[col] = stats["mean"].where(stats["count"] >= 3)
    may06 = obs[(obs["year"] == 2006) & (obs["month"] == 5)].groupby("WLCODE")["depth_to_water_m"].mean()
    target["T_E_single_date_May_2006"] = may06
    target = target.reset_index()
    return target, latest.reset_index()


def audit_data(obs: pd.DataFrame, features: pd.DataFrame, latest: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    station_meta = obs.groupby("WLCODE").agg(
        latitude=("LAT", "first"), longitude=("LON", "first"), site_type=("SITE_TYPE", "first"),
        n_observations=("depth_to_water_m", "size"), first_date=("date", "min"), last_date=("date", "max"),
        n_distinct_dates=("date", "nunique"), n_months=("month", "nunique"),
    ).reset_index()
    counts = obs.groupby("WLCODE").size().rename("observations").reset_index()
    months = obs.groupby(["WLCODE", "month"]).size().unstack(fill_value=0)
    for m in [1, 5, 8, 11]:
        if m not in months:
            months[m] = 0
    months = months[[1, 5, 8, 11]].rename(columns={1: "n_january", 5: "n_may", 8: "n_august", 11: "n_november"})
    station_meta = station_meta.merge(months, on="WLCODE", how="left").merge(counts, on="WLCODE", how="left")

    duplicate_coordinates = station_meta.groupby(["latitude", "longitude"]).filter(lambda x: len(x) > 1)
    coord_group_sizes = station_meta.groupby(["latitude", "longitude"]).size()
    within_station_coord_conflicts = int(obs.groupby("WLCODE")[["LAT", "LON"]].nunique().gt(1).any(axis=1).sum())
    feature_match = set(features["WLCODE"].astype(str))
    obs_codes = set(obs["WLCODE"].astype(str))

    boundary = gpd.read_file(BOUNDARY_PATH).to_crs("EPSG:4326")
    geom = boundary.geometry.union_all()
    points = gpd.GeoDataFrame(station_meta, geometry=gpd.points_from_xy(station_meta.longitude, station_meta.latitude), crs="EPSG:4326")
    inside_count = int(points.geometry.apply(lambda p: geom.covers(p)).sum())

    audit = {
        "source": str(OBS_PATH.relative_to(ROOT)),
        "provenance_note": "Government-sourced CGWB observations re-published by craigdsouza/cgwb; that repository reports receipt by email from CGWB and credits Tejasvi Hora. The original email was not independently inspected in this run.",
        "measurement_unit": "metres below ground level (m bgl), per project provenance record",
        "interpretation": "larger positive values mean a deeper water table; negative values retained and flagged for review",
        "n_rows": int(len(obs)), "n_stations": int(obs["WLCODE"].nunique()),
        "date_min": obs["date"].min().strftime("%Y-%m-%d"), "date_max": obs["date"].max().strftime("%Y-%m-%d"),
        "quarter_labels": sorted(obs["quarter"].unique().tolist(), key=lambda q: pd.to_datetime(q, format="%b %Y")),
        "months_present": {str(int(k)): int(v) for k, v in obs["month"].value_counts().sort_index().items()},
        "missing_depth_rows": int(obs["depth_to_water_m"].isna().sum()),
        "missing_coordinate_rows": int(obs[["LAT", "LON"]].isna().any(axis=1).sum()),
        "duplicate_station_date_rows": int(obs.duplicated(["WLCODE", "date"]).sum()),
        "duplicate_well_codes_in_station_feature_table": int(features["WLCODE"].duplicated().sum()),
        "duplicate_coordinate_station_rows": int(len(duplicate_coordinates)),
        "duplicate_coordinate_groups": int((coord_group_sizes > 1).sum()),
        "stations_with_coordinate_changes": within_station_coord_conflicts,
        "feature_station_codes_missing_from_observations": sorted(feature_match - obs_codes),
        "observation_station_codes_missing_features": sorted(obs_codes - feature_match),
        "stations_inside_project_boundary": inside_count,
        "n_negative_depth_rows": int((obs["depth_to_water_m"] < 0).sum()),
        "negative_depth_records": obs.loc[obs["depth_to_water_m"] < 0, ["WLCODE", "quarter", "depth_to_water_m"]].to_dict("records"),
        "depth_min_m": float(obs["depth_to_water_m"].min()), "depth_max_m": float(obs["depth_to_water_m"].max()),
        "n_sites_by_type": {str(k): int(v) for k, v in station_meta["site_type"].value_counts(dropna=False).items()},
        "observations_per_station_min_median_max": [int(station_meta.n_observations.min()), float(station_meta.n_observations.median()), int(station_meta.n_observations.max())],
        "stations_with_one_observation": int((station_meta.n_observations == 1).sum()),
        "stations_with_all_four_season_months": int((station_meta[["n_january", "n_may", "n_august", "n_november"]].gt(0).all(axis=1)).sum()),
        "latest_reading_year_min_max": [int(latest.date.dt.year.min()), int(latest.date.dt.year.max())],
        "latest_reading_before_2015": int((latest.date.dt.year < 2015).sum()),
        "measurement_rows_per_year_min_max": [int(obs.groupby("year").size().min()), int(obs.groupby("year").size().max())],
        "stations_per_year_min_max": [int(obs.groupby("year").WLCODE.nunique().min()), int(obs.groupby("year").WLCODE.nunique().max())],
    }
    return audit, station_meta


def temporal_summaries(obs: pd.DataFrame, station_meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    monthly = obs.groupby(["month", "season"], dropna=False)["depth_to_water_m"].agg(
        observations="size", mean_m="mean", median_m="median", sd_m="std", q25_m=lambda x: x.quantile(.25), q75_m=lambda x: x.quantile(.75)
    ).reset_index().sort_values("month")
    annual = obs.groupby(["year", "month", "season"], dropna=False).agg(
        observations=("depth_to_water_m", "size"), stations=("WLCODE", "nunique"),
        mean_m=("depth_to_water_m", "mean"), median_m=("depth_to_water_m", "median"), sd_m=("depth_to_water_m", "std")
    ).reset_index().sort_values(["year", "month"])
    annual["season_year"] = annual["year"].between(1998, 2016)

    station_year_month = obs.groupby(["WLCODE", "year", "month"])["depth_to_water_m"].mean().unstack("month")
    pair_rows = []
    for first, second, label in [(5, 11, "November_minus_May"), (1, 5, "May_minus_January"), (8, 11, "November_minus_August")]:
        if first not in station_year_month.columns or second not in station_year_month.columns:
            continue
        pair = (station_year_month[second] - station_year_month[first]).dropna()
        pair_years = pair.index.get_level_values("year")
        pair = pair[(pair_years >= 1998) & (pair_years <= 2016)]
        for (code, year), delta in pair.items():
            pair_rows.append({"WLCODE": code, "year": int(year), "comparison": label, "depth_difference_m": float(delta)})
    paired = pd.DataFrame(pair_rows)
    paired_summary = {}
    if not paired.empty:
        paired_summary = {
            name: {"n_station_year_pairs": int(len(g)), "n_stations": int(g.WLCODE.nunique()),
                   "mean_difference_m": float(g.depth_difference_m.mean()), "median_difference_m": float(g.depth_difference_m.median()),
                   "q25_m": float(g.depth_difference_m.quantile(.25)), "q75_m": float(g.depth_difference_m.quantile(.75))}
            for name, g in paired.groupby("comparison")
        }

    november = obs[(obs.month == 11) & obs.year.between(1998, 2016)]
    early = november[november.year.between(1998, 2007)].groupby("WLCODE").depth_to_water_m.agg(["mean", "count"]).rename(columns={"mean": "early_mean", "count": "early_n"})
    late = november[november.year.between(2008, 2016)].groupby("WLCODE").depth_to_water_m.agg(["mean", "count"]).rename(columns={"mean": "late_mean", "count": "late_n"})
    split = early.join(late, how="inner")
    split = split[(split.early_n >= 2) & (split.late_n >= 2)]
    split_rho = float(split.early_mean.corr(split.late_mean, method="spearman")) if len(split) >= 3 else None
    temporal = {
        "paired_seasonal_station_year_differences": paired_summary,
        "november_early_late_station_comparison": {
            "early_period": "1998-2007", "late_period": "2008-2016",
            "stations_with_at_least_2_readings_in_each_period": int(len(split)),
            "early_late_spearman_station_mean": split_rho,
            "mean_late_minus_early_m": float((split.late_mean - split.early_mean).mean()) if len(split) else None,
            "median_late_minus_early_m": float((split.late_mean - split.early_mean).median()) if len(split) else None,
        },
    }
    return monthly, annual, paired, temporal


def build_spatial_folds(features: pd.DataFrame, indices: np.ndarray, seed: int) -> np.ndarray:
    transformer = Transformer.from_crs(4326, 32643, always_xy=True)
    x, y = transformer.transform(features.longitude.to_numpy(), features.latitude.to_numpy())
    xy = np.column_stack([x, y])
    bx = np.floor((x - x.min()) / BLOCK_M).astype(int)
    by = np.floor((y - y.min()) / BLOCK_M).astype(int)
    blocks = np.array([f"{a}_{b}" for a, b in zip(bx, by)])
    # Return the original spatial-block identifiers. Fold assignments are made
    # independently within each repeat in spatial_target_validation().
    return blocks, xy


def make_rf():
    return RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=SEED, n_jobs=1)


def spatial_target_validation(features: pd.DataFrame, targets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = features.set_index("WLCODE").loc[targets.WLCODE].reset_index()
    block, xy = build_spatial_folds(f, np.arange(len(f)), SEED)
    rows, oof = [], []
    model_names = ["train_mean_baseline", "random_forest", "ridge", "location_only_rf"]
    for target in targets.columns:
        if target == "WLCODE":
            continue
        yall = targets[target].to_numpy(dtype=float)
        valid = np.isfinite(yall)
        idx = np.flatnonzero(valid)
        if len(idx) < K:
            continue
        use_features = f.loc[idx, FEATURES].to_numpy(dtype=float)
        use_xy = xy[idx]
        use_block = block[idx]
        scores = {m: {"r2": [], "mae": [], "rmse": [], "skill": []} for m in model_names}
        pred_by_rep = {}
        for rep in range(REPEATS):
            # Every observation is one unique station target; spatial blocks also
            # keep co-located/nearby stations in the same held-out group.
            rng = np.random.RandomState(SEED + rep)
            unique = np.unique(use_block)
            rng.shuffle(unique)
            assignment = {b: i % K for i, b in enumerate(unique)}
            fold = np.array([assignment[b] for b in use_block])
            for model_name in model_names:
                pred = np.full(len(idx), np.nan)
                fold_mean = np.full(len(idx), np.nan)
                for k in range(K):
                    tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                    if model_name == "train_mean_baseline":
                        p = np.full(len(te), yall[idx[tr]].mean())
                    elif model_name == "random_forest":
                        p = make_rf().fit(use_features[tr], yall[idx[tr]]).predict(use_features[te])
                    elif model_name == "ridge":
                        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                        p = model.fit(use_features[tr], yall[idx[tr]]).predict(use_features[te])
                    else:
                        p = make_rf().fit(use_xy[tr], yall[idx[tr]]).predict(use_xy[te])
                    pred[te] = p
                    fold_mean[te] = yall[idx[tr]].mean()
                truth = yall[idx]
                scores[model_name]["r2"].append(float(r2_score(truth, pred)))
                scores[model_name]["mae"].append(float(mean_absolute_error(truth, pred)))
                scores[model_name]["rmse"].append(float(mean_squared_error(truth, pred) ** 0.5))
                scores[model_name]["skill"].append(float(1 - np.square(truth - pred).sum() / np.square(truth - fold_mean).sum()))
                if rep == 0:
                    pred_by_rep[model_name] = pred
        for model_name, metrics in scores.items():
            rows.append({
                "target": target, "model": model_name, "n_stations": int(len(idx)), "n_spatial_blocks": int(np.unique(use_block).size),
                "cv_repeats": REPEATS, "pooled_r2_mean": float(np.mean(metrics["r2"])), "pooled_r2_sd": float(np.std(metrics["r2"])),
                "skill_vs_train_mean": float(np.mean(metrics["skill"])), "mae_m": float(np.mean(metrics["mae"])),
                "rmse_m": float(np.mean(metrics["rmse"])), "target_mean_m": float(np.mean(yall[idx])),
                "target_sd_m": float(np.std(yall[idx], ddof=1)),
            })
            if model_name in pred_by_rep:
                for j, ix in enumerate(idx):
                    oof.append({"target": target, "model": model_name, "WLCODE": targets.iloc[ix].WLCODE,
                                "observed_m": float(yall[ix]), "predicted_m": float(pred_by_rep[model_name][j]),
                                "spatial_block": str(use_block[j])})
    return pd.DataFrame(rows), pd.DataFrame(oof)


def same_cohort_target_validation(features: pd.DataFrame, targets: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compare latest and November targets for identical stations and folds."""
    latest_col = "T_A_latest_reading"
    nov_col = "T_C_postmonsoon_Nov_mean_1998_2016"
    matched = targets.dropna(subset=[latest_col, nov_col]).copy()
    metrics, _ = spatial_target_validation(features, matched[["WLCODE", latest_col, nov_col]])
    direct = matched[latest_col] - matched[nov_col]
    summary = {
        "n_matched_stations": int(len(matched)),
        "latest_vs_november_spearman": float(matched[latest_col].corr(matched[nov_col], method="spearman")),
        "latest_minus_november_mean_m": float(direct.mean()),
        "latest_minus_november_median_m": float(direct.median()),
        "fraction_latest_deeper_than_november_mean": float((direct > 0).mean()),
    }
    return metrics, summary


def sample_size_sensitivity(features: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Spatial-CV learning curve for T_C using station-level subsampling."""
    target = "T_C_postmonsoon_Nov_mean_1998_2016"
    f = features.set_index("WLCODE").loc[targets.WLCODE].reset_index()
    yall = targets[target].to_numpy(dtype=float)
    valid = np.isfinite(yall)
    idx = np.flatnonzero(valid)
    y = yall[idx]
    X = f.loc[idx, FEATURES].to_numpy(dtype=float)
    blocks, _ = build_spatial_folds(f, np.arange(len(f)), SEED)
    blocks = blocks[idx]
    summary_rows = []
    for fraction in [0.5, 0.75, 1.0]:
        by_repeat = []
        train_counts = []
        for rep in range(REPEATS):
            rng = np.random.RandomState(SEED + rep)
            unique = np.unique(blocks)
            rng.shuffle(unique)
            assignment = {b: i % K for i, b in enumerate(unique)}
            fold = np.array([assignment[b] for b in blocks])
            predictions = np.full(len(idx), np.nan)
            baseline = np.full(len(idx), np.nan)
            for k in range(K):
                tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                n_take = max(2, int(np.ceil(len(tr) * fraction)))
                chosen = np.sort(rng.choice(tr, size=min(n_take, len(tr)), replace=False))
                train_counts.append(len(chosen))
                baseline[te] = y[chosen].mean()
                predictions[te] = make_rf().fit(X[chosen], y[chosen]).predict(X[te])
            by_repeat.append({
                "rf_r2": float(r2_score(y, predictions)),
                "rf_mae": float(mean_absolute_error(y, predictions)),
                "rf_rmse": float(mean_squared_error(y, predictions) ** 0.5),
                "baseline_r2": float(r2_score(y, baseline)),
                "baseline_mae": float(mean_absolute_error(y, baseline)),
                "baseline_rmse": float(mean_squared_error(y, baseline) ** 0.5),
            })
        for model in ["random_forest", "train_mean_baseline"]:
            key = "rf" if model == "random_forest" else "baseline"
            summary_rows.append({
                "target": target, "model": model, "training_fraction": fraction,
                "mean_training_stations_per_fold": float(np.mean(train_counts)), "test_stations": int(len(idx)),
                "cv_repeats": REPEATS,
                "pooled_r2_mean": float(np.mean([x[f"{key}_r2"] for x in by_repeat])),
                "pooled_r2_sd": float(np.std([x[f"{key}_r2"] for x in by_repeat])),
                "mae_m": float(np.mean([x[f"{key}_mae"] for x in by_repeat])),
                "rmse_m": float(np.mean([x[f"{key}_rmse"] for x in by_repeat])),
            })
    return pd.DataFrame(summary_rows)


def grouped_panel_validation(obs: pd.DataFrame, features: pd.DataFrame, drop_negative: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = obs.merge(features[["WLCODE"] + FEATURES], on="WLCODE", how="left", validate="many_to_one")
    if data[FEATURES].isna().any().any():
        raise ValueError("Some CGWB observations do not have the station terrain feature set")
    if drop_negative:
        data = data[data.depth_to_water_m >= 0].copy()
    data["month_sin"] = np.sin(2 * np.pi * data.month / 12.0)
    data["month_cos"] = np.cos(2 * np.pi * data.month / 12.0)
    data["year_from_1996"] = data.year - 1996
    matrices = {
        "rf_static_features": (FEATURES, make_rf),
        "rf_static_plus_season_year": (FEATURES + ["month_sin", "month_cos", "year_from_1996"], make_rf),
        "ridge_static_plus_season_year": (FEATURES + ["month_sin", "month_cos", "year_from_1996"], lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
    }
    groups = data.WLCODE.to_numpy()
    y = data.depth_to_water_m.to_numpy(dtype=float)
    split = GroupKFold(n_splits=K)
    preds, fold_labels = {}, np.full(len(data), -1, dtype=int)
    for fold_id, (tr, te) in enumerate(split.split(data, y, groups)):
        if set(groups[tr]) & set(groups[te]):
            raise AssertionError("Station leakage across grouped panel folds")
        fold_labels[te] = fold_id
        preds["train_mean_baseline"] = preds.get("train_mean_baseline", np.full(len(data), np.nan))
        preds["train_mean_baseline"][te] = float(y[tr].mean())
        for name, (cols, factory) in matrices.items():
            model = factory()
            model.fit(data.iloc[tr][cols].to_numpy(dtype=float), y[tr])
            p = model.predict(data.iloc[te][cols].to_numpy(dtype=float))
            preds.setdefault(name, np.full(len(data), np.nan))[te] = p

    rows, oof = [], []
    for name, p in preds.items():
        per_station_abs = pd.DataFrame({"WLCODE": groups, "abs_error": np.abs(y - p)}).groupby("WLCODE").abs_error.mean()
        rows.append({
            "analysis": "station_grouped_repeated_measurements", "negative_record_excluded": bool(drop_negative),
            "model": name, "n_readings": int(len(data)), "n_stations": int(data.WLCODE.nunique()), "folds": K,
            "pooled_r2": float(r2_score(y, p)), "mae_m": float(mean_absolute_error(y, p)),
            "rmse_m": float(mean_squared_error(y, p) ** 0.5), "station_balanced_mae_m": float(per_station_abs.mean()),
            "n_negative_readings_in_analysis": int((data.depth_to_water_m < 0).sum()),
        })
        if not drop_negative:
            oof.append(pd.DataFrame({"WLCODE": data.WLCODE, "quarter": data.quarter, "year": data.year,
                                     "month": data.month, "fold": fold_labels, "observed_m": y,
                                     "predicted_m": p, "model": name}))
    oof_df = pd.concat(oof, ignore_index=True) if oof else pd.DataFrame()
    return pd.DataFrame(rows), oof_df


def target_coverage(targets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in targets.columns:
        if col == "WLCODE":
            continue
        values = targets[col].dropna()
        rows.append({"target": col, "n_stations": int(values.size), "missing_stations": int(targets[col].isna().sum()),
                     "mean_m": float(values.mean()), "sd_m": float(values.std()), "min_m": float(values.min()), "median_m": float(values.median()),
                     "max_m": float(values.max())})
    return pd.DataFrame(rows)


def make_plots(monthly: pd.DataFrame, annual: pd.DataFrame, spatial_metrics: pd.DataFrame, obs: pd.DataFrame) -> list[str]:
    OUT_FIGURES.mkdir(parents=True, exist_ok=True)
    written = []
    colors = {1: "#4477AA", 5: "#EE6677", 8: "#228833", 11: "#AA3377"}

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    values = [obs.loc[obs.month == m, "depth_to_water_m"].dropna().to_numpy() for m in [1, 5, 8, 11]]
    bp = ax.boxplot(values, tick_labels=["Jan\nWinter", "May\nPre-monsoon", "Aug\nMonsoon", "Nov\nPost-monsoon"], showfliers=False, patch_artist=True)
    for patch, month in zip(bp["boxes"], [1, 5, 8, 11]):
        patch.set_facecolor(colors[month]); patch.set_alpha(.6)
    ax.set_ylabel("Depth to water (m below ground level)")
    ax.set_title("CGWB depth observations by survey month\nRepeated observations; month groups are not paired station estimates")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    path = OUT_FIGURES / "step26_cgwb_monthly_depth_distribution.png"
    fig.savefig(path, dpi=180); plt.close(fig); written.append(str(path.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    years = annual[annual.season_year]
    for month in [1, 5, 8, 11]:
        q = years[years.month == month]
        ax.plot(q.year, q.median_m, marker="o", linewidth=1.5, color=colors[month], label=SEASON_NAMES[month])
    ax.set_xlabel("Year"); ax.set_ylabel("Median depth (m bgl)")
    ax.set_title("Year-to-year CGWB depth summaries by survey month\nStation coverage changes by year; read with the n-station output")
    ax.grid(alpha=.25); ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    path = OUT_FIGURES / "step26_cgwb_annual_season_depth.png"
    fig.savefig(path, dpi=180); plt.close(fig); written.append(str(path.relative_to(ROOT)))

    subset = spatial_metrics[spatial_metrics.model.isin(["train_mean_baseline", "random_forest", "ridge", "location_only_rf"])].copy()
    subset = subset[subset.target.isin(["T_A_latest_reading", "T_C_postmonsoon_Nov_mean_1998_2016", "T_D_all_readings_mean"])]
    if not subset.empty:
        pivot = subset.pivot(index="target", columns="model", values="pooled_r2_mean")
        order = [t for t in ["T_A_latest_reading", "T_C_postmonsoon_Nov_mean_1998_2016", "T_D_all_readings_mean"] if t in pivot.index]
        pivot = pivot.loc[order]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        pivot.plot(kind="bar", ax=ax, color=["#999999", "#4477AA", "#EE6677", "#228833"][:len(pivot.columns)])
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_ylabel("Repeated spatial-block pooled R²")
        ax.set_xlabel("")
        ax.set_xticklabels([x.replace("_", "\n") for x in pivot.index], rotation=0, fontsize=8)
        ax.set_title("Depth target and model sensitivity\nOne station-level target per station; 20 km grouped blocks")
        ax.grid(axis="y", alpha=.25); ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        path = OUT_FIGURES / "step26_cgwb_target_cv_comparison.png"
        fig.savefig(path, dpi=180); plt.close(fig); written.append(str(path.relative_to(ROOT)))
    return written


def main():
    OUT_METRICS.mkdir(parents=True, exist_ok=True)
    OUT_FIGURES.mkdir(parents=True, exist_ok=True)
    obs, features = load_data()
    if obs["depth_to_water_m"].isna().any():
        # Preserve missing readings in the source, and summarize them; do not
        # impute them for any analysis.
        obs = obs.copy()
    targets, latest = station_targets(obs, features)
    audit, station_meta = audit_data(obs, features, latest)
    monthly, annual, paired, temporal = temporal_summaries(obs.dropna(subset=["depth_to_water_m"]), station_meta)
    coverage = target_coverage(targets)
    spatial_metrics, spatial_oof = spatial_target_validation(features, targets)
    matched_metrics, matched_target_summary = same_cohort_target_validation(features, targets)
    learning_curve = sample_size_sensitivity(features, targets)
    panel_metrics, panel_oof = grouped_panel_validation(obs.dropna(subset=["depth_to_water_m"]), features)
    panel_sensitivity, _ = grouped_panel_validation(obs.dropna(subset=["depth_to_water_m"]), features, drop_negative=True)

    # Summarize contemporaneous rainfall status from Step 25 without treating
    # its rejected draft as a predictor.
    v3 = ROOT / "data/processed/final_groundwater_features_v3_rainfall.csv"
    audit["step25_rainfall_feature_accepted"] = bool(v3.exists())
    audit["step25_rainfall_note"] = "No newly verified Step 25 rainfall feature is used; the available draft failed observation coverage QA."
    audit["target_classification_separation"] = "CGWB depth regression uses measured m bgl observations; SOI PERENNIAL/DRY remains a separate well-status proxy classification target."
    audit["seasonal_depth_summary"] = monthly.to_dict(orient="records")
    audit["temporal_analysis"] = temporal
    audit["same_station_cohort_latest_vs_november"] = matched_target_summary
    audit["interpretation_limits"] = [
        "Year-by-year survey station counts vary, so raw annual means/medians mix temporal change with changing station composition.",
        "Station-grouped panel validation holds all measurements from a station out together, but random station folds may still place geographically close stations on opposite sides.",
        "The 20 km block validation is more conservative for spatial generalization and has only a small number of blocks.",
        "Rainfall, geology/lithology and soil are not accepted model-ready features; the Step 25 rainfall draft failed coverage QA.",
        "These observational analyses do not establish causal effects of monsoon season, rainfall or terrain."
    ]

    station_meta.to_csv(OUT_METRICS / "step26_station_temporal_coverage.csv", index=False)
    monthly.to_csv(OUT_METRICS / "step26_monthly_depth_summary.csv", index=False)
    annual.to_csv(OUT_METRICS / "step26_year_month_depth_summary.csv", index=False)
    paired.to_csv(OUT_METRICS / "step26_paired_station_year_season_differences.csv", index=False)
    coverage.to_csv(OUT_METRICS / "step26_target_cohort_summary.csv", index=False)
    spatial_metrics.to_csv(OUT_METRICS / "step26_station_target_spatial_cv_metrics.csv", index=False)
    spatial_oof.to_csv(OUT_METRICS / "step26_station_target_spatial_cv_oof.csv", index=False)
    matched_metrics.to_csv(OUT_METRICS / "step26_same_station_cohort_latest_vs_november_cv_metrics.csv", index=False)
    learning_curve.to_csv(OUT_METRICS / "step26_postmonsoon_sample_size_sensitivity.csv", index=False)
    panel_metrics_all = pd.concat([panel_metrics, panel_sensitivity], ignore_index=True)
    panel_metrics_all.to_csv(OUT_METRICS / "step26_repeated_measurement_station_group_cv_metrics.csv", index=False)
    panel_oof.to_csv(OUT_METRICS / "step26_repeated_measurement_station_group_cv_oof.csv", index=False)

    # Bring the verified saved Step 17 target results into a side-by-side
    # evidence file; preserve the old artifact and never overwrite it.
    prior_path = OUT_METRICS / "step17_cgwb_depth_cv_results.csv"
    prior = pd.read_csv(prior_path)
    prior.to_csv(OUT_METRICS / "step26_prior_step17_target_cv_results_copy.csv", index=False)
    rf_priors = prior[prior.model.isin(["train_mean_baseline", "random_forest", "ridge", "location_only_rf (diagnostic)"])].copy()
    rf_priors.to_csv(OUT_METRICS / "step26_prior_spatial_cv_comparison.csv", index=False)

    figures = make_plots(monthly, annual, spatial_metrics, obs)
    audit["outputs"] = {
        "station_temporal_coverage": "outputs/metrics/step26_station_temporal_coverage.csv",
        "monthly_depth_summary": "outputs/metrics/step26_monthly_depth_summary.csv",
        "year_month_depth_summary": "outputs/metrics/step26_year_month_depth_summary.csv",
        "paired_station_year_season_differences": "outputs/metrics/step26_paired_station_year_season_differences.csv",
        "target_cohort_summary": "outputs/metrics/step26_target_cohort_summary.csv",
        "station_target_spatial_cv_metrics": "outputs/metrics/step26_station_target_spatial_cv_metrics.csv",
        "station_target_spatial_cv_oof": "outputs/metrics/step26_station_target_spatial_cv_oof.csv",
        "same_station_cohort_latest_vs_november_cv_metrics": "outputs/metrics/step26_same_station_cohort_latest_vs_november_cv_metrics.csv",
        "postmonsoon_sample_size_sensitivity": "outputs/metrics/step26_postmonsoon_sample_size_sensitivity.csv",
        "repeated_measurement_station_group_cv_metrics": "outputs/metrics/step26_repeated_measurement_station_group_cv_metrics.csv",
        "repeated_measurement_station_group_cv_oof": "outputs/metrics/step26_repeated_measurement_station_group_cv_oof.csv",
        "prior_step17_target_cv_results_copy": "outputs/metrics/step26_prior_step17_target_cv_results_copy.csv",
        "prior_spatial_cv_comparison": "outputs/metrics/step26_prior_spatial_cv_comparison.csv",
        "figures": figures,
    }
    (OUT_METRICS / "step26_groundwater_target_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"audit": audit, "target_cohorts": coverage.to_dict(orient="records"),
                      "spatial_cv": spatial_metrics[spatial_metrics.model.isin(["train_mean_baseline", "random_forest", "ridge", "location_only_rf"])].to_dict(orient="records"),
                      "matched_cohort": matched_metrics.to_dict(orient="records"),
                      "sample_size_sensitivity": learning_curve.to_dict(orient="records"),
                      "station_grouped_panel": panel_metrics_all.to_dict(orient="records")}, indent=2, default=str))


if __name__ == "__main__":
    main()
