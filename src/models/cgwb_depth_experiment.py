"""
CGWB groundwater-depth experiment (REGRESSION; separate from the PERENNIAL/DRY classification).
Audits the CGWB series, tests whether the 'latest reading' target is temporally inconsistent, builds
temporally consistent alternative targets, and evaluates them under repeated spatial-block CV.

Pre-declared primary target (chosen for coverage/season logic BEFORE looking at CV scores):
  T_C = post-monsoon (November) station mean over 1998-2016, >=3 November readings (160 stations).
All targets are reported; none is selected by CV score.

Run: python3 src/models/cgwb_depth_experiment.py
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[2]; SEED = 42; BLOCK_M = 20000; K = 5; REPEATS = 5
FEATS8 = ["elevation_m","slope_deg","profile_curvature","twi","drainage_density_km_per_km2","dist_to_drainage_m","dist_to_waterbody_m","aspect_sin","aspect_cos"]

def load():
    o = pd.read_csv(ROOT / "data/groundwater/Anantapur_CGWB_WaterLevel_long.csv")
    o["d"] = pd.to_datetime(o.quarter, format="%b %Y"); o["yr"] = o.d.dt.year; o["mo"] = o.d.dt.month
    f = pd.read_csv(ROOT / "data/processed/final_groundwater_features_v2.csv")
    f = f[f.target_type == "measured_depth_to_water_m"].set_index("sample_id")
    return o, f

def build_targets(o, f):
    st = pd.DataFrame(index=f.index)
    st["T_A_latest_reading"] = f.latest_depth_to_water_m
    st["T_D_all_readings_mean"] = o.groupby("WLCODE").depth_to_water_m.mean()
    def seasonal(mo, a=1998, b=2016, minn=3):
        s = o[(o.mo == mo) & (o.yr >= a) & (o.yr <= b)].groupby("WLCODE").depth_to_water_m.agg(["mean", "count"])
        return s["mean"].where(s["count"] >= minn)
    st["T_B_premonsoon_May_mean_1998_2016"] = seasonal(5)
    st["T_C_postmonsoon_Nov_mean_1998_2016"] = seasonal(11)
    st["T_E_single_date_May_2006"] = o[(o.yr == 2006) & (o.mo == 5)].set_index("WLCODE").depth_to_water_m
    return st

def audit(o, f):
    a = {}
    a["n_rows"] = len(o); a["n_stations"] = o.WLCODE.nunique(); a["missing_depth"] = int(o.depth_to_water_m.isna().sum())
    a["duplicate_station_quarter_rows"] = int(o.duplicated(["WLCODE", "quarter"]).sum())
    a["duplicate_coordinate_stations"] = int(o.drop_duplicates("WLCODE").duplicated(["LAT", "LON"], keep=False).sum())
    a["negative_depth_rows"] = int((o.depth_to_water_m < 0).sum())
    a["date_range"] = f"{o.d.min():%b %Y} - {o.d.max():%b %Y}"; a["months_present"] = sorted(o.mo.unique().tolist())
    a["invalid_coordinates"] = int(((o.LAT < 13) | (o.LAT > 16) | (o.LON < 76) | (o.LON > 79)).sum())
    a["stations_with_raster_features"] = int(f[FEATS8].notna().all(axis=1).sum())
    a["stations_latest_reading_before_2015"] = int((pd.to_datetime(f.latest_quarter, format="%b %Y").dt.year < 2015).sum())
    a["stations_per_year_min_max"] = [int(o.groupby("yr").WLCODE.nunique().min()), int(o.groupby("yr").WLCODE.nunique().max())]
    # variance decomposition: how much of the raw variance is stable between stations vs varies through time
    sm = o.groupby("WLCODE").depth_to_water_m.transform("mean")
    a["share_variance_between_stations"] = float(sm.var() / o.depth_to_water_m.var())
    a["share_variance_within_station_time"] = float(((o.depth_to_water_m - sm) ** 2).mean() / o.depth_to_water_m.var())
    # split-half reliability of station means (odd vs even years)
    odd = o[o.yr % 2 == 1].groupby("WLCODE").depth_to_water_m.mean(); even = o[o.yr % 2 == 0].groupby("WLCODE").depth_to_water_m.mean()
    j = pd.concat([odd, even], axis=1, keys=["odd", "even"]).dropna()
    a["split_half_spearman_station_mean"] = float(j.odd.corr(j.even, method="spearman"))
    return a

def block_ids(f):
    x, y = Transformer.from_crs(4326, 32643, always_xy=True).transform(f.longitude.values, f.latitude.values)
    bx = np.floor((x - x.min()) / BLOCK_M).astype(int); by = np.floor((y - y.min()) / BLOCK_M).astype(int)
    return np.array([f"{a}_{b}" for a, b in zip(bx, by)]), np.column_stack([x, y])

def folds_for(block, seed):
    rng = np.random.RandomState(seed); ub = np.unique(block); rng.shuffle(ub)
    assign = {b: i % K for i, b in enumerate(ub)}; return np.array([assign[b] for b in block])

def models(with_density=False):
    def rf(): return RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=SEED, n_jobs=1)
    return {"train_mean_baseline": None, "random_forest": rf, "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "location_only_rf (diagnostic)": rf}

def evaluate(f, y, block, xy, cols, name_suffix=""):
    rows, oofs = [], {}
    idx = np.where(y.notna().values)[0]; yv = y.values
    for m in ["train_mean_baseline", "random_forest", "ridge", "location_only_rf (diagnostic)", "random_forest_log1p_target"]:
        r2s, maes, rmses, skills = [], [], [], []
        for rep in range(REPEATS):
            fold = folds_for(block[idx], SEED + rep); pred = np.full(len(idx), np.nan)
            for k in range(K):
                tr, te = idx[fold != k], idx[fold == k]
                Xtr = xy[tr] if "location" in m else f[cols].values[tr]; Xte = xy[te] if "location" in m else f[cols].values[te]
                if m == "train_mean_baseline": p = np.full(len(te), yv[tr].mean())
                elif m == "random_forest_log1p_target":
                    p = np.expm1(models()["random_forest"]().fit(Xtr, np.log1p(np.clip(yv[tr], 0, None))).predict(Xte))
                else: p = models()[m]().fit(Xtr, yv[tr]).predict(Xte)
                pred[fold == k] = p
            yt = yv[idx]; base = np.full(len(idx), np.nan)
            for k in range(K): base[fold == k] = yv[idx[fold != k]].mean()
            r2s.append(r2_score(yt, pred)); maes.append(mean_absolute_error(yt, pred)); rmses.append(mean_squared_error(yt, pred) ** 0.5)
            skills.append(1 - ((yt - pred) ** 2).sum() / ((yt - base) ** 2).sum())
            if rep == 0: oofs[m] = pred
        rows.append(dict(model=m, n=len(idx), pooled_r2_mean=np.mean(r2s), pooled_r2_sd=np.std(r2s), skill_vs_train_mean=np.mean(skills),
                         mae_m=np.mean(maes), rmse_m=np.mean(rmses)))
    return pd.DataFrame(rows)

def main():
    o, f = load(); a = audit(o, f); st = build_targets(o, f)
    f = f.join(st); block, xy = block_ids(f)
    res = []
    for t in st.columns:
        y = f[t]; d = evaluate(f, y, block, xy, FEATS8); d.insert(0, "target", t)
        d["target_mean_m"] = y.mean(); d["target_sd_m"] = y.std(); d["target_skew"] = y.skew(); d["target_max_m"] = y.max()
        res.append(d)
    # sensitivity: add well density (independent CGWB stations) on the pre-declared primary target
    y = f["T_C_postmonsoon_Nov_mean_1998_2016"]
    dd = evaluate(f, y, block, xy, FEATS8 + ["well_density_per_km2"]); dd = dd[dd.model == "random_forest"].copy()
    dd["model"] = "random_forest + well_density (sensitivity)"; dd.insert(0, "target", "T_C_postmonsoon_Nov_mean_1998_2016"); res.append(dd)
    R = pd.concat(res, ignore_index=True)
    out = ROOT / "outputs/metrics"; R.to_csv(out / "step17_cgwb_depth_cv_results.csv", index=False)
    corr = pd.DataFrame({t: f[FEATS8 + ["well_density_per_km2"]].corrwith(f[t], method="spearman") for t in st.columns}).round(3)
    corr.to_csv(out / "step17_cgwb_depth_feature_spearman.csv")
    (out / "step17_cgwb_depth_audit.json").write_text(json.dumps(a, indent=2, default=str))
    # per-target station counts
    pd.DataFrame({"target": st.columns, "n_stations": [int(f[t].notna().sum()) for t in st.columns]}).to_csv(out / "step17_cgwb_depth_target_counts.csv", index=False)
    print(json.dumps(a, indent=1, default=str)); pd.set_option("display.width", 220)
    print(R.round(3).to_string()); print(corr.to_string())

if __name__ == "__main__":
    main()
