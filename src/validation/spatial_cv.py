"""
spatial_cv.py - spatially-aware, buffered cross-validation folds for the
PERENNIAL/DRY groundwater-status proxy (Step 17).

Method
  1. Project well points to EPSG:32643 (metres).
  2. Assign each point to a square block of BLOCK_M metres.
  3. StratifiedGroupKFold(groups=block, seed=42): whole blocks go to one
     fold; blocks holding DRY wells are spread across folds where possible.
  4. BUFFER: for each fold, training samples within BUFFER_M metres of any
     test sample are dropped from that fold's training set.

Honest limitation: all 25 DRY wells lie in ONE small regional cluster, so
no split can hold the whole cluster out AND still train on DRY wells.
These folds test generalisation *within/around* the cluster, not across regions.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[2]
BLOCK_M, BUFFER_M, N_FOLDS, SEED = 5000, 2000, 5, 42

def load_well_status():
    d = pd.read_csv(ROOT / "data/processed/final_groundwater_features_v2.csv")
    w = d[d.target_type == "well_status_proxy"].reset_index(drop=True)
    x, y = Transformer.from_crs(4326, 32643, always_xy=True).transform(w.longitude.values, w.latitude.values)
    w["x_utm"], w["y_utm"] = x, y
    w["y"] = (w.target_value == 0).astype(int)   # 1 = DRY (minority / positive class for metrics)
    return w

def make_folds(w, block_m=BLOCK_M, buffer_m=BUFFER_M, n_folds=N_FOLDS, seed=SEED):
    bx = np.floor((w.x_utm - w.x_utm.min()) / block_m).astype(int)
    by = np.floor((w.y_utm - w.y_utm.min()) / block_m).astype(int)
    block = (bx.astype(str) + "_" + by.astype(str)).values
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(w), -1)
    for k, (_, te) in enumerate(sgkf.split(w, w.y, groups=block)):
        fold[te] = k
    xy = w[["x_utm", "y_utm"]].values
    tree = cKDTree(xy)
    splits = []
    for k in range(n_folds):
        te = np.where(fold == k)[0]
        near = set(np.concatenate(tree.query_ball_point(xy[te], r=buffer_m))) if buffer_m > 0 else set()
        tr = np.array([i for i in range(len(w)) if fold[i] != k and i not in near])
        splits.append((tr, te))
    return fold, block, splits

def audit(w, fold, block, splits):
    rows = []
    for k, (tr, te) in enumerate(splits):
        tr_dry = int(w.y.values[tr].sum()); te_dry = int(w.y.values[te].sum())
        dtr = cKDTree(w[["x_utm","y_utm"]].values[tr])
        dmin = dtr.query(w[["x_utm","y_utm"]].values[te])[0]
        dry_te = te[w.y.values[te] == 1]
        dry_tr_xy = w[["x_utm","y_utm"]].values[tr][w.y.values[tr] == 1]
        dd = cKDTree(dry_tr_xy).query(w[["x_utm","y_utm"]].values[dry_te])[0] if len(dry_te) and len(dry_tr_xy) else np.array([np.nan])
        rows.append(dict(fold=k, n_train=len(tr), n_test=len(te), train_dry=tr_dry, test_dry=te_dry,
                         dropped_by_buffer=int(((fold != k).sum()) - len(tr)),
                         min_test_to_train_dist_m=float(dmin.min()),
                         median_test_to_train_dist_m=float(np.median(dmin)),
                         min_testDRY_to_trainDRY_dist_m=float(np.nanmin(dd))))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    w = load_well_status()
    for bm in (3000, 5000, 8000, 10000):
        f, b, s = make_folds(w, block_m=bm)
        a = audit(w, f, b, s)
        print(f"block={bm} m: DRY per test fold = {a.test_dry.tolist()}, blocks with DRY = {len(set(b[w.y.values==1]))}")
    f, b, s = make_folds(w); print(audit(w, f, b, s).round(0).to_string())
