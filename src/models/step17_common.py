"""Shared data/patch/model utilities for Step 17 (groundwater-potential only; NO well density)."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, balanced_accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
STACK = ROOT / "gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif"
BAND_NAMES = ["elevation_m","slope_deg","aspect_deg","profile_curvature","twi",
              "drainage_density_km_per_km2","dist_to_drainage_m","dist_to_waterbody_m"]
ASPECT_IDX = 2
PATCH_MAX = 11          # 11x11 px = 990 m x 990 m at 90 m
SEED = 42
NODATA = -9999.0

def set_seeds(seed=SEED):
    import random, tensorflow as tf
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)

def encode_channels(arr):
    """arr[..., 8] raw layers -> [..., 9] model channels: aspect_deg -> (sin, cos). Lossless circular encoding."""
    a = np.deg2rad(arr[..., ASPECT_IDX])
    others = np.delete(arr, ASPECT_IDX, axis=-1)
    return np.concatenate([others, np.sin(a)[..., None], np.cos(a)[..., None]], axis=-1).astype("float32")

CHANNEL_NAMES = [n for n in BAND_NAMES if n != "aspect_deg"] + ["aspect_sin", "aspect_cos"]

def extract_patches(w, half=PATCH_MAX // 2):
    """Raw 8-band patches (n, P, P, 8) centred on each well's pixel; NoData -> NaN; plus centre-pixel vector."""
    with rasterio.open(STACK) as s:
        data = s.read().astype("float32")                       # (8, H, W)
        data[data == NODATA] = np.nan
        H, W = data.shape[1:]
        rc = [s.index(x, y) for x, y in zip(w.x_utm.values, w.y_utm.values)]
    pad = np.pad(data, ((0,0),(half,half),(half,half)), constant_values=np.nan)
    patches = np.stack([pad[:, r:r+2*half+1, c:c+2*half+1] for r, c in rc]).transpose(0, 2, 3, 1)  # n,P,P,8
    centre = patches[:, half, half, :]
    return patches, centre, np.array(rc)

class PatchScaler:
    """Robust per-channel scaler fitted on TRAINING patches only; NaN (NoData/off-raster) -> 0 after scaling."""
    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.med = np.nanmedian(flat, axis=0); q1, q3 = np.nanpercentile(flat, [25, 75], axis=0)
        self.iqr = np.where((q3 - q1) > 1e-12, q3 - q1, np.nanstd(flat, axis=0) + 1e-12)
        return self
    def transform(self, X):
        Z = (X - self.med) / self.iqr
        Z = np.clip(Z, -10, 10)
        return np.nan_to_num(Z, nan=0.0).astype("float32")

def crop(X, size):
    o = (X.shape[1] - size) // 2
    return X[:, o:o+size, o:o+size, :]

def class_weight(y, cap=50.0):
    pos = max(int(y.sum()), 1); neg = len(y) - pos
    return {0: 1.0, 1: float(min(neg / pos, cap))}

def build_cnn(size, n_ch, f1=16, f2=32, dense=32, dropout=0.3, lr=1e-3):
    import tensorflow as tf
    L = tf.keras.layers
    m = tf.keras.Sequential([L.Input((size, size, n_ch)),
        L.Conv2D(f1, 3, activation="relu"), L.Conv2D(f2, 3, activation="relu") if size >= 7 else L.Conv2D(f2, 1, activation="relu"),
        L.Flatten(), L.Dense(dense, activation="relu"), L.Dropout(dropout), L.Dense(1, activation="sigmoid")])
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy")
    return m

def build_mlp(n_in, h1=32, h2=16, dropout=0.3, lr=1e-3):
    import tensorflow as tf
    L = tf.keras.layers
    m = tf.keras.Sequential([L.Input((n_in,)), L.Dense(h1, activation="relu"), L.Dropout(dropout),
                             L.Dense(h2, activation="relu"), L.Dense(1, activation="sigmoid")])
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy")
    return m

def inner_block_split(train_idx, block, frac=0.2, seed=SEED, y=None):
    """Hold out whole spatial blocks (within the training fold) for early stopping / model selection."""
    rng = np.random.RandomState(seed)
    blocks = np.unique(block[train_idx]); rng.shuffle(blocks)
    # prefer including at least one DRY-bearing block in inner validation
    if y is not None:
        dry_blocks = [b for b in blocks if y[train_idx][block[train_idx] == b].sum() > 0]
        take = set(blocks[: max(1, int(len(blocks) * frac))]); 
        if dry_blocks and not (take & set(dry_blocks)): take.add(dry_blocks[0])
    else:
        take = set(blocks[: max(1, int(len(blocks) * frac))])
    va = np.array([i for i in train_idx if block[i] in take]); tr = np.array([i for i in train_idx if block[i] not in take])
    return tr, va

def metrics_row(y, p, thr=0.5):
    """y: 1=DRY(minority). p: score for DRY. Threshold-free + thresholded metrics."""
    out = {}
    out["roc_auc"] = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
    out["pr_auc_dry"] = average_precision_score(y, p) if y.sum() > 0 else np.nan
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    pr, rc, f1, _ = precision_recall_fscore_support(y, yh, labels=[1], zero_division=0)
    out.update(threshold=thr, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
               accuracy=(tn + tp) / len(y), balanced_accuracy=balanced_accuracy_score(y, yh),
               macro_f1=f1_score(y, yh, average="macro", zero_division=0),
               dry_precision=float(pr[0]), dry_recall=float(rc[0]), dry_f1=float(f1[0]))
    # enrichment: share of DRY wells captured in the top-5% highest-risk samples
    k = max(1, int(round(0.05 * len(y)))); top = np.argsort(-p)[:k]
    out["dry_recall_top5pct"] = float(y[top].sum() / max(y.sum(), 1))
    return out

def block_bootstrap_ci(y, p, block, n=500, seed=SEED):
    rng = np.random.RandomState(seed); ub = np.unique(block); idx = {b: np.where(block == b)[0] for b in ub}
    roc, pr = [], []
    for _ in range(n):
        sel = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        if 0 < y[sel].sum() < len(sel):
            roc.append(roc_auc_score(y[sel], p[sel])); pr.append(average_precision_score(y[sel], p[sel]))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return dict(roc_auc_ci=q(roc), pr_auc_ci=q(pr), n_valid_boot=len(roc))
