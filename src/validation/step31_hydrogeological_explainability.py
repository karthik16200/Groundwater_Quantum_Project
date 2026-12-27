"""Step 31: explain the saved Step 17 groundwater-potential proxy models.

This script does not retrain, tune, or replace any model. Explanations are
associations with the PERENNIAL/DRY well-status proxy and model response,
not evidence of physical causation or independent map validation.

Run from the project root:
    python src/validation/step31_hydrogeological_explainability.py
"""
from __future__ import annotations

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import hashlib
import importlib.metadata as package_metadata
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/models"))
sys.path.insert(0, str(ROOT / "src/validation"))
from step17_common import (CHANNEL_NAMES, PATCH_MAX, PatchScaler, crop,
                           encode_channels, extract_patches)
from spatial_cv import load_well_status, make_folds

OUT = ROOT / "outputs"
MET = OUT / "metrics"
PRED = OUT / "predictions"
CONFIG = OUT / "configs"
FIG = ROOT / "STEP31_EXPLAINABILITY_FIGURES"
IMPORTANCE_OUT = ROOT / "STEP31_FEATURE_IMPORTANCE.csv"

SEED = 3107
N_PERMUTATIONS = 5
PDP_SAMPLE_N = 256
PDP_QUANTILES = np.array([.05, .15, .25, .35, .45, .55, .65, .75, .85, .95])
INTERACTION_BIN_COUNT = 5
IG_STEPS = 24
EXPLAIN_N = 256
CHANNELS = list(CHANNEL_NAMES)
FEATURE_CHANNELS = {
    "elevation_m": [0],
    "slope_deg": [1],
    "profile_curvature": [2],
    "twi": [3],
    "drainage_density_km_per_km2": [4],
    "dist_to_drainage_m": [5],
    "dist_to_waterbody_m": [6],
    "aspect_deg": [7, 8],
}
AVAILABLE_FEATURES = list(FEATURE_CHANNELS)
MISSING_FEATURES = {
    "rainfall_time_series": "Only a rejected long-term CHIRPS climatology draft exists; it is not in the accepted feature table.",
    "soil_properties": "No verified soil layer is present in the accepted feature table.",
    "geology_lithology": "No verified geology/lithology layer is present in the accepted feature table.",
    "land_use_land_cover": "No verified LULC layer is present in the accepted feature table.",
    "ndvi": "No verified NDVI layer is present in the accepted feature table.",
    "lineament_density": "No verified lineament layer is present in the accepted feature table.",
    "distance_to_lineaments": "No verified lineament layer is present in the accepted feature table.",
}
MODEL_PATHS = {
    "RF": "models/random_forest/rf_potential_step17_final.joblib",
    "DNN": "models/dnn/dnn_potential_step17_final.keras",
    "CNN": "models/cnn/cnn_potential_step17_final.keras",
    "QI-CNN": "models/quantum_inspired/qi_cnn_potential_step17_final.keras",
}
SCALER_PATHS = {
    "DNN": "models/dnn/step17_tabular_scaler.joblib",
    "patch": "models/cnn/step17_patch_scaler.joblib",
}
INPUT_FEATURE_TABLE = ROOT / "data/processed/final_groundwater_features_v2.csv"
BOUNDARY = ROOT / "gis/boundaries/Anantapur_District_Boundary.geojson"
OOF_ALL = MET / "step17_model_comparison.csv"
OOF_PRED = PRED / "step17_oof_predictions_all.csv"
RF_FOLD_IMPORTANCE = MET / "step17_rf_feature_importance_by_fold.csv"

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def predict_keras(model, x, batch_size=2048):
    x = np.asarray(x, dtype=np.float32)
    pieces = [np.asarray(model(x[i:i+batch_size], training=False)).reshape(-1)
              for i in range(0, len(x), batch_size)]
    return np.concatenate(pieces) if pieces else np.array([], dtype=float)

def model_predict(kind, raw_point, raw_patch, models, scalers, qcfg):
    if kind == "RF":
        return models[kind].predict_proba(raw_point)[:, 1]
    if kind == "DNN":
        return predict_keras(models[kind], scalers["DNN"].transform(raw_point))
    z = scalers["patch"].transform(raw_patch)
    if kind == "CNN":
        return predict_keras(models[kind], crop(z, 9))
    qx = crop(z, int(qcfg["patch"]))[..., list(qcfg["channels"])]
    return predict_keras(models[kind], qx)

def model_feature_availability(kind, qcfg):
    selected = {f: True for f in AVAILABLE_FEATURES}
    if kind == "QI-CNN":
        selected = {f: bool(set(chs).intersection(qcfg["channels"]))
                    for f, chs in FEATURE_CHANNELS.items()}
    return selected

def permute_feature(raw_point, raw_patch, feature, indices, mode, blocks, rng):
    """Shuffle a feature (aspect sin/cos jointly), optionally within Step 17 5-km blocks."""
    channels = FEATURE_CHANNELS[feature]
    out_point = raw_point.copy()
    out_patch = raw_patch.copy()
    if mode == "global":
        groups = [np.asarray(indices, dtype=int)]
    else:
        groups = [np.asarray(indices, dtype=int)[blocks[np.asarray(indices, dtype=int)] == b]
                  for b in pd.unique(blocks[np.asarray(indices, dtype=int)])]
    for ids in groups:
        if len(ids) < 2:
            continue
        donor = rng.permutation(ids)
        for channel in channels:
            out_point[ids, channel] = raw_point[donor, channel]
            out_patch[ids, :, :, channel] = raw_patch[donor, :, :, channel]
    return out_point, out_patch

def sample_indices(w, block, n, seed):
    """Sample across spatial blocks proportionally, without upweighting the clustered DRY class."""
    rng = np.random.default_rng(seed)
    if n >= len(w):
        return np.arange(len(w))
    parts = []
    for b, ids in w.groupby(block, sort=True).indices.items():
        ids = np.asarray(ids, dtype=int)
        take = max(1, int(round(n * len(ids) / len(w))))
        take = min(take, len(ids))
        parts.extend(rng.choice(ids, take, replace=False).tolist())
    parts = np.asarray(parts, dtype=int)
    if len(parts) > n:
        parts = rng.choice(parts, n, replace=False)
    elif len(parts) < n:
        remain = np.setdiff1d(np.arange(len(w)), parts, assume_unique=False)
        parts = np.concatenate([parts, rng.choice(remain, n-len(parts), replace=False)])
    return np.sort(parts)

def explanatory_indices(w, y, n, seed):
    """Include all 25 DRY records and a random PERENNIAL sample for local maps."""
    rng = np.random.default_rng(seed)
    dry = np.flatnonzero(y == 1)
    per = np.flatnonzero(y == 0)
    nper = max(0, min(len(per), n-len(dry)))
    return np.sort(np.r_[dry, rng.choice(per, nper, replace=False)])

def feature_value(feature, raw_values, angle_deg=None):
    if feature == "aspect_deg":
        a = np.deg2rad(angle_deg)
        return np.array([np.sin(a), np.cos(a)], dtype=np.float32)
    return np.repeat(np.float32(raw_values), len(FEATURE_CHANNELS[feature]))

def set_point_feature(x, feature, value):
    out = x.copy()
    if feature == "aspect_deg":
        ang = np.deg2rad(value)
        out[:, FEATURE_CHANNELS[feature]] = np.column_stack([np.sin(ang), np.cos(ang)])
    else:
        out[:, FEATURE_CHANNELS[feature][0]] = value
    return out

def set_patch_center_feature(x, feature, value):
    out = x.copy()
    center = out.shape[1] // 2
    if feature == "aspect_deg":
        ang = np.deg2rad(value)
        out[:, center, center, 7] = np.sin(ang)
        out[:, center, center, 8] = np.cos(ang)
    else:
        out[:, center, center, FEATURE_CHANNELS[feature][0]] = value
    return out

def pdp_grid(w, feature):
    if feature == "aspect_deg":
        return np.arange(0, 360, 30, dtype=float)
    vals = pd.to_numeric(w[feature], errors="coerce").dropna().to_numpy()
    return np.unique(np.quantile(vals, PDP_QUANTILES))

def compute_pdp(w, pdp_idx, raw_point, raw_patch, y, models, scalers, qcfg, availability):
    rows = []
    sample_xp = raw_patch[pdp_idx]
    sample_xc = raw_point[pdp_idx]
    sample_w = w.iloc[pdp_idx]
    for feature in AVAILABLE_FEATURES:
        grid = pdp_grid(w, feature)
        for kind in MODEL_PATHS:
            if not availability[kind][feature]:
                continue
            for val in grid:
                xp = set_patch_center_feature(sample_xp, feature, val)
                xc = set_point_feature(sample_xc, feature, val)
                pp = model_predict(kind, xc, xp, models, scalers, qcfg)
                rows.append({"model":kind,"feature":feature,"grid_value":float(val),
                    "mean_p_dry":float(np.mean(pp)),"sd_p_dry":float(np.std(pp)),
                    "n_background":int(len(pdp_idx)),"background":"spatially proportionate sample of observed well locations",
                    "feature_intervention":"replace point input or patch centre only; keep other inputs fixed",
                    "extrapolation_guard":"grid limited to observed 5th-95th percentiles; aspect uses full circular range"})
    return pd.DataFrame(rows)

def support_bins(x, n_bins=5):
    """Observed quantile bins, counts, and within-bin medians for support-aware interactions."""
    x=np.asarray(x,dtype=float)
    cut=np.unique(np.quantile(x,np.linspace(0,1,n_bins+1)))
    if len(cut)<3:
        return np.zeros(len(x),dtype=int),np.array([len(x)]),np.array([float(np.median(x))])
    bins=np.clip(np.searchsorted(cut[1:-1],x,side="right"),0,len(cut)-2)
    counts=np.bincount(bins,minlength=len(cut)-1)
    reps=np.array([float(np.median(x[bins==i])) for i in range(len(counts))])
    return bins,counts,reps

def compute_interactions(w, pdp_idx, raw_point, raw_patch, models, scalers, qcfg, availability):
    pairs=[("dist_to_waterbody_m","elevation_m"),("dist_to_waterbody_m","twi"),("elevation_m","twi")]
    rows=[]
    xc=raw_point[pdp_idx];xp=raw_patch[pdp_idx]
    bw=w.iloc[pdp_idx]
    for fa,fb in pairs:
        ai,ac,ga=support_bins(bw[fa].to_numpy(float),INTERACTION_BIN_COUNT)
        bi,bc,gb=support_bins(bw[fb].to_numpy(float),INTERACTION_BIN_COUNT)
        for kind in MODEL_PATHS:
            if not (availability[kind][fa] and availability[kind][fb]):
                continue
            base=float(model_predict(kind,xc,xp,models,scalers,qcfg).mean())
            pa=[]
            for a in ga:
                xa=set_point_feature(xc,fa,a);xpa=set_patch_center_feature(xp,fa,a)
                pa.append(float(model_predict(kind,xa,xpa,models,scalers,qcfg).mean()))
            pb=[]
            for b in gb:
                xb=set_point_feature(xc,fb,b);xpb=set_patch_center_feature(xp,fb,b)
                pb.append(float(model_predict(kind,xb,xpb,models,scalers,qcfg).mean()))
            for i,a in enumerate(ga):
                for j,b in enumerate(gb):
                    xab=set_point_feature(set_point_feature(xc,fa,a),fb,b)
                    xpab=set_patch_center_feature(set_patch_center_feature(xp,fa,a),fb,b)
                    joint=float(model_predict(kind,xab,xpab,models,scalers,qcfg).mean())
                    ncell=int(np.sum((ai==i)&(bi==j)))
                    supported=ncell>=5
                    nonadd=joint-pa[i]-pb[j]+base
                    rows.append({"model":kind,"feature_a":fa,"feature_b":fb,
                        "grid_a":float(a),"grid_b":float(b),"mean_p_dry":joint,
                        "nonadditive_interaction":float(nonadd),"support_count":ncell,
                        "supported_cell":supported,"background_n":int(len(pdp_idx)),
                        "interpretation":"Two-way partial-dependence non-additivity diagnostic; unsupported covariate combinations masked in figures."})
    return pd.DataFrame(rows)

def integrated_gradients(model, x, steps=IG_STEPS, batch_size=128):
    """Integrated gradients from the zero-scaled (training median) patch baseline."""
    x=np.asarray(x,dtype=np.float32);out=np.zeros_like(x,dtype=np.float32)
    alphas=np.linspace(0,1,steps,dtype=np.float32)
    for start in range(0,len(x),batch_size):
        xb=x[start:start+batch_size]
        accum=np.zeros_like(xb,dtype=np.float32)
        for alpha in alphas:
            z=tf.convert_to_tensor(xb*alpha)
            with tf.GradientTape() as tape:
                tape.watch(z);p=model(z,training=False)
                score=tf.reduce_sum(p)
            grad=tape.gradient(score,z)
            accum+=grad.numpy()
        out[start:start+len(xb)]=xb*(accum/steps)
    return out

def grouped_channel_scores(channel_values):
    out={}
    for feature,chs in FEATURE_CHANNELS.items():
        out[feature]=np.sum(channel_values[...,chs],axis=-1)
    return out

def compute_shap_and_patch_attributions(w,y,Xc,Xp,Zc,Zp,models,scalers,qcfg,availability,seed):
    import_idx=explanatory_indices(w,y,EXPLAIN_N,seed)
    rows=[];local_parts=[];shap_data={}
    # Tree SHAP: exact feature contributions from the saved RF; no model fitting.
    expl=shap.TreeExplainer(models["RF"])
    rf_sv=expl.shap_values(Xc)
    if isinstance(rf_sv,list):rf_sv=rf_sv[1]
    elif np.asarray(rf_sv).ndim==3:rf_sv=np.asarray(rf_sv)[:,:,1]
    rf_sv=np.asarray(rf_sv)
    shap_data["RF"]={"values":rf_sv,"indices":np.arange(len(w)),"method":"TreeSHAP"}
    # DNN Kernel/Permutation SHAP: nine features, 512 spatially distributed point cases.
    bg_idx=np.random.default_rng(seed+11).choice(len(w),size=min(64,len(w)),replace=False)
    def dnn_raw_predict(a):
        a=np.asarray(a,dtype=np.float32)
        return predict_keras(models["DNN"],scalers["DNN"].transform(a))
    masker=shap.maskers.Independent(Xc[bg_idx])
    dnn_expl=shap.PermutationExplainer(dnn_raw_predict,masker,feature_names=CHANNELS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dnn_sv=dnn_expl.shap_values(Xc[import_idx],npermutations=3,silent=True)
    dnn_sv=np.asarray(dnn_sv)
    if dnn_sv.ndim==3:dnn_sv=dnn_sv[...,0]
    shap_data["DNN"]={"values":dnn_sv,"indices":import_idx,"method":"PermutationSHAP"}
    # Save model-specific SHAP aggregates. Aspect's sin/cos contributions are combined.
    for kind,entry in shap_data.items():
        vals=entry["values"];ids=entry["indices"];ws=w.iloc[ids]
        agg=grouped_channel_scores(vals)
        for feature,local in agg.items():
            per=np.abs(local)
            if kind=="DNN":
                yy=y[ids];dry=yy==1;pern=yy==0
                dry_mean=float(np.mean(per[dry])) if dry.any() else np.nan
                per_mean=float(np.mean(per[pern])) if pern.any() else np.nan
                weighted=(dry_mean*float(np.mean(y)) + per_mean*(1-float(np.mean(y)))) if np.isfinite(dry_mean) else per_mean
            else:
                dry_mean=float(np.mean(per[y[ids]==1])) if np.any(y[ids]==1) else np.nan
                per_mean=float(np.mean(per[y[ids]==0])) if np.any(y[ids]==0) else np.nan
                weighted=float(np.mean(per))
            rows.append({"model":kind,"feature":feature,"method":"mean_absolute_shap_output_effect",
                "importance_value":weighted,"importance_sd":float(np.std(per)),
                "unit":"absolute change in P(DRY)","n":int(len(ids)),
                "scope":"final saved model; RF all wells, DNN stratified local-explanation sample with prevalence-weighted global summary",
                "notes":entry["method"]+"; association with the fitted well-status proxy, not causation"})
        local_p=model_predict(kind,Xc[ids],Xp[ids],models,scalers,qcfg)
        for j,idx in enumerate(ids):
            rec={"sample_id":w.iloc[idx].sample_id,"latitude":float(w.iloc[idx].latitude),
                "longitude":float(w.iloc[idx].longitude),"x_utm":float(w.iloc[idx].x_utm),
                "y_utm":float(w.iloc[idx].y_utm),"y_dry":int(y[idx]),"model":kind,
                "method":entry["method"],"p_dry":float(local_p[j])}
            for f,v in agg.items():rec[f]=float(v[j])
            local_parts.append(rec)
    # CNN/QI-CNN use spatial patches; integrated gradients and channel occlusion are more interpretable than flattening a high-dimensional SHAP masker.
    local_models={"CNN":crop(Zp,9),"QI-CNN":crop(Zp,int(qcfg["patch"]))[...,list(qcfg["channels"])]}
    channel_names_by_model={
        "CNN":CHANNELS,
        "QI-CNN":[CHANNELS[i] for i in qcfg["channels"]]}
    for kind,xall in local_models.items():
        model_channels=channel_names_by_model[kind]
        xsel=xall[import_idx]
        local_p=model_predict(kind,Xc[import_idx],Xp[import_idx],models,scalers,qcfg)
        ig=integrated_gradients(models[kind],xsel)
        channel_summary=np.mean(np.abs(ig).sum(axis=(1,2)),axis=0)
        for feature,chs in FEATURE_CHANNELS.items():
            selected=[model_channels.index(CHANNELS[c]) for c in chs if CHANNELS[c] in model_channels]
            if not selected:
                continue
            local_signed=ig[:,:,:,selected].sum(axis=(1,2,3))
            rows.append({"model":kind,"feature":feature,"method":"integrated_gradients_mean_abs_patch_attribution",
                "importance_value":float(np.mean(np.abs(local_signed))),"importance_sd":float(np.std(np.abs(local_signed))),
                "unit":"absolute change in P(DRY) allocated across patch","n":int(len(import_idx)),
                "scope":"final saved representative model; stratified spatial explanation sample",
                "notes":f"zero-scaled median baseline; {IG_STEPS} steps; not a physical intervention"})
            # Merge local patch attributions into the explanation table created above.
            for j,idx in enumerate(import_idx):
                rec={"sample_id":w.iloc[idx].sample_id,"latitude":float(w.iloc[idx].latitude),
                    "longitude":float(w.iloc[idx].longitude),"x_utm":float(w.iloc[idx].x_utm),
                    "y_utm":float(w.iloc[idx].y_utm),"y_dry":int(y[idx]),"model":kind,
                    "method":"IntegratedGradients","p_dry":float(local_p[j]),
                    feature:float(local_signed[j])}
                local_parts.append(rec)
        # Occlusion: zero-scaled training median for one full patch channel at a time.
        base_p=predict_keras(models[kind],xall)
        for feature,chs in FEATURE_CHANNELS.items():
            selected=[model_channels.index(CHANNELS[c]) for c in chs if CHANNELS[c] in model_channels]
            if not selected:continue
            xo=xall.copy();xo[...,selected]=0
            po=predict_keras(models[kind],xo)
            delta=np.abs(po-base_p)
            rows.append({"model":kind,"feature":feature,"method":"full_patch_channel_occlusion_mean_abs_delta",
                "importance_value":float(delta.mean()),"importance_sd":float(delta.std()),
                "unit":"absolute change in P(DRY)","n":int(len(delta)),
                "scope":"final saved representative model; all 6,076 labelled locations",
                "notes":"Entire selected feature channel(s) set to scaled median zero; sensitivity, not causal effect"})
    return pd.DataFrame(rows),pd.DataFrame(local_parts),shap_data,import_idx

def plot_shap(shap_data,Xc,import_idx):
    FIG.mkdir(parents=True,exist_ok=True)
    shap.summary_plot(shap_data["RF"]["values"],Xc,feature_names=CHANNELS,show=False,max_display=9)
    plt.title("RF TreeSHAP — P(DRY)",fontsize=12,pad=12)
    plt.tight_layout();plt.savefig(FIG/"step31_rf_shap_summary.png",dpi=180,bbox_inches="tight");plt.close()
    shap.summary_plot(shap_data["DNN"]["values"],Xc[import_idx],feature_names=CHANNELS,show=False,max_display=9)
    plt.title("DNN Permutation SHAP — P(DRY)",fontsize=12,pad=12)
    plt.tight_layout();plt.savefig(FIG/"step31_dnn_shap_summary.png",dpi=180,bbox_inches="tight");plt.close()

def plot_permutation(pfi):
    f=pfi[pfi.method.isin(["global_final_model_in_sample_AP_drop","within_5km_block_final_model_in_sample_AP_drop"])]
    features=[x for x in AVAILABLE_FEATURES]
    fig,axs=plt.subplots(4,2,figsize=(14,15),sharex="col")
    colors={"global_final_model_in_sample_AP_drop":"#c44e52","within_5km_block_final_model_in_sample_AP_drop":"#4c72b0"}
    for i,model in enumerate(MODEL_PATHS):
        for j,method in enumerate(["global_final_model_in_sample_AP_drop","within_5km_block_final_model_in_sample_AP_drop"]):
            ax=axs[i,j];g=f[(f.model==model)&(f.method==method)].set_index("feature")
            g=g.reindex(features).dropna(subset=["importance_value"])
            if len(g):
                g=g.sort_values("importance_value")
                ax.barh(g.index,g.importance_value,xerr=g.importance_sd,color=colors[method],alpha=.82)
            ax.axvline(0,color="black",lw=.7);ax.grid(axis="x",alpha=.2)
            ax.set_title(f"{model}: "+("global shuffle" if j==0 else "within 5-km blocks"))
            if j==0:ax.set_ylabel("Feature")
            if i==3:ax.set_xlabel("In-sample DRY AP drop after permutation")
    fig.suptitle("Saved-model permutation importance (fitted-sample diagnostic; not held-out skill)",y=1.01)
    fig.tight_layout();fig.savefig(FIG/"step31_permutation_importance.png",dpi=180,bbox_inches="tight");plt.close(fig)

def plot_pdp(pdp):
    features=AVAILABLE_FEATURES
    fig,axs=plt.subplots(4,2,figsize=(14,16))
    colors={"RF":"#4c72b0","DNN":"#dd8452","CNN":"#55a868","QI-CNN":"#c44e52"}
    for ax,feature in zip(axs.ravel(),features):
        g=pdp[pdp.feature.eq(feature)]
        for model in MODEL_PATHS:
            q=g[g.model.eq(model)].sort_values("grid_value")
            if len(q):ax.plot(q.grid_value,q.mean_p_dry,marker="o",ms=3,label=model,color=colors[model])
        ax.set_title(feature);ax.set_ylabel("Mean model score P(DRY)")
        ax.grid(alpha=.22)
    for ax in axs[-1,:]:ax.set_xlabel("Observed feature value")
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=4,bbox_to_anchor=(.5,1.01))
    fig.suptitle("One-way partial dependence at observed well locations",y=1.04)
    fig.tight_layout();fig.savefig(FIG/"step31_partial_dependence.png",dpi=180,bbox_inches="tight");plt.close(fig)

def plot_interactions(inter):
    pairs=[("dist_to_waterbody_m","elevation_m"),("dist_to_waterbody_m","twi"),("elevation_m","twi")]
    fig,axs=plt.subplots(len(pairs),4,figsize=(19,11),squeeze=False)
    supported=inter.loc[inter.supported_cell,"nonadditive_interaction"].dropna()
    maxabs=float(np.nanquantile(np.abs(supported),.95)) if len(supported) else 1e-6
    maxabs=max(float(maxabs),1e-6)
    last_im=None
    for r,(fa,fb) in enumerate(pairs):
        for c,model in enumerate(MODEL_PATHS):
            ax=axs[r,c];g=inter[(inter.model==model)&(inter.feature_a==fa)&(inter.feature_b==fb)&inter.supported_cell]
            if len(g):
                a=sorted(g.grid_a.unique());b=sorted(g.grid_b.unique())
                mat=np.full((len(a),len(b)),np.nan)
                for _,q in g.iterrows():mat[a.index(q.grid_a),b.index(q.grid_b)]=q.nonadditive_interaction
                last_im=ax.imshow(mat,origin="lower",aspect="auto",cmap="coolwarm",vmin=-maxabs,vmax=maxabs)
                ax.set_xticks(range(len(b)));ax.set_xticklabels([f"{v:.2g}" for v in b],rotation=35,ha="right",fontsize=7)
                ax.set_yticks(range(len(a)));ax.set_yticklabels([f"{v:.2g}" for v in a],fontsize=7)
            else:
                ax.text(.5,.5,"No supported cells",ha="center",va="center",transform=ax.transAxes,fontsize=8)
            if r==0:ax.set_title(model,fontsize=10,pad=8)
            if c==0:ax.set_ylabel(f"{fa}\nobserved-bin median",fontsize=8)
            if r==len(pairs)-1:ax.set_xlabel(f"{fb}\nobserved-bin median",fontsize=8)
    fig.suptitle("Supported two-way response interaction diagnostics",fontsize=14,y=.99)
    fig.subplots_adjust(left=.11,right=.93,bottom=.09,top=.92,wspace=.28,hspace=.38)
    if last_im is not None:
        cax=fig.add_axes([.95,.19,.015,.64])
        fig.colorbar(last_im,cax=cax,label="Non-additive change in P(DRY)")
    fig.savefig(FIG/"step31_interaction_surfaces.png",dpi=180,bbox_inches="tight");plt.close(fig)

def plot_spatial(local,boundary):
    models=["RF","DNN","CNN","QI-CNN"];features=["dist_to_waterbody_m","elevation_m"]
    fig,axs=plt.subplots(2,4,figsize=(19,10),constrained_layout=True)
    b=boundary.to_crs(32643).copy()
    b.geometry=b.geometry.scale(xfact=0.001,yfact=0.001,origin=(0,0))
    for r,feature in enumerate(features):
        vals=[]
        for model in models:
            q=local[(local.model==model)&local[feature].notna()]
            if len(q):vals.extend(np.abs(q[feature]).tolist())
        lim=float(np.quantile(vals,.98)) if vals else 1.0
        lim=max(lim,1e-8)
        for c,model in enumerate(models):
            ax=axs[r,c];q=local[(local.model==model)&local[feature].notna()]
            b.boundary.plot(ax=ax,color="#555555",linewidth=.55)
            if len(q):
                sc=ax.scatter(q.x_utm/1000,q.y_utm/1000,c=q[feature],cmap="coolwarm",
                    vmin=-lim,vmax=lim,s=7,alpha=.8,linewidths=0)
                dry=q[q.y_dry.eq(1)]
                ax.scatter(dry.x_utm/1000,dry.y_utm/1000,marker="^",s=28,
                    facecolors="none",edgecolors="black",linewidths=.7,label="DRY proxy")
                fig.colorbar(sc,ax=ax,shrink=.72,label="Signed attribution in P(DRY) units")
            ax.set_title(f"{model}: {feature}")
            ax.set_xlabel("Easting (km, EPSG:32643)");ax.set_ylabel("Northing (km)")
            ax.grid(alpha=.15)
    fig.suptitle("Point explanations at labelled well locations; no spatial interpolation")
    fig.savefig(FIG/"step31_spatial_explanation_maps.png",dpi=180);plt.close(fig)

def plot_patch_importance(pfi):
    methods=["integrated_gradients_mean_abs_patch_attribution","full_patch_channel_occlusion_mean_abs_delta"]
    fig,axs=plt.subplots(1,2,figsize=(13,6))
    colors={"CNN":"#55a868","QI-CNN":"#c44e52"}
    for ax,method in zip(axs,methods):
        g=pfi[pfi.method.eq(method)]
        for model in ["CNN","QI-CNN"]:
            q=g[g.model.eq(model)].sort_values("importance_value")
            if len(q):ax.barh(q.feature,q.importance_value,label=model,color=colors[model],alpha=.75)
        ax.set_title("Integrated gradients" if "integrated" in method else "Full-channel occlusion")
        ax.set_xlabel("Model response attribution / change");ax.grid(axis="x",alpha=.2);ax.legend()
    fig.suptitle("Patch-model explanations on the saved CNN and QI-CNN")
    fig.tight_layout();fig.savefig(FIG/"step31_patch_model_attributions.png",dpi=180);plt.close(fig)

def plot_location_diagnostics(oof_metrics,pfi):
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    a=oof_metrics.sort_values("pr_auc_dry")
    axs[0].barh(a.model,a.pr_auc_dry,color=["#8172b2" if m=="Location-only RF" else "#4c72b0" for m in a.model])
    axs[0].set_xlabel("Held-out OOF DRY average precision");axs[0].set_title("Existing Step 17 spatial OOF predictions")
    axs[0].grid(axis="x",alpha=.2)
    g=pfi[(pfi.feature=="dist_to_waterbody_m")&pfi.method.isin([
        "global_final_model_in_sample_AP_drop","within_5km_block_final_model_in_sample_AP_drop"])]
    for mode,color in [("global_final_model_in_sample_AP_drop","#c44e52"),
                       ("within_5km_block_final_model_in_sample_AP_drop","#4c72b0")]:
        q=g[g.method.eq(mode)].set_index("model").reindex(list(MODEL_PATHS))
        axs[1].plot(q.index,q.importance_value,marker="o",label="global shuffle" if mode.startswith("global") else "within 5-km blocks",color=color)
    axs[1].axhline(0,color="black",lw=.7);axs[1].set_ylabel("In-sample DRY AP drop")
    axs[1].set_title("Distance-to-waterbody reliance")
    axs[1].grid(alpha=.2);axs[1].legend()
    fig.suptitle("Spatial-label clustering and location-proxy diagnostic")
    fig.tight_layout();fig.savefig(FIG/"step31_location_effect_diagnostics.png",dpi=180);plt.close(fig)

def main():
    for d in [MET,PRED,CONFIG,FIG]:d.mkdir(parents=True,exist_ok=True)
    print("Step 31: loading verified data and saved models",flush=True)
    tf.keras.utils.set_random_seed(SEED)
    w=load_well_status();y=w.y.to_numpy(dtype=int)
    if len(w)!=6076 or int(y.sum())!=25:raise ValueError("Unexpected well-status cohort; verify the accepted feature table.")
    fold,block,split=make_folds(w)
    P,C,rc=extract_patches(w)
    Xp=encode_channels(P);Xc=encode_channels(C)
    models={
        "RF":joblib.load(ROOT/MODEL_PATHS["RF"]),
        "DNN":tf.keras.models.load_model(ROOT/MODEL_PATHS["DNN"],compile=False),
        "CNN":tf.keras.models.load_model(ROOT/MODEL_PATHS["CNN"],compile=False),
        "QI-CNN":tf.keras.models.load_model(ROOT/MODEL_PATHS["QI-CNN"],compile=False)}
    scalers={"DNN":joblib.load(ROOT/SCALER_PATHS["DNN"]),
             "patch":joblib.load(ROOT/SCALER_PATHS["patch"])}
    qcfg=json.loads((ROOT/"models/quantum_inspired/qi_cnn_selected_config.json").read_text(encoding="utf-8"))["config"]
    qcfg["channels"]=list(qcfg["channels"])
    for name,model in models.items():
        expected={"RF":9,"DNN":(9,),"CNN":(9,9,9),"QI-CNN":(int(qcfg["patch"]),int(qcfg["patch"]),len(qcfg["channels"]))}[name]
        if name=="RF" and getattr(model,"n_features_in_",None)!=expected:raise ValueError("RF input feature count changed.")
        if name!="RF":
            ish=tuple(model.input_shape[1:])
            if ish!=expected:raise ValueError(f"{name} input shape {ish} != saved configuration {expected}")
    availability={k:model_feature_availability(k,qcfg) for k in MODEL_PATHS}
    probs={}
    for kind in MODEL_PATHS:probs[kind]=model_predict(kind,Xc,Xp,models,scalers,qcfg)
    print("Step 31: saved model inputs verified; starting permutation diagnostics",flush=True)
    for k,p in probs.items():
        if len(p)!=len(w) or not np.isfinite(p).all() or (p.min()<0) or (p.max()>1):
            raise ValueError(f"Invalid P(DRY) predictions from saved {k} model.")
    # Check the exact sample ordering and target against the existing saved spatial OOF output.
    oof=pd.read_csv(OOF_PRED)
    if not np.array_equal(oof.sample_id.astype(str).to_numpy(),w.sample_id.astype(str).to_numpy()):
        raise ValueError("Current feature table and saved Step 17 OOF rows are not aligned.")
    if not np.array_equal(oof.y_dry.to_numpy(dtype=int),y):
        raise ValueError("Target orientation differs from the saved Step 17 OOF results.")
    baseline_ap={k:float(average_precision_score(y,p)) for k,p in probs.items()}
    # Final-model permutation sensitivity: global and 5-km-block-constrained shuffles.
    pfi_rows=[]
    _,block_inverse,block_counts=np.unique(block,return_inverse=True,return_counts=True)
    within_block_support=float(np.mean(block_counts[block_inverse]>1))
    for kind in MODEL_PATHS:
        selected=availability[kind]
        for feature in AVAILABLE_FEATURES:
            if not selected[feature]:
                pfi_rows.append({"model":kind,"feature":feature,"method":"selected_model_feature_status",
                    "importance_value":np.nan,"importance_sd":np.nan,"unit":"","n":len(w),
                    "scope":"saved model input audit","notes":"Feature is present in the stack but absent from the QIEA-selected channel mask."})
                continue
            for mode in ["global","within_5km_block"]:
                apdrops=[];predchanges=[];peraps=[]
                for rep in range(N_PERMUTATIONS):
                    rng=np.random.default_rng(SEED+100*rep+len(feature)+len(kind))
                    xp,xx=permute_feature(Xc,Xp,feature,np.arange(len(w)),mode,block,rng)
                    pp=model_predict(kind,xp,xx,models,scalers,qcfg)
                    peraps.append(float(average_precision_score(y,pp)))
                    apdrops.append(baseline_ap[kind]-peraps[-1])
                    predchanges.append(float(np.mean(np.abs(pp-probs[kind]))))
                label="global_final_model_in_sample_AP_drop" if mode=="global" else "within_5km_block_final_model_in_sample_AP_drop"
                support=within_block_support
                pfi_rows.append({"model":kind,"feature":feature,"method":label,
                    "importance_value":float(np.mean(apdrops)),"importance_sd":float(np.std(apdrops,ddof=1)),
                    "unit":"in-sample DRY average-precision drop","n":int(len(w)),
                    "scope":"final saved model scored on its full fitting cohort; descriptive, not held-out importance",
                    "baseline_ap":baseline_ap[kind],"permuted_ap_mean":float(np.mean(peraps)),
                    "mean_abs_p_dry_change":float(np.mean(predchanges)),
                    "within_block_permutable_row_fraction":support if mode=="within_5km_block" else 1.0,
                    "notes":"Negative importance means the permuted input increased in-sample AP; spatially constrained shuffle tests within-block dependence only."})
                pfi_rows.append({"model":kind,"feature":feature,"method":("global_mean_abs_delta_p_dry" if mode=="global" else "within_5km_block_mean_abs_delta_p_dry"),
                    "importance_value":float(np.mean(predchanges)),"importance_sd":float(np.std(predchanges,ddof=1)),
                    "unit":"mean absolute change in model P(DRY)","n":int(len(w)),
                    "scope":"prediction-response sensitivity; no labels used in this metric",
                    "baseline_ap":baseline_ap[kind],"permuted_ap_mean":float(np.mean(peraps)),
                    "mean_abs_p_dry_change":float(np.mean(predchanges)),
                    "within_block_permutable_row_fraction":support if mode=="within_5km_block" else 1.0,
                    "notes":"Full fitted model; response sensitivity, not out-of-sample predictive skill."})
    # Existing RF held-out permutation evidence from identical Step 17 spatial folds.
    rf_held=pd.read_csv(RF_FOLD_IMPORTANCE)
    for feature,g in rf_held.groupby("feature"):
        pfi_rows.append({"model":"RF","feature":feature,"method":"step17_spatial_oof_heldout_permutation_pr_auc_drop",
            "importance_value":float(g.permutation_pr_auc_drop.mean()),"importance_sd":float(g.permutation_pr_auc_drop.std(ddof=1)),
            "unit":"held-out spatial-fold DRY PR-AUC drop","n":int(g.fold.nunique()),
            "scope":"existing fold-specific Step 17 RF permutation results",
            "notes":"Reused saved outer-fold measurements; this is the held-out reference. Other final saved models do not have fold-specific perturbation scores."})
    # Permutation/TreeSHAP/DNN SHAP and patch-model explanations.
    print("Step 31: permutation diagnostics complete; calculating SHAP and patch explanations",flush=True)
    shap_rows,local,shap_data,explain_idx=compute_shap_and_patch_attributions(
        w,y,Xc,Xp,scalers["DNN"].transform(Xc),scalers["patch"].transform(Xp),models,scalers,qcfg,availability,SEED)
    pfi_rows.extend(shap_rows.to_dict("records"))
    # One-dimensional partial dependence and two-way non-additivity diagnostics.
    print("Step 31: local explanations complete; calculating response curves and interactions",flush=True)
    pdp_idx=sample_indices(w,block,PDP_SAMPLE_N,SEED+3)
    pdp=compute_pdp(w,pdp_idx,Xc,Xp,y,models,scalers,qcfg,availability)
    interactions=compute_interactions(w,pdp_idx,Xc,Xp,models,scalers,qcfg,availability)
    # Add one feature row for each unavailable environmental/hydrogeological layer.
    for f,note in MISSING_FEATURES.items():
        pfi_rows.append({"model":"All models","feature":f,"method":"data_availability",
            "importance_value":np.nan,"importance_sd":np.nan,"unit":"","n":0,
            "scope":"accepted Step 17 feature table","notes":note})
    pfi=pd.DataFrame(pfi_rows)
    pfi["ranking"]=np.nan
    mask=pfi.importance_value.notna()
    pfi.loc[mask,"ranking"]=pfi.loc[mask].groupby(["model","method"]).importance_value.rank(ascending=False,method="min")
    pfi.to_csv(IMPORTANCE_OUT,index=False,float_format="%.9g")
    pdp.to_csv(MET/"step31_partial_dependence.csv",index=False,float_format="%.9g")
    interactions.to_csv(MET/"step31_interaction_grid.csv",index=False,float_format="%.9g")
    local.to_csv(PRED/"step31_local_attributions.csv",index=False,float_format="%.9g")
    # Existing OOF context (not mixed with in-sample explanation metrics).
    print("Step 31: response curves complete; writing tables and figures",flush=True)
    oof_rows=[]
    for label,col in [("RF","rf"),("DNN","dnn"),("CNN","cnn"),("QI-CNN","qi_cnn"),("Location-only RF","location_only_rf")]:
        p=oof[col].to_numpy(float);ok=np.isfinite(p)
        oof_rows.append({"model":label,"n_oof":int(ok.sum()),
            "pr_auc_dry":float(average_precision_score(y[ok],p[ok])),
            "roc_auc":float(roc_auc_score(y[ok],p[ok]))})
    oof_metrics=pd.DataFrame(oof_rows)
    oof_metrics.to_csv(MET/"step31_existing_oof_context.csv",index=False,float_format="%.9g")
    # Model and input audit with hashes, cohort, mappings and explicit limitations.
    model_audit={}
    for kind,path in MODEL_PATHS.items():
        model_audit[kind]={"path":path,"sha256":sha256(ROOT/path),
            "input_feature_mask":([CHANNELS[i] for i in qcfg["channels"]] if kind=="QI-CNN" else CHANNELS),
            "saved_input_shape":list(models[kind].input_shape[1:]) if kind!="RF" else int(models[kind].n_features_in_),
            "baseline_in_sample_pr_auc_dry":baseline_ap[kind],"min_p_dry":float(probs[kind].min()),
            "max_p_dry":float(probs[kind].max())}
    model_audit["RF"]["serialized_scikit_learn_version"]="1.8.0 (unpickle warning)"
    config={
        "step":31,"status":"analysis complete; no models retrained",
        "target":"P(DRY) from the PERENNIAL/DRY well-status proxy; final potential score is 1-P(DRY)",
        "n_observations":int(len(w)),"perennial_count":int((y==0).sum()),"dry_count":int((y==1).sum()),
        "input_table_sha256":sha256(INPUT_FEATURE_TABLE),"models":model_audit,
        "saved_oof_file_sha256":sha256(OOF_PRED),"spatial_partition":"existing 5-km Step 17 spatial blocks; within-block permutation only",
        "permutation_repeats":N_PERMUTATIONS,"seed":SEED,"pdp_background_n":int(len(pdp_idx)),
        "pdp_background_dry_count":int(y[pdp_idx].sum()),
        "interaction_bin_count":INTERACTION_BIN_COUNT,
        "interaction_grid":"medians of five observed quantile bins; support thresholds are counted on the PDP background",
        "pdp_quantiles":PDP_QUANTILES.tolist(),"shap_background_n":64,
        "integrated_gradients_steps":IG_STEPS,
        "explanation_sample_n":int(len(explain_idx)),"explanation_sample_dry":int(y[explain_idx].sum()),
        "methods":{"RF":"TreeSHAP, global and within-block permutation, center-point PDP, two-way PDP",
            "DNN":"PermutationSHAP on stratified explanation sample, global and within-block permutation, center-point PDP, two-way PDP",
            "CNN":"Patch-channel occlusion and integrated gradients; point-centre PDP; two-way PDP",
            "QI-CNN":"Patch-channel occlusion and integrated gradients using the saved QIEA-selected mask; point-centre PDP; two-way PDP"},
        "unavailable_features":MISSING_FEATURES,
        "runtime_versions":{"python":sys.version.split()[0],
            "scikit_learn":package_metadata.version("scikit-learn"),
            "numpy":package_metadata.version("numpy"),"pandas":package_metadata.version("pandas"),
            "shap":package_metadata.version("shap"),"tensorflow":tf.__version__},
        "limitations":["All saved Step 17 final models were fitted on the full 6,076-label cohort; final-model AP permutation drops are in-sample diagnostics.",
            "Only RF has a saved held-out feature-permutation result; there are no fold-specific model weights for comparable held-out explanations across all four architectures.",
            "The 25 DRY labels are spatially clustered; location-only RF has an existing spatial OOF AP near 0.98.",
            "No causal interpretation, quantum advantage, missing-layer imputation or groundwater-vulnerability objective is used.",
            "Spatial explanation maps show values only at sampled labelled wells; no attribution interpolation is performed."]}
    (CONFIG/"step31_explainability_protocol.json").write_text(json.dumps(config,indent=2,allow_nan=False,default=lambda z:float(z)),encoding="utf-8")
    (MET/"step31_model_input_audit.json").write_text(json.dumps({
        "feature_table_sha256":config["input_table_sha256"],"n_wells":int(len(w)),
        "y_dry_count":int(y.sum()),"oof_alignment_verified":True,
        "model_files_loaded":model_audit,"oof_context":oof_metrics.to_dict("records"),
        "selected_feature_availability":availability,"missing_feature_layers":MISSING_FEATURES,
        "saved_models_retrained":False,"existing_model_outputs_modified":False},indent=2,allow_nan=False,default=lambda z:float(z)),encoding="utf-8")
    # Figures and machine-readable outputs.
    plot_shap(shap_data,Xc,explain_idx)
    plot_permutation(pfi)
    plot_pdp(pdp)
    plot_interactions(interactions)
    boundary=gpd.read_file(BOUNDARY)
    plot_spatial(local,boundary)
    plot_patch_importance(pfi)
    plot_location_diagnostics(oof_metrics,pfi)
    print(json.dumps({"n_wells":len(w),"class_counts":pd.Series(y).value_counts().to_dict(),
        "in_sample_pr_auc":baseline_ap,"existing_oof":oof_metrics.to_dict("records"),
        "pfi_rows":len(pfi),"pdp_rows":len(pdp),"interaction_rows":len(interactions),
        "local_attribution_rows":len(local),"figures":[p.name for p in FIG.glob("*.png")]},indent=2,default=str))

if __name__=="__main__":
    main()
