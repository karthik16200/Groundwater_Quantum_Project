"""Step 32 uncertainty/robustness analysis using verified existing project outputs."""
from __future__ import annotations
import hashlib, json, shutil, sys, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"src/models"),str(ROOT/"src/validation")]
from step17_common import STACK, BAND_NAMES, PatchScaler, crop, encode_channels, extract_patches
from spatial_cv import load_well_status, make_folds
OUT=ROOT/"outputs"; PRED=OUT/"predictions"; MET=OUT/"metrics"
FIG=OUT/"figures/step32_uncertainty_robustness"; MAP=OUT/"maps/step32"; CFG=OUT/"configs"
SEED=3201; N_BOOT=2000
MODELS=["rf","dnn","cnn","qi_cnn"]; LABELS={"rf":"RF","dnn":"DNN","cnn":"CNN","qi_cnn":"QI-CNN"}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def metrics(y,p):
    y=np.asarray(y,int); p=np.clip(np.asarray(p,float),0,1); prevalence=float(y.mean())
    bs=float(brier_score_loss(y,p))
    return {"n":len(y),"dry_n":int(y.sum()),"dry_prevalence":prevalence,
            "roc_auc":float(roc_auc_score(y,p)) if 0<y.sum()<len(y) else np.nan,
            "pr_auc_dry":float(average_precision_score(y,p)) if y.sum() else np.nan,
            "brier_score":bs,
            "brier_skill_vs_prevalence":float(1-bs/(prevalence*(1-prevalence))) if 0<prevalence<1 else np.nan}

def bin_ids(p,edges): return np.clip(np.digitize(p,edges[1:-1]),0,len(edges)-2)
def ece(y,p,edges):
    bi=bin_ids(p,edges); out=0.
    for b in range(len(edges)-1):
        m=bi==b
        if m.any(): out+=m.mean()*abs(float(y[m].mean()-p[m].mean()))
    return float(out)

def cluster_bootstrap(y,p,blocks,edges,n=N_BOOT,seed=SEED):
    blocks=np.asarray(blocks).astype(str); uniq=pd.unique(blocks)
    groups={b:np.flatnonzero(blocks==b) for b in uniq}; rng=np.random.default_rng(seed)
    values={k:[] for k in ["roc_auc","pr_auc_dry","brier_score","brier_skill_vs_prevalence","ece"]}
    for _ in range(n):
        draw=rng.choice(uniq,size=len(uniq),replace=True); ix=np.concatenate([groups[b] for b in draw])
        yy,pp=y[ix],p[ix]; mm=metrics(yy,pp)
        for k in values:
            v=ece(yy,pp,edges) if k=="ece" else mm[k]
            if np.isfinite(v): values[k].append(v)
    ci={k:[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))] if v else [np.nan,np.nan] for k,v in values.items()}
    return ci,{k:len(v) for k,v in values.items()}

def calibration(oof,blocks):
    summary=[]; binrows=[]
    y=oof.y_dry.to_numpy(int)
    for mi,model in enumerate(MODELS):
        p=np.clip(oof[model].to_numpy(float),0,1)
        # Equal-frequency score bins are determined by predictions only.
        edges=np.unique(np.quantile(p,np.linspace(0,1,11)))
        if len(edges)<3: edges=np.linspace(0,1,11)
        edges[0]=0.; edges[-1]=1.
        if np.any(np.diff(edges)<=0): edges=np.linspace(0,1,11)
        ci,bn=cluster_bootstrap(y,p,blocks,edges,seed=SEED+mi)
        m=metrics(y,p)
        summary.append({"model":LABELS[model],**m,"ece_equal_frequency":ece(y,p,edges),
            "calibration_bins":len(edges)-1,"bootstrap_unit":"5-km spatial block","bootstrap_clusters":int(pd.Series(blocks).nunique()),
            "bootstrap_replicates":N_BOOT,"valid_roc_boot":bn["roc_auc"],"valid_pr_boot":bn["pr_auc_dry"],
            "roc_auc_ci_low":ci["roc_auc"][0],"roc_auc_ci_high":ci["roc_auc"][1],
            "pr_auc_ci_low":ci["pr_auc_dry"][0],"pr_auc_ci_high":ci["pr_auc_dry"][1],
            "brier_ci_low":ci["brier_score"][0],"brier_ci_high":ci["brier_score"][1],
            "brier_skill_ci_low":ci["brier_skill_vs_prevalence"][0],"brier_skill_ci_high":ci["brier_skill_vs_prevalence"][1],
            "ece_ci_low":ci["ece"][0],"ece_ci_high":ci["ece"][1]})
        bi=bin_ids(p,edges); blocks_s=np.asarray(blocks).astype(str); uniq=pd.unique(blocks_s)
        rng=np.random.default_rng(SEED+500+mi)
        for b in range(len(edges)-1):
            ix=np.flatnonzero(bi==b)
            if not len(ix): continue
            # Cluster bootstrap of the bin event rate, keeping the predicted-score boundaries fixed.
            per={q:ix[blocks_s[ix]==q] for q in uniq}; boot=[]
            for _ in range(N_BOOT):
                draw=rng.choice(uniq,size=len(uniq),replace=True)
                ii=[per[q] for q in draw if len(per[q])]
                if ii: boot.append(float(y[np.concatenate(ii)].mean()))
            binrows.append({"model":LABELS[model],"bin":b+1,"edge_low":float(edges[b]),"edge_high":float(edges[b+1]),
                "n":len(ix),"dry_n":int(y[ix].sum()),"mean_predicted_p_dry":float(p[ix].mean()),
                "observed_dry_rate":float(y[ix].mean()),"observed_rate_ci_low":float(np.percentile(boot,2.5)) if boot else np.nan,
                "observed_rate_ci_high":float(np.percentile(boot,97.5)) if boot else np.nan,"bootstrap_valid":len(boot)})
    return pd.DataFrame(summary),pd.DataFrame(binrows)

def fold_metrics(oof):
    rows=[]
    for model in MODELS:
        for fold,g in oof.groupby("fold"):
            rows.append({"model":LABELS[model],"fold":int(fold),**metrics(g.y_dry,g[model])})
    return pd.DataFrame(rows)

def repeat_records():
    rows=[]; f=PRED/"step29_outer_predictions.csv"
    if f.exists():
        d=pd.read_csv(f); d=d[d.design.eq("5km_block_2km_buffer")]
        for (seed,fold,model),g in d.groupby(["repeat_seed","fold","model"]):
            rows.append({"source":"Step29 repeated 5km/2km spatial validation","repeat_seed":int(seed),"fold":int(fold),
                "model":model,**metrics(g.y_true,g.p_dry),
                "interpretation":"joint partition and fit variation; not neural initialization-only"})
    # Step28 only the two complete seeds are admissible; retain raw fold metrics when present.
    f=MET/"step28_run_summary.csv"; comp=MET/"step28_seed_completion.csv"
    if f.exists() and comp.exists():
        complete=set(pd.read_csv(comp).query("status.str.startswith('complete')",engine="python").seed.astype(int))
        d=pd.read_csv(f); seedcol="seed" if "seed" in d else "repeat_seed"
        d=d[d[seedcol].astype(int).isin(complete)]
        for _,r in d.iterrows():
            rows.append({"source":"Step28 complete-seed CNN/QIEA experiment","repeat_seed":int(r[seedcol]),
                "fold":int(r.get("fold",np.nan)),"model":r.get("method",r.get("model","")),
                "n":r.get("n_test",np.nan),"dry_n":r.get("test_dry",np.nan),"roc_auc":r.get("roc_auc",np.nan),
                "pr_auc_dry":r.get("pr_auc_dry",np.nan),"brier_score":np.nan,
                "interpretation":"complete seeds 2027 and 31415 only; partial 27182 excluded"})
    return pd.DataFrame(rows)

def add_distances(w,oof):
    fold,blocks,splits=make_folds(w,block_m=5000,buffer_m=2000,n_folds=5,seed=42)
    if not np.array_equal(fold,oof.fold.to_numpy(int)): raise ValueError("Step17 fold reproduction mismatch")
    xy=w[["x_utm","y_utm"]].to_numpy(); dist=np.full(len(w),np.nan)
    for tr,te in splits:
        if len(tr): dist[te]=cKDTree(xy[tr]).query(xy[te],k=1)[0]
    out=oof[["sample_id","fold","y_dry",*MODELS]].copy()
    out["nearest_training_well_m"]=dist; out["5km_block"]=blocks
    out["distance_bin"]=pd.cut(dist,[0,5000,10000,np.inf],labels=["<5 km","5–10 km",">10 km"],include_lowest=True)
    rows=[]
    for model in MODELS:
        for name,g in out.groupby("distance_bin",observed=True):
            rows.append({"model":LABELS[model],"distance_bin":str(name),**metrics(g.y_dry,g[model])})
    return out,pd.DataFrame(rows)

def disagreement_map(w,oof):
    out=oof[["sample_id","fold","y_dry",*MODELS]].copy()
    out["p_dry_ensemble_mean"]=out[MODELS].mean(axis=1)
    out["p_dry_model_sd"]=out[MODELS].std(axis=1,ddof=1)
    out["p_dry_model_range"]=out[MODELS].max(axis=1)-out[MODELS].min(axis=1)
    # The source CSV parser may read >64-bit sample IDs as integers in one table
    # and strings in the other. Normalize exact text IDs before joining.
    out["sample_id"]=out.sample_id.astype(str)
    coords=w[["sample_id","longitude","latitude","x_utm","y_utm"]].copy()
    coords["sample_id"]=coords.sample_id.astype(str)
    out=out.merge(coords,on="sample_id",validate="one_to_one")
    out.to_csv(PRED/"step32_oof_uncertainty.csv",index=False)
    with rasterio.open(STACK) as src:
        prof=src.profile.copy(); prof.update(count=1,dtype="float32",nodata=-9999.,compress="deflate",tiled=True,blockxsize=256,blockysize=256)
        h,width=src.height,src.width; rows,cols=rowcol(src.transform,out.x_utm.to_numpy(),out.y_utm.to_numpy())
        sd=np.full((h,width),-9999.,np.float32); count=np.zeros((h,width),np.uint16); cell={}
        for r,c,v in zip(rows,cols,out.p_dry_model_sd):
            if 0<=r<h and 0<=c<width: cell.setdefault((r,c),[]).append(float(v))
        for (r,c),vs in cell.items(): sd[r,c]=np.mean(vs); count[r,c]=len(vs)
        with rasterio.open(MAP/"step32_oof_model_disagreement_at_wells.tif","w",**prof) as dst:
            dst.write(sd,1); dst.set_band_description(1,"Sample-cell SD of four models' OOF P(DRY)")
            dst.update_tags(method="rasterized only at labelled well cells; cell mean if collisions; no interpolation",NoData="all non-sample cells")
        prof.update(dtype="uint16",nodata=0)
        with rasterio.open(MAP/"step32_oof_well_count.tif","w",**prof) as dst:
            dst.write(count,1); dst.set_band_description(1,"OOF labelled-well count per raster cell")
    return out

def sensitivity(w):
    """Saved full-cohort models: input stress-response only, never validation performance."""
    import joblib, tensorflow as tf
    mp={"RF":ROOT/"models/random_forest/rf_potential_step17_final.joblib",
        "DNN":ROOT/"models/dnn/dnn_potential_step17_final.keras",
        "CNN":ROOT/"models/cnn/cnn_potential_step17_final.keras",
        "QI-CNN":ROOT/"models/quantum_inspired/qi_cnn_potential_step17_final.keras"}
    models={"RF":joblib.load(mp["RF"])}
    for k in ["DNN","CNN","QI-CNN"]: models[k]=tf.keras.models.load_model(mp[k],compile=False)
    sd=joblib.load(ROOT/"models/dnn/step17_tabular_scaler.joblib")
    sp=joblib.load(ROOT/"models/cnn/step17_patch_scaler.joblib")
    qcfg=json.loads((ROOT/"models/quantum_inspired/qi_cnn_selected_config.json").read_text())["config"]
    patches,center,_=extract_patches(w)
    def predict(name,c,p):
        cc=encode_channels(c)
        if name=="RF": return models[name].predict_proba(cc)[:,1]
        if name=="DNN": x=sd.transform(cc)
        else:
            z=sp.transform(encode_channels(p))
            x=crop(z,9) if name=="CNN" else crop(z,int(qcfg["patch"]))[...,list(qcfg["channels"])]
        return np.asarray(models[name](x,training=False)).reshape(-1)
    names=["RF","DNN","CNN","QI-CNN"]; base={k:np.clip(predict(k,center,patches),0,1) for k in names}
    selected={"RF":set(range(8)),"DNN":set(range(8)),"CNN":set(range(8)),"QI-CNN":{0,1,2,3,5,6,7}}
    rows=[]
    for name in names:
        for ch in range(8):
            if ch not in selected[name]:
                rows.append({"model":name,"stress":"median_missing_feature","feature":BAND_NAMES[ch],"level":"not selected","applicable":False,
                    "interpretation":"excluded by saved QI-CNN feature mask"}); continue
            if ch==2:
                ang=np.deg2rad(center[:,ch]); med=float(np.rad2deg(np.arctan2(np.sin(ang).mean(),np.cos(ang).mean()))%360)
            else: med=float(np.nanmedian(center[:,ch]))
            pp=patches.copy(); pp[...,ch]=med; cc=center.copy(); cc[:,ch]=med
            pred=np.clip(predict(name,cc,pp),0,1); dd=np.abs(pred-base[name]); k=max(1,int(.05*len(w)))
            rows.append({"model":name,"stress":"median_missing_feature","feature":BAND_NAMES[ch],"level":"replace entire input feature with observed median",
                "applicable":True,"mean_abs_probability_change":float(dd.mean()),"p95_abs_probability_change":float(np.percentile(dd,95)),
                "spearman_rank_correlation":float(pd.Series(base[name]).corr(pd.Series(pred),method="spearman")),
                "top_5pct_overlap":float(len(set(np.argsort(-base[name])[:k])&set(np.argsort(-pred)[:k]))/k),
                "interpretation":"synthetic median replacement stress test; not measured missing-data behavior"})
        rng=np.random.default_rng(SEED+names.index(name))
        for ch in [0,1,3,4,5,6]:
            if ch not in selected[name]: continue
            q1,q3=np.nanpercentile(center[:,ch],[25,75]); iqr=float(q3-q1)
            for frac in [.05,.10,.25]:
                deltas=[]
                for _ in range(10):
                    eps=rng.normal(0,frac*iqr,size=(len(w),1,1)).astype(np.float32)
                    pp=patches.copy(); pp[...,ch]+=eps; cc=center.copy(); cc[:,ch]+=eps[:,0,0]
                    pred=np.clip(predict(name,cc,pp),0,1); deltas.append(np.abs(pred-base[name]))
                d=np.concatenate(deltas)
                rows.append({"model":name,"stress":"gaussian_feature_noise","feature":BAND_NAMES[ch],"level":f"{frac:.0%} center-IQR SD",
                    "applicable":True,"mean_abs_probability_change":float(d.mean()),"p95_abs_probability_change":float(np.percentile(d,95)),
                    "replicates":10,"interpretation":"artificial input-noise sensitivity; not based on measured raster error"})
        for sddeg in [5,15,30]:
            ds=[]
            for _ in range(10):
                rot=rng.normal(0,sddeg,size=(len(w),1,1)).astype(np.float32)
                pp=patches.copy(); pp[...,2]=(pp[...,2]+rot)%360; cc=center.copy(); cc[:,2]=(cc[:,2]+rot[:,0,0])%360
                pred=np.clip(predict(name,cc,pp),0,1); ds.append(np.abs(pred-base[name]))
            d=np.concatenate(ds)
            rows.append({"model":name,"stress":"circular_aspect_rotation_noise","feature":"aspect_deg","level":f"{sddeg} degree SD",
                "applicable":True,"mean_abs_probability_change":float(d.mean()),"p95_abs_probability_change":float(np.percentile(d,95)),
                "replicates":10,"interpretation":"circular angular stress; angular error distribution is assumed, not measured"})
    result=pd.DataFrame(rows); result.to_csv(MET/"step32_input_perturbation.csv",index=False); return result

def figures(oof,bins,dis,dist,folds,perturb):
    FIG.mkdir(parents=True,exist_ok=True)
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    fig,ax=plt.subplots(figsize=(8,6.5),constrained_layout=True); ax.plot([0,1],[0,1],"k--",label="perfect calibration")
    zoom=inset_axes(ax,width="51%",height="48%",loc="lower right",borderpad=2)
    zoom.plot([0,.5],[0,.5],"k--",linewidth=1)
    for model in ["RF","DNN","CNN","QI-CNN"]:
        g=bins[bins.model.eq(model)].sort_values("bin")
        ax.errorbar(g.mean_predicted_p_dry,g.observed_dry_rate,
          yerr=[g.observed_dry_rate-g.observed_rate_ci_low,g.observed_rate_ci_high-g.observed_dry_rate],
          fmt="o-",capsize=2,label=f"{model} (n={int(g.n.sum())})")
        zoom.errorbar(g.mean_predicted_p_dry,g.observed_dry_rate,
          yerr=[g.observed_dry_rate-g.observed_rate_ci_low,g.observed_rate_ci_high-g.observed_dry_rate],
          fmt="o-",capsize=2)
    zoom.set_xlim(0,.5); zoom.set_ylim(0,.08); zoom.set_title("Rare-event range",fontsize=9)
    zoom.tick_params(labelsize=8); zoom.grid(alpha=.2)
    ax.set(xlabel="Mean raw OOF score P(DRY)",ylabel="Observed DRY fraction",title="OOF calibration check: equal-frequency bins\n95% intervals bootstrap 5-km blocks",xlim=(0,1),ylim=(0,1))
    ax.legend(fontsize=8); fig.savefig(FIG/"step32_calibration_reliability.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6.5)); lim=max(.05,float(dis.p_dry_model_sd.quantile(.98)))
    sc=ax.scatter(dis.x_utm/1000,dis.y_utm/1000,c=dis.p_dry_model_sd,s=12,cmap="magma",vmin=0,vmax=lim,linewidths=0)
    dry=dis.y_dry.eq(1); ax.scatter(dis.loc[dry,"x_utm"]/1000,dis.loc[dry,"y_utm"]/1000,marker="x",c="cyan",s=28,label="DRY proxy")
    fig.colorbar(sc,ax=ax,label="SD across four OOF model P(DRY) scores")
    ax.set(xlabel="UTM easting (km)",ylabel="UTM northing (km)",title="Disagreement at labelled wells only; no interpolation")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG/"step32_model_disagreement_oof.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,5))
    for i,m in enumerate(["RF","DNN","CNN","QI-CNN"]):
        g=folds[folds.model.eq(m)]; ax.scatter(np.repeat(i,len(g)),g.pr_auc_dry,s=40); ax.plot([i-.15,i+.15],[g.pr_auc_dry.mean()]*2,lw=2)
    ax.set_xticks(range(4),["RF","DNN","CNN","QI-CNN"]); ax.set_ylabel("DRY PR-AUC"); ax.set_title("Step 17 spatial fold performance variation")
    fig.tight_layout(); fig.savefig(FIG/"step32_spatial_fold_variation.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,5)); names=["<5 km","5–10 km",">10 km"]; width=.18
    for j,m in enumerate(MODELS):
        vals=[]
        for name in names:
            g=dist[dist.distance_bin.astype(str).eq(name)]
            vals.append(brier_score_loss(g.y_dry,g[m]) if len(g) else np.nan)
        ax.bar(np.arange(3)+(j-1.5)*width,vals,width,label=LABELS[m])
    ax.set_xticks(np.arange(3),names); ax.set_ylabel("Brier score"); ax.set_title("OOF score error by nearest retained training-well distance")
    ax.legend(ncol=2); fig.tight_layout(); fig.savefig(FIG/"step32_extrapolation_error.png",dpi=180); plt.close(fig)
    g=perturb[(perturb.stress=="gaussian_feature_noise") & perturb.applicable.eq(True)]
    if len(g):
        fig,ax=plt.subplots(figsize=(9,5))
        for m in ["RF","DNN","CNN","QI-CNN"]:
            q=g[g.model.eq(m)]; ax.plot(q.level,q.mean_abs_probability_change,marker="o",label=m)
        ax.set(xlabel="Noise SD as fraction of observed center-value IQR",ylabel="Mean absolute fitted-score change",
            title="Sensitivity to artificial input noise (not predictive accuracy)")
        ax.legend(); fig.tight_layout(); fig.savefig(FIG/"step32_input_noise_sensitivity.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5.5))
    with rasterio.open(MAP/"step32_dnn_three_seed_score_sd.tif") as s:
        a=s.read(1); valid=a!=s.nodata; im=ax.imshow(np.where(valid,a,np.nan),cmap="magma",vmin=0,vmax=np.nanpercentile(a[valid],99))
    fig.colorbar(im,ax=ax,label="DNN 3-seed SD of P(DRY)"); ax.set_title("Reused Step 21 DNN seed spread\nfull-data ensemble; not calibrated uncertainty"); ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG/"step32_dnn_seed_uncertainty_raster.png",dpi=180); plt.close(fig)

def main():
    for d in [MET,PRED,FIG,MAP,CFG]: d.mkdir(parents=True,exist_ok=True)
    if "--figures-only" in sys.argv:
        oof=pd.read_csv(PRED/"step17_oof_predictions_all.csv")
        bins=pd.read_csv(MET/"step32_calibration_bins.csv")
        dis=pd.read_csv(PRED/"step32_oof_uncertainty.csv")
        dist=pd.read_csv(MET/"step32_oof_extrapolation_wells.csv")
        folds=pd.read_csv(MET/"step32_fold_metrics.csv")
        perturb=pd.read_csv(MET/"step32_input_perturbation.csv")
        figures(oof,bins,dis,dist,folds,perturb)
        print("Step32 figures refreshed from saved verified tables.")
        return
    w=load_well_status(); oof=pd.read_csv(PRED/"step17_oof_predictions_all.csv")
    if len(w)!=len(oof) or not np.array_equal(w.sample_id.astype(str),oof.sample_id.astype(str)): raise ValueError("sample ID/order mismatch")
    if not np.array_equal(w.y.to_numpy(),oof.y_dry.to_numpy(int)): raise ValueError("target mismatch")
    if not np.isfinite(oof[MODELS].to_numpy(float)).all(): raise ValueError("non-finite OOF scores")
    fold,blocks,_=make_folds(w)
    if not np.array_equal(fold,oof.fold.to_numpy(int)): raise ValueError("saved OOF fold IDs do not reproduce")
    cal,bins=calibration(oof,blocks); cal.to_csv(MET/"step32_calibration_metrics.csv",index=False); bins.to_csv(MET/"step32_calibration_bins.csv",index=False)
    fm=fold_metrics(oof); fm.to_csv(MET/"step32_fold_metrics.csv",index=False)
    fs=fm.groupby("model").agg(fold_roc_mean=("roc_auc","mean"),fold_roc_sd=("roc_auc","std"),fold_roc_min=("roc_auc","min"),fold_roc_max=("roc_auc","max"),fold_pr_mean=("pr_auc_dry","mean"),fold_pr_sd=("pr_auc_dry","std"),fold_pr_min=("pr_auc_dry","min"),fold_pr_max=("pr_auc_dry","max")).reset_index()
    repeat=repeat_records()
    if len(repeat): repeat.to_csv(MET/"step32_fold_seed_variation.csv",index=False)
    dis=disagreement_map(w,oof); ext,ext_sum=add_distances(w,oof)
    ext.to_csv(MET/"step32_oof_extrapolation_wells.csv",index=False); ext_sum.to_csv(MET/"step32_oof_extrapolation_bins.csv",index=False)
    # Versioned copies of prior, verified district rasters. Originals are never modified.
    sources={"step32_dnn_three_seed_score_sd.tif":OUT/"maps/Anantapur_Groundwater_Potential_Uncertainty.tif",
             "step32_distance_to_nearest_labelled_well.tif":OUT/"maps/Anantapur_Extrapolation_Distance_to_Nearest_Well.tif"}
    raster_audit={}
    with rasterio.open(STACK) as grid:
        for name,src in sources.items():
            if not src.exists(): raise FileNotFoundError(src)
            dst=MAP/name; shutil.copy2(src,dst)
            with rasterio.open(src) as ras:
                if ras.shape!=grid.shape or ras.crs!=grid.crs or ras.transform!=grid.transform: raise ValueError(f"grid mismatch: {name}")
                raster_audit[name]={"source":str(src.relative_to(ROOT)),"sha256":sha256(src),"crs":str(ras.crs),
                    "width":ras.width,"height":ras.height,"nodata":ras.nodata,"transform":list(ras.transform)[:6]}
    sens_path=MET/"step32_input_perturbation.csv"
    if "--reuse-sensitivity" in sys.argv and sens_path.exists():
        perturb=pd.read_csv(sens_path)
    else:
        perturb=sensitivity(w)
    cal=cal.merge(fs,on="model",how="left")
    result=[]
    for _,r in cal.iterrows(): result.append({"evidence_type":"OOF_calibration_block_bootstrap","source":"Step17 buffered spatial OOF",**r.to_dict(),"interpretation":"raw P(DRY) scores assessed without fitted calibration"})
    s=dis.p_dry_model_sd
    result.append({"evidence_type":"OOF_model_disagreement","source":"Step17 per-well OOF","model":"RF/DNN/CNN/QI-CNN","n":len(dis),"dry_n":int(dis.y_dry.sum()),
        "mean_disagreement_sd":float(s.mean()),"median_disagreement_sd":float(s.median()),"p95_disagreement_sd":float(s.quantile(.95)),
        "max_disagreement_sd":float(s.max()),"n_sd_gt_0_2":int((s>.2).sum()),"interpretation":"between-model score spread; common bias is not measured"})
    for _,r in fs.iterrows(): result.append({"evidence_type":"spatial_fold_variation","source":"five Step17 buffered folds",**r.to_dict(),"interpretation":"descriptive; folds are not independent replicates"})
    for _,r in ext_sum.iterrows(): result.append({"evidence_type":"fold_training_coverage","source":"nearest retained train well",**r.to_dict(),"interpretation":"geographic support diagnostic; not a probability"})
    for _,r in perturb.iterrows(): result.append({"evidence_type":"input_sensitivity","source":"saved full-data models, artificial input perturbations",**r.to_dict()})
    pd.DataFrame(result).to_csv(ROOT/"STEP32_UNCERTAINTY_METRICS.csv",index=False)
    figures(oof,bins,dis,ext,fm,perturb)
    cfg={"step":32,"status":"completed from verified saved outputs; no model retraining",
        "target":"P(DRY) for PERENNIAL/DRY well-status proxy; not direct groundwater potential",
        "seed":SEED,"bootstrap_replicates":N_BOOT,"bootstrap_unit":"5-km spatial blocks sampled with replacement; never individual wells",
        "calibration":"10 equal-frequency raw-score bins; bin boundaries from OOF predictions only; no calibrator fitted",
        "n":len(w),"perennial":int((w.y==0).sum()),"dry":int(w.y.sum()),"blocks_5km":int(pd.Series(blocks).nunique()),
        "dry_bearing_5km_blocks":int(pd.Series(blocks[w.y.to_numpy()==1]).nunique()),
        "oof_sha256":sha256(PRED/"step17_oof_predictions_all.csv"),
        "feature_table_sha256":sha256(ROOT/"data/processed/final_groundwater_features_v2.csv"),
        "spatial_design":"5-km blocks, 2-km buffer, five folds; reconstructed fold IDs matched saved predictions",
        "step29_seed_runs":"seeds 42 and 2027; refit and partitions both vary, not a pure initialization comparison",
        "step28_complete_seeds":[2027,31415],"step28_partial_seed_excluded":27182,
        "raster_sources":raster_audit,"missing_layers_not_estimable":["rainfall time series","soil","geology/lithology","LULC","NDVI","lineaments"],
        "saved_model_perturbation":"full-cohort fitted models; in-sample response sensitivity only, not generalization"}
    (CFG/"step32_uncertainty_protocol.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    print(f"Step32 completed: {len(w)} records, {int(w.y.sum())} DRY, {cfg['blocks_5km']} spatial blocks; DRY occurs in {cfg['dry_bearing_5km_blocks']} blocks")
    # Summaries directly from preserved Step21 rasters/tree outputs are added to the machine-readable file.
    extra=[]
    with rasterio.open(MAP/"step32_dnn_three_seed_score_sd.tif") as src:
        a=src.read(1); v=a!=src.nodata; z=a[v]
        extra.append({"evidence_type":"saved_model_internal_spread","source":"preserved Step21 DNN 3-seed pixel SD raster",
            "model":"DNN","n_pixels":int(v.sum()),"mean_sd":float(z.mean()),"median_sd":float(np.median(z)),
            "p95_sd":float(np.percentile(z,95)),"max_sd":float(z.max()),
            "interpretation":"spread across three saved/reconstructed seeds; uncertainty under model initialization only, not calibrated prediction interval"})
    with rasterio.open(MAP/"step32_distance_to_nearest_labelled_well.tif") as src:
        a=src.read(1); v=a!=src.nodata; z=a[v]
        extra.append({"evidence_type":"data_coverage_and_extrapolation","source":"preserved Step21 districtwide nearest-labelled-well distance raster",
            "n_pixels":int(v.sum()),"median_distance_m":float(np.median(z)),"p90_distance_m":float(np.percentile(z,90)),
            "p99_distance_m":float(np.percentile(z,99)),"max_distance_m":float(z.max()),"pct_pixels_over_5km":float((z>5000).mean()*100),
            "interpretation":"coverage proxy based on proximity to any label; not prediction uncertainty or groundwater truth"})
    rfpath=MET/"step21_rf_tree_sd.csv"
    if rfpath.exists():
        z=pd.read_csv(rfpath).iloc[:,1].to_numpy(float)
        extra.append({"evidence_type":"saved_model_internal_spread","source":"preserved Step21 RF per-tree P(DRY) SD at observed wells",
            "model":"RF","n":len(z),"mean_sd":float(z.mean()),"p95_sd":float(np.percentile(z,95)),"max_sd":float(z.max()),
            "interpretation":"within-forest tree dispersion; trees are dependent and this is not a calibrated interval"})
    result.extend(extra)
    pd.DataFrame(result).to_csv(ROOT/"STEP32_UNCERTAINTY_METRICS.csv",index=False)
    print(cal[["model","roc_auc","pr_auc_dry","brier_score","brier_skill_vs_prevalence","ece_equal_frequency","pr_auc_ci_low","pr_auc_ci_high"]].to_string(index=False))
    print(f"OOF disagreement SD mean={s.mean():.4f}, p95={s.quantile(.95):.4f}, max={s.max():.4f}")

if __name__=="__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("once"); main()
