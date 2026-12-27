"""Step 29 spatial-generalization validation for Anantapur groundwater potential.

Only the legacy train and validation cohorts enter this experiment. The runner
does not load the legacy final-test file; that split is excluded from scale
selection, partitioning, fitting and scoring. Spatial scales are motivated
using the legacy training cohort alone before any model scores are calculated.

Run: python -u src/analysis/step29_spatial_generalization.py
Use --prepare-only to regenerate and inspect partitions without fitting models.
"""
from __future__ import annotations
import argparse, gc, json, os, sys, time, warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"/"validation"));sys.path.insert(0,str(ROOT/"src"/"optimization"));sys.path.insert(0,str(ROOT/"src"/"models"))
from spatial_cv import load_well_status
from qiea import QIEA
from step17_common import (BAND_NAMES,CHANNEL_NAMES,PatchScaler,build_cnn,build_mlp,
                           class_weight,crop,encode_channels,extract_patches,inner_block_split,metrics_row,set_seeds)
from step17_run_qi_cnn import N_BITS,decode

OUT=ROOT/"outputs"; MET=OUT/"metrics"; CFG=OUT/"configs"; PRED=OUT/"predictions"
CHECK=MET/"step29_checkpoints"; FIG=ROOT/"STEP29_SPATIAL_VALIDATION_FIGURES"
FEATURES=["elevation_m","slope_deg","profile_curvature","twi","drainage_density_km_per_km2","dist_to_drainage_m","dist_to_waterbody_m","aspect_sin","aspect_cos"]
SPECS=[
    {"design":"5km_block_0m","block_m":5000,"buffer_m":0,"rationale":"5 km existing block scale, no buffer: isolates blocked-fold effect."},
    {"design":"5km_block_2km_buffer","block_m":5000,"buffer_m":2000,"rationale":"Review 2 / Step 17 reference scale and buffer."},
    {"design":"5km_block_5km_buffer","block_m":5000,"buffer_m":5000,"rationale":"Same cells; buffer expanded to one block width to reduce neighbour dependence."},
    {"design":"10km_block_5km_buffer","block_m":10000,"buffer_m":5000,"rationale":"Larger blocks near the training-only 10–20 km target-correlation decay range, with 5 km separation."},
    {"design":"20km_block_10km_buffer","block_m":20000,"buffer_m":10000,"rationale":"Cluster-scale stress test: 20 km approximates training DRY-cluster width; 10 km approximates its half-height."},
]
REPEATS={"5km_block_2km_buffer":[42,2027]}
SEEDS={s["design"]:REPEATS.get(s["design"],[42]) for s in SPECS}
QI_BUDGET=4


def load_development():
    tr=pd.read_csv(ROOT/"results/data/train_samples.csv",dtype={"sample_id":str})
    va=pd.read_csv(ROOT/"results/data/validation_samples.csv",dtype={"sample_id":str})
    d=pd.concat([tr.assign(source_split="legacy_train"),va.assign(source_split="legacy_validation")],ignore_index=True)
    d["y"]=(d.source_well_type=="DRY").astype(int)
    xx,yy=Transformer.from_crs(4326,32643,always_xy=True).transform(d.longitude.to_numpy(),d.latitude.to_numpy())
    d["x_utm"]=xx;d["y_utm"]=yy
    return d.reset_index(drop=True),tr.reset_index(drop=True)


def estimate_training_autocorrelation(train):
    """Sampled pairwise feature/target correlation using legacy training records only."""
    xx,yy=Transformer.from_crs(4326,32643,always_xy=True).transform(train.longitude.to_numpy(),train.latitude.to_numpy())
    xy=np.c_[xx,yy];n=len(train);rng=np.random.default_rng(291);m=500000
    a=rng.integers(0,n,m);b=rng.integers(0,n,m);ok=a!=b;a=a[ok];b=b[ok]
    dist=np.linalg.norm(xy[a]-xy[b],axis=1)
    tv=(train.source_well_type.to_numpy()=="DRY").astype(float)
    bands=[(0,2500),(2500,5000),(5000,10000),(10000,20000),(20000,40000),(40000,80000),(80000,200000)]
    rows=[]
    for lo,hi in bands:
        mask=(dist>=lo)&(dist<hi)
        if mask.sum()<50:continue
        cors=[]
        for f in FEATURES:
            x=train[f].to_numpy(float)
            cors.append(np.corrcoef(x[a[mask]],x[b[mask]])[0,1])
        if np.std(tv[a[mask]]) and np.std(tv[b[mask]]): tc=np.corrcoef(tv[a[mask]],tv[b[mask]])[0,1]
        else: tc=np.nan
        rows.append({"distance_min_km":lo/1000,"distance_max_km":hi/1000,"sampled_pairs":int(mask.sum()),
                     "mean_feature_pair_correlation":float(np.nanmean(cors)),"feature_pair_correlations_json":json.dumps(dict(zip(FEATURES,map(float,cors)))),
                     "training_label_pair_correlation":float(tc) if np.isfinite(tc) else np.nan})
    return pd.DataFrame(rows)


def _groups(xy,block_m):
    # Fixed EPSG:32643 origin prevents grid origin from shifting with a held-out area.
    gx=np.floor(xy[:,0]/block_m).astype(int);gy=np.floor(xy[:,1]/block_m).astype(int)
    return np.asarray([f"{a}_{b}" for a,b in zip(gx,gy)])


def _make_inner(train_idx,xy,y,groups,buffer_m,seed):
    if len(np.unique(groups[train_idx]))<2:return None
    sg=StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=seed)
    try:
        splits=list(sg.split(train_idx,y[train_idx],groups[train_idx]))
    except ValueError:return None
    it_pos,iv_pos=splits[0];it=train_idx[it_pos];iv=train_idx[iv_pos]
    if buffer_m>0 and len(iv):
        nearest=cKDTree(xy[iv]).query(xy[it],k=1)[0]
        it=it[nearest>buffer_m]
    return it,iv


def _outer_splits(d,spec,seed):
    y=d.y.to_numpy(int);xy=d[["x_utm","y_utm"]].to_numpy(float);groups=_groups(xy,spec["block_m"])
    sg=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    splits=[]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: raw=list(sg.split(np.zeros(len(d)),y,groups))
        except ValueError: raw=[]
    for fold,(candidate_tr,te) in enumerate(raw):
        tr=np.asarray(candidate_tr,dtype=int)
        if spec["buffer_m"]>0 and len(te):
            nearest=cKDTree(xy[te]).query(xy[tr],k=1)[0]
            tr=tr[nearest>spec["buffer_m"]]
        inner=_make_inner(tr,xy,y,groups,spec["buffer_m"],seed+1000+fold)
        splits.append({"fold":fold,"candidate_train":candidate_tr,"train":tr,"test":np.asarray(te,dtype=int),"inner":inner,"groups":groups})
    return splits,groups


def _dist_summary(xy,a,b):
    if not len(a) or not len(b):return (np.nan,np.nan,np.nan)
    ds=cKDTree(xy[a]).query(xy[b],k=1)[0]
    return float(np.min(ds)),float(np.median(ds)),float(np.quantile(ds,.05))


def _extent_fields(prefix,xy,idx):
    """Projected bounding extent for a recorded partition role."""
    if not len(idx):
        return {f"{prefix}_{k}":np.nan for k in ["x_min_utm","x_max_utm","y_min_utm","y_max_utm","bbox_width_km","bbox_height_km"]}
    xx=xy[idx,0]; yy=xy[idx,1]
    return {f"{prefix}_x_min_utm":float(xx.min()),f"{prefix}_x_max_utm":float(xx.max()),
            f"{prefix}_y_min_utm":float(yy.min()),f"{prefix}_y_max_utm":float(yy.max()),
            f"{prefix}_bbox_width_km":float(np.ptp(xx)/1000),f"{prefix}_bbox_height_km":float(np.ptp(yy)/1000)}


def _within_nn_fields(prefix,xy,idx):
    """Nearest-neighbour spacing within a role; NA when fewer than two points."""
    keys=[f"{prefix}_nn_min_m",f"{prefix}_nn_median_m",f"{prefix}_nn_p05_m"]
    if len(idx)<2:return dict(zip(keys,[np.nan]*3))
    dd=cKDTree(xy[idx]).query(xy[idx],k=2)[0][:,1]
    return dict(zip(keys,[float(dd.min()),float(np.median(dd)),float(np.quantile(dd,.05))]))


def prepare():
    d,train=load_development();xy=d[["x_utm","y_utm"]].to_numpy(float);y=d.y.to_numpy(int)
    ac=estimate_training_autocorrelation(train)
    design_rows=[];assign_rows=[];fold_audits=[];prepared={}
    # Dry-cluster geometry uses only the legacy training subset.
    xx,yy=Transformer.from_crs(4326,32643,always_xy=True).transform(train.longitude.to_numpy(),train.latitude.to_numpy())
    dry=(train.source_well_type.to_numpy()=="DRY");dx=np.asarray(xx)[dry];dy=np.asarray(yy)[dry]
    cluster_box=(float(dx.min()),float(dx.max()),float(dy.min()),float(dy.max()))
    for spec in SPECS:
        cell=_groups(xy,spec["block_m"])
        train_df=train.copy();tx,ty=Transformer.from_crs(4326,32643,always_xy=True).transform(train_df.longitude.to_numpy(),train_df.latitude.to_numpy())
        tcell=_groups(np.c_[tx,ty],spec["block_m"]);n_dry_cells=len(set(tcell[(train_df.source_well_type=="DRY").to_numpy()]))
        for seed in SEEDS[spec["design"]]:
            splits,groups=_outer_splits(d,spec,seed)
            for sp in splits:
                f=sp["fold"];tr=sp["train"];te=sp["test"];cand=sp["candidate_train"];inner=sp["inner"]
                min_td,med_td,p05_td=_dist_summary(xy,te,cand)
                min_post,med_post,p05_post=_dist_summary(xy,te,tr)
                test_groups=set(groups[te]);train_groups=set(groups[cand]);overlap=len(test_groups&train_groups)
                violations=0
                if len(te) and len(tr):
                    tree=cKDTree(xy[te]);violations=int(sum(len(v)>0 for v in tree.query_ball_point(xy[tr],r=spec["buffer_m"]))) if spec["buffer_m"]>0 else 0
                if inner is None: it=np.array([],int);iv=np.array([],int);idrop=np.array([],int)
                else: it,iv=inner;idrop=np.asarray([i for i in tr if i not in set(it)&set(iv)],int)
                # Include inner-buffer removals in auditable partition membership.
                if inner is not None:
                    itset=set(it);ivset=set(iv);idrop=np.asarray([i for i in tr if i not in itset and i not in ivset],int)
                    imn,imd,ip05=_dist_summary(xy,it,iv)
                    ivio=0
                    if spec["buffer_m"]>0 and len(it) and len(iv): ivio=int(sum(bool(v) for v in cKDTree(xy[iv]).query_ball_point(xy[it],r=spec["buffer_m"])))
                else: imn=imd=ip05=np.nan;ivio=np.nan
                audit={"design":spec["design"],"block_m":spec["block_m"],"buffer_m":spec["buffer_m"],"rationale":spec["rationale"],"repeat_seed":seed,"fold":f,
                       "training_count":len(tr),"validation_count":len(iv),"test_count":len(te),"inner_search_training_count":len(it),
                       "training_perennial":int((1-y[tr]).sum()),"training_dry":int(y[tr].sum()),"inner_search_training_perennial":int((1-y[it]).sum()),"inner_search_training_dry":int(y[it].sum()),"validation_perennial":int((1-y[iv]).sum()),"validation_dry":int(y[iv].sum()),"test_perennial":int((1-y[te]).sum()),"test_dry":int(y[te].sum()),
                       "training_candidate_before_buffer":len(cand),"outer_buffer_dropped":len(cand)-len(tr),"inner_buffer_dropped":len(idrop),
                       "min_test_to_candidate_train_m":min_td,"median_test_to_candidate_train_m":med_td,"p05_test_to_candidate_train_m":p05_td,
                       "min_test_to_retained_train_m":min_post,"median_test_to_retained_train_m":med_post,"p05_test_to_retained_train_m":p05_post,
                       "retained_train_points_within_810m_of_test":int(sum(bool(v) for v in cKDTree(xy[te]).query_ball_point(xy[tr],r=810))) if len(te) and len(tr) else 0,
                       "test_x_min_utm":float(xy[te,0].min()) if len(te) else np.nan,"test_x_max_utm":float(xy[te,0].max()) if len(te) else np.nan,
                       "test_y_min_utm":float(xy[te,1].min()) if len(te) else np.nan,"test_y_max_utm":float(xy[te,1].max()) if len(te) else np.nan,
                       "test_train_shared_blocks":overlap,"test_train_buffer_violations":violations,
                       "min_inner_train_to_validation_m":imn,"median_inner_train_to_validation_m":imd,"inner_buffer_violations":ivio,
                       "test_bbox_width_km":float(np.ptp(xy[te,0])/1000) if len(te) else np.nan,"test_bbox_height_km":float(np.ptp(xy[te,1])/1000) if len(te) else np.nan,
                       "test_distinct_blocks":len(test_groups),"train_dry_blocks_in_legacy_training":n_dry_cells,
                       "test_has_both_classes":bool(len(np.unique(y[te]))==2),"train_has_both_classes":bool(len(np.unique(y[tr]))==2),
                       "validation_has_both_classes":bool(len(np.unique(y[iv]))==2),"status":"valid" if len(tr) and len(te) and y[tr].sum()>0 else "infeasible_no_training_DRY"}
                audit.update(_extent_fields("training",xy,tr));audit.update(_extent_fields("validation",xy,iv));audit.update(_extent_fields("test",xy,te));audit.update(_extent_fields("inner_search_training",xy,it))
                audit.update(_within_nn_fields("training",xy,tr));audit.update(_within_nn_fields("validation",xy,iv));audit.update(_within_nn_fields("test",xy,te))
                fold_audits.append(audit)
                prepared[(spec["design"],seed,f)]=sp
                role_outer=np.full(len(d),"outside_fold",dtype=object);role_outer[te]="test";role_outer[cand]="outer_train_candidate";role_outer[cand[~np.isin(cand,tr)]]="outer_buffer_excluded";role_outer[tr]="outer_refit_train"
                role_inner=np.full(len(d),"not_in_inner_split",dtype=object);role_inner[it]="inner_train";role_inner[iv]="validation";role_inner[idrop]="inner_buffer_excluded"
                for i in np.unique(np.r_[cand,te]):
                    assign_rows.append({"design":spec["design"],"repeat_seed":seed,"fold":f,"sample_id":d.iloc[i].sample_id,"spatial_block":groups[i],"outer_role":role_outer[i],"inner_role":role_inner[i],"target":int(y[i])})
        design_rows.append({**spec,"repeats":len(SEEDS[spec["design"]]),"legacy_training_dry_groups":n_dry_cells,"training_area_width_km":float(np.ptp(tx)/1000),"training_area_height_km":float(np.ptp(ty)/1000),"legacy_training_dry_bbox_width_km":float(np.ptp(dx)/1000),"legacy_training_dry_bbox_height_km":float(np.ptp(dy)/1000)})
    design_df=pd.DataFrame(design_rows);aud=pd.DataFrame(fold_audits);ass=pd.DataFrame(assign_rows)
    return d,train,ac,design_df,aud,ass,prepared,cluster_box


def save_preparation(d,train,ac,designs,aud,assignments,cluster_box):
    for p in [MET,CFG,CHECK,FIG]:p.mkdir(parents=True,exist_ok=True)
    ac.to_csv(MET/"step29_training_autocorrelation.csv",index=False)
    designs_out=pd.concat([designs,pd.DataFrame([{"design":"geographic_cluster_holdout","block_m":np.nan,"buffer_m":np.nan,
        "rationale":"Hold the legacy-training DRY coordinate envelope out as a geographic-cluster diagnostic; infeasible for classification because this removes all DRY training labels.",
        "repeats":1,"legacy_training_dry_groups":1,"training_area_width_km":designs.training_area_width_km.iloc[0],
        "training_area_height_km":designs.training_area_height_km.iloc[0],"legacy_training_dry_bbox_width_km":designs.legacy_training_dry_bbox_width_km.iloc[0],
        "legacy_training_dry_bbox_height_km":designs.legacy_training_dry_bbox_height_km.iloc[0]}])],ignore_index=True)
    designs_out.to_csv(CFG/"step29_partition_definitions.csv",index=False)
    aud.to_csv(MET/"step29_fold_design_audit.csv",index=False)
    xy=d[["x_utm","y_utm"]].to_numpy(float)
    dry=(train.source_well_type.to_numpy()=="DRY")
    xx,yy=Transformer.from_crs(4326,32643,always_xy=True).transform(train.longitude.to_numpy(),train.latitude.to_numpy())
    xx=np.asarray(xx);yy=np.asarray(yy);xmin,xmax=float(xx[dry].min()),float(xx[dry].max());ymin,ymax=float(yy[dry].min()),float(yy[dry].max())
    cluster_inside=(d.x_utm.to_numpy()>=xmin)&(d.x_utm.to_numpy()<=xmax)&(d.y_utm.to_numpy()>=ymin)&(d.y_utm.to_numpy()<=ymax)
    ctr=np.where(~cluster_inside)[0];cte=np.where(cluster_inside)[0]
    cluster_rows=pd.DataFrame([_cluster_holdout(d,train)])
    cluster_rows["rationale"]="Legacy-training DRY coordinate envelope; diagnostic only because no DRY labels remain in training."
    cluster_rows.to_csv(MET/"step29_cluster_holdout_audit.csv",index=False)
    cassign=pd.DataFrame([{"design":"geographic_cluster_holdout","repeat_seed":42,"fold":0,"sample_id":str(d.iloc[i].sample_id),
                           "spatial_block":"legacy_training_dry_bbox","outer_role":"test" if cluster_inside[i] else "outer_refit_train",
                           "inner_role":"not_applicable","target":int(d.iloc[i].y)} for i in range(len(d))])
    assignments=pd.concat([assignments,cassign],ignore_index=True)
    assignments.to_csv(CFG/"step29_partition_assignments.csv",index=False)
    meta={"step":29,"block_origin":"fixed EPSG:32643 grid origin at (0,0) metres; held-out coordinates do not shift the grid",
          "final_test_data":"Not used for scale selection, partitioning, fitting or scoring. The runner loads only legacy train and validation files; the split file was inspected after the experiment only to verify exclusion counts.",
          "scale_selection_data":"legacy train_samples.csv only, n=4400 (17 DRY)","training_extent_km":[float(np.ptp(xx)/1000),float(np.ptp(yy)/1000)],
          "training_dry_bbox_bounds_utm_m":list(cluster_box),
          "training_dry_bbox_size_km":[(cluster_box[1]-cluster_box[0])/1000,(cluster_box[3]-cluster_box[2])/1000],
          "candidate_designs":designs.to_dict(orient="records"),"repeats":SEEDS,
          "autocorrelation_method":"500,000 randomly sampled distinct point pairs from training cohort; pairwise Pearson correlations in distance bands.",
          "geographic_cluster_holdout":"Hold legacy-training DRY spatial envelope from development cohort; expected infeasible if no DRY remains for training.",
          "qi_cnn_search_budget_max_unique_configs":QI_BUDGET,"qi_search":"Existing 15-bit Step 17 QIEA; population=2, generations=2; one buffered inner spatial validation fold.",
          "fixed_estimators":{"RF":"300 trees, min_samples_leaf=3, balanced_subsample","DNN":"32/16 hidden units, dropout=.3, Adam .001, max 60 epochs, patience 8","CNN":"9x9 patches, filters 16/32, dense32, dropout .3, Adam .001, 8 epochs"},
          "note":"Partition sizes were declared from the legacy training-only extent, spatial autocorrelation and DRY-cluster scale before model metrics were evaluated."}
    (CFG/"step29_validation_protocol.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    _plot_autocorrelation(ac);_plot_partitions(d,aud,assignments)


def _plot_autocorrelation(ac):
    import matplotlib.pyplot as plt
    x=(ac.distance_min_km+ac.distance_max_km)/2
    fig,ax=plt.subplots(figsize=(7,4.5));ax.plot(x,ac.mean_feature_pair_correlation,marker="o",label="Mean of 9 feature correlations")
    ax.plot(x,ac.training_label_pair_correlation,marker="s",label="Well-status label correlation")
    ax.axhline(0,color="grey",lw=.8);ax.set(xlabel="Pair distance band midpoint (km)",ylabel="Pairwise correlation",title="Training-only spatial autocorrelation (legacy train cohort)")
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(FIG/"step29_training_autocorrelation.png",dpi=170);plt.close(fig)


def _plot_partitions(d,aud,assignments):
    import matplotlib.pyplot as plt
    for design,g in assignments.groupby("design"):
        seed=int(g.repeat_seed.min());fold=0;z=g[(g.repeat_seed==seed)&(g.fold==fold)]
        if z.empty:continue
        sample=d.set_index("sample_id").loc[z.sample_id.astype(str)]
        color=np.where(sample.y.to_numpy()==1,"#bc342e","#315f8a")
        marker=np.select([z.outer_role.to_numpy()=="test",z.outer_role.to_numpy()=="outer_buffer_excluded"],["s","x"],default="o")
        fig,ax=plt.subplots(figsize=(7,6))
        for mk in ["o","s","x"]:
            sel=marker==mk
            if sel.any():ax.scatter(sample.x_utm.to_numpy()[sel]/1000,sample.y_utm.to_numpy()[sel]/1000,c=color[sel],marker=mk,s=12,alpha=.75,label={"o":"Retained train","s":"Test","x":"Buffer-excluded"}[mk])
        ax.set(xlabel="UTM easting (km)",ylabel="UTM northing (km)",title=f"{design}: fold 0, seed {seed}; red=DRY")
        ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(FIG/f"step29_partition_{design}.png",dpi=160);plt.close(fig)


def _train_rf(X,y,tr,te,seed):
    model=RandomForestClassifier(n_estimators=300,min_samples_leaf=3,class_weight="balanced_subsample",n_jobs=1,random_state=seed)
    model.fit(X[tr],y[tr]);return model.predict_proba(X[te])[:,list(model.classes_).index(1)]


def _scaled_features(X,tr):
    sc=PatchScaler().fit(X[tr].reshape(-1,1,1,X.shape[-1]));Z=sc.transform(X.reshape(-1,1,1,X.shape[-1])).reshape(X.shape)
    return Z,sc


def _sample_weight(y,idx):
    cw=class_weight(y[idx]);return np.where(y[idx]==1,cw[1],1.).astype(float)


def _train_dnn(X,y,tr,te,inner,seed):
    import tensorflow as tf
    itr,iva=inner
    Zi,_=_scaled_features(X,itr);set_seeds(seed)
    model=build_mlp(X.shape[1],32,16,.3,1e-3)
    hist=model.fit(Zi[itr],y[itr],sample_weight=_sample_weight(y,itr),validation_data=(Zi[iva],y[iva],_sample_weight(y,iva)),
                   epochs=60,batch_size=128,callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=8,restore_best_weights=True)],verbose=0)
    best_epoch=int(np.argmin(hist.history["val_loss"])+1)
    Z,_=_scaled_features(X,tr);set_seeds(seed)
    final=build_mlp(X.shape[1],32,16,.3,1e-3)
    final.fit(Z[tr],y[tr],sample_weight=_sample_weight(y,tr),epochs=best_epoch,batch_size=128,verbose=0)
    p=final.predict(Z[te],verbose=0).ravel();tf.keras.backend.clear_session();del model,final;gc.collect()
    return p,best_epoch


def _train_cnn(rawpatch,y,tr,te,seed):
    import tensorflow as tf
    Z,_=_scaled_features(rawpatch,tr);set_seeds(seed);XX=crop(Z,9)
    model=build_cnn(9,9,16,32,32,.3,1e-3)
    model.fit(XX[tr],y[tr],epochs=8,batch_size=128,class_weight=class_weight(y[tr]),verbose=0)
    p=model.predict(XX[te],verbose=0).ravel();tf.keras.backend.clear_session();del model;gc.collect();return p


def _train_qi(rawpatch,y,tr,te,inner,seed,buffer_m):
    import tensorflow as tf
    itr,iva=inner;trace=[]
    if not y[itr].sum() or not y[iva].sum():return None,np.nan,0,0,"inner_split_lacks_positive_class",trace
    Zi,_=_scaled_features(rawpatch,itr)
    def fit(bits):
        cfg=decode(bits)
        if not cfg["channels"]:trace.append({"bits":"".join(map(str,bits)),"score":-1.,"valid":False});return -1.
        set_seeds(seed);XX=crop(Zi,cfg["patch"])[...,cfg["channels"]]
        m=build_cnn(cfg["patch"],len(cfg["channels"]),cfg["f1"],cfg["f2"],cfg["dense"],cfg["dropout"],cfg["lr"])
        m.fit(XX[itr],y[itr],epochs=8,batch_size=128,class_weight=class_weight(y[itr]),verbose=0)
        p=m.predict(XX[iva],verbose=0).ravel();score=float(average_precision_score(y[iva],p)) if 0<y[iva].sum()<len(iva) else 0.
        trace.append({"bits":"".join(map(str,bits)),"score":score,"valid":True,"validation_dry":int(y[iva].sum())})
        tf.keras.backend.clear_session();del m;gc.collect();return score
    start=time.perf_counter();opt=QIEA(N_BITS,fit,pop_size=2,generations=2,seed=seed,p_mutate=.02);bits,obj=opt.run();elapsed=time.perf_counter()-start
    cfg=decode(bits)
    if not cfg["channels"]:return None,float(obj),int(opt.n_evals),elapsed,"selected_empty_mask",trace
    Z,_=_scaled_features(rawpatch,tr);set_seeds(seed);XX=crop(Z,cfg["patch"])[...,cfg["channels"]]
    final=build_cnn(cfg["patch"],len(cfg["channels"]),cfg["f1"],cfg["f2"],cfg["dense"],cfg["dropout"],cfg["lr"])
    final.fit(XX[tr],y[tr],epochs=8,batch_size=128,class_weight=class_weight(y[tr]),verbose=0)
    p=final.predict(XX[te],verbose=0).ravel();tf.keras.backend.clear_session();del final;gc.collect()
    return p,float(obj),int(opt.n_evals),elapsed,"valid",trace


def _safe_metrics(y,p):
    if p is None:return {k:np.nan for k in ["roc_auc","pr_auc_dry","balanced_accuracy","macro_f1","dry_precision","dry_recall","dry_f1","perennial_precision","perennial_recall","perennial_f1","tn","fp","fn","tp"]}
    if len(np.unique(y))<2:
        # Confusion-based counts remain available; threshold-free metrics undefined.
        r=metrics_row(y,p);r["roc_auc"]=np.nan;r["pr_auc_dry"]=np.nan
        tn,fp,fn,tp=(r[k] for k in ["tn","fp","fn","tp"])
        pp=tn/(tn+fn) if tn+fn else 0.;pr=tn/(tn+fp) if tn+fp else 0.
        r.update(perennial_precision=float(pp),perennial_recall=float(pr),perennial_f1=float(2*pp*pr/(pp+pr)) if pp+pr else 0.)
        return r
    r=metrics_row(y,p)
    tn,fp,fn,tp=(r[k] for k in ["tn","fp","fn","tp"])
    pp=tn/(tn+fn) if tn+fn else 0.;pr=tn/(tn+fp) if tn+fp else 0.
    r.update(perennial_precision=float(pp),perennial_recall=float(pr),perennial_f1=float(2*pp*pr/(pp+pr)) if pp+pr else 0.)
    return r


def run_models(d,prepared,aud,rawpatch):
    y=d.y.to_numpy(int);X=d[FEATURES].to_numpy(float);Xc=np.c_[X[:,:7],d.aspect_sin.to_numpy(),d.aspect_cos.to_numpy()]
    results=[];predrows=[];searchrows=[];t0=time.time()
    for _,a in aud.iterrows():
        key=(a.design,int(a.repeat_seed),int(a.fold));sp=prepared[key];tr=sp["train"];te=sp["test"];inner=sp["inner"];st=time.perf_counter()
        checkpoint=CHECK/f"{a.design}_seed{int(a.repeat_seed)}_fold{int(a.fold)}.json"
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_text(encoding="utf-8"));results.extend(saved["results"]);predrows.extend(saved["predictions"]);searchrows.extend(saved["search"]);continue
        foldbase=a.to_dict();foldrows=[];foldpred=[];foldsearch=[]
        if a.status!="valid" or inner is None or not len(tr) or not len(te):
            for model in ["RF","DNN","CNN","QI-CNN"]:
                row={**foldbase,"model":model,"status":"infeasible_no_training_DRY" if a.status!="valid" else "infeasible_inner_split",**_safe_metrics(y[te],None)};foldrows.append(row)
            checkpoint.write_text(json.dumps({"results":foldrows,"predictions":foldpred,"search":foldsearch},allow_nan=True),encoding="utf-8")
            results.extend(foldrows);continue
        itr,iva=inner
        base={**foldbase,"actual_outer_refit_training_count":len(tr),"actual_validation_count":len(iva),"actual_test_count":len(te)}
        try:
            p=_train_rf(Xc,y,tr,te,int(a.repeat_seed)+int(a.fold));met=_safe_metrics(y[te],p)
            foldrows.append({**base,"model":"RF","status":"valid" if len(np.unique(y[te]))==2 else "valid_single_class_test","selected_inner_objective":np.nan,"search_config_evaluations":0,"search_time_seconds":0.,**met})
            foldpred.extend(_pred_rows(d,te,p,a,"RF"))
        except Exception as e:foldrows.append({**base,"model":"RF","status":f"fit_error:{type(e).__name__}:{e}",**_safe_metrics(y[te],None)})
        try:
            p,epoch=_train_dnn(Xc,y,tr,te,inner,int(a.repeat_seed)+int(a.fold));met=_safe_metrics(y[te],p)
            foldrows.append({**base,"model":"DNN","status":"valid" if len(np.unique(y[te]))==2 else "valid_single_class_test","best_epochs":epoch,"selected_inner_objective":np.nan,"search_config_evaluations":0,"search_time_seconds":0.,**met})
            foldpred.extend(_pred_rows(d,te,p,a,"DNN"))
        except Exception as e:foldrows.append({**base,"model":"DNN","status":f"fit_error:{type(e).__name__}:{e}",**_safe_metrics(y[te],None)})
        try:
            p=_train_cnn(rawpatch,y,tr,te,int(a.repeat_seed)+int(a.fold));met=_safe_metrics(y[te],p)
            foldrows.append({**base,"model":"CNN","status":"valid" if len(np.unique(y[te]))==2 else "valid_single_class_test","selected_inner_objective":np.nan,"search_config_evaluations":0,"search_time_seconds":0.,**met})
            foldpred.extend(_pred_rows(d,te,p,a,"CNN"))
        except Exception as e:foldrows.append({**base,"model":"CNN","status":f"fit_error:{type(e).__name__}:{e}",**_safe_metrics(y[te],None)})
        try:
            p,obj,ne,secs,status,trace=_train_qi(rawpatch,y,tr,te,inner,int(a.repeat_seed)+int(a.fold),int(a.buffer_m))
            met=_safe_metrics(y[te],p)
            if status=="valid" and len(np.unique(y[te]))<2:status="valid_single_class_test"
            cfg=decode(trace and np.asarray(trace[-1]["bits"],int) or np.zeros(N_BITS,int)) if False else ""
            foldrows.append({**base,"model":"QI-CNN","status":status,"selected_inner_objective":obj,"search_config_evaluations":ne,"search_time_seconds":secs,**met})
            foldpred.extend(_pred_rows(d,te,p,a,"QI-CNN"))
            for j,r in enumerate(trace):foldsearch.append({"design":a.design,"repeat_seed":int(a.repeat_seed),"fold":int(a.fold),"candidate":j+1,**r})
        except Exception as e:foldrows.append({**base,"model":"QI-CNN","status":f"fit_error:{type(e).__name__}:{e}",**_safe_metrics(y[te],None)})
        checkpoint.write_text(json.dumps({"results":foldrows,"predictions":foldpred,"search":foldsearch},allow_nan=True),encoding="utf-8")
        results.extend(foldrows);predrows.extend(foldpred);searchrows.extend(foldsearch)
        print(f"{a.design} seed={int(a.repeat_seed)} fold={int(a.fold)} completed in {time.perf_counter()-st:.1f}s; elapsed={time.time()-t0:.1f}s",flush=True)
    return results,predrows,searchrows


def _pred_rows(d,idx,p,a,model):
    if p is None:return []
    return [{"design":a.design,"repeat_seed":int(a.repeat_seed),"fold":int(a.fold),"model":model,"sample_id":str(d.iloc[i].sample_id),"y_true":int(d.iloc[i].y),"p_dry":float(v),"spatial_block":str(a.design)} for i,v in zip(idx,p)]


def _cluster_holdout(d,train):
    # Envelope defined using only the legacy training DRY coordinates, then applied to development points.
    x,y=Transformer.from_crs(4326,32643,always_xy=True).transform(train.longitude.to_numpy(),train.latitude.to_numpy())
    dry=train.source_well_type.to_numpy()=="DRY";x=np.asarray(x);y=np.asarray(y)
    xmin,xmax,ymin,ymax=float(x[dry].min()),float(x[dry].max()),float(y[dry].min()),float(y[dry].max())
    inside=(d.x_utm>=xmin)&(d.x_utm<=xmax)&(d.y_utm>=ymin)&(d.y_utm<=ymax)
    te=np.where(inside)[0];tr=np.where(~inside)[0];yd=d.y.to_numpy(int)
    xy=d[["x_utm","y_utm"]].to_numpy(float)
    return {"design":"geographic_cluster_holdout","block_m":np.nan,"buffer_m":np.nan,"repeat_seed":42,"fold":0,
            "training_count":len(tr),"validation_count":0,"test_count":len(te),"inner_search_training_count":0,
            "training_perennial":int((1-yd[tr]).sum()),"training_dry":int(yd[tr].sum()),"validation_perennial":0,"validation_dry":0,
            "test_perennial":int((1-yd[te]).sum()),"test_dry":int(yd[te].sum()),"training_candidate_before_buffer":len(tr),"outer_buffer_dropped":0,"inner_buffer_dropped":0,
            "min_test_to_candidate_train_m":_dist_summary(d[["x_utm","y_utm"]].to_numpy(),tr,te)[0],"median_test_to_candidate_train_m":_dist_summary(d[["x_utm","y_utm"]].to_numpy(),tr,te)[1],"p05_test_to_candidate_train_m":_dist_summary(d[["x_utm","y_utm"]].to_numpy(),tr,te)[2],
            "min_test_to_retained_train_m":_dist_summary(d[["x_utm","y_utm"]].to_numpy(),tr,te)[0],"median_test_to_retained_train_m":_dist_summary(d[["x_utm","y_utm"]].to_numpy(),tr,te)[1],"p05_test_to_retained_train_m":_dist_summary(d[["x_utm","y_utm"]].to_numpy(),tr,te)[2],
            "test_train_shared_blocks":np.nan,"test_train_buffer_violations":np.nan,"min_inner_train_to_validation_m":np.nan,"median_inner_train_to_validation_m":np.nan,"inner_buffer_violations":np.nan,
            "test_bbox_width_km":float(np.ptp(d.x_utm.to_numpy()[te])/1000) if len(te) else 0,"test_bbox_height_km":float(np.ptp(d.y_utm.to_numpy()[te])/1000) if len(te) else 0,"test_distinct_blocks":np.nan,"train_dry_blocks_in_legacy_training":1,
            "test_has_both_classes":bool(len(np.unique(yd[te]))==2),"train_has_both_classes":bool(len(np.unique(yd[tr]))==2),"validation_has_both_classes":False,
            "status":"infeasible_no_training_DRY" if yd[tr].sum()==0 else "cluster_holdout",
            **_extent_fields("training",xy,tr),**_extent_fields("validation",xy,np.array([],int)),**_extent_fields("test",xy,te),
            **_within_nn_fields("training",xy,tr),**_within_nn_fields("validation",xy,np.array([],int)),**_within_nn_fields("test",xy,te)}


def historical_review2_rows():
    """Read—not retrain—the exact Step 17 full-cohort buffered OOF reference."""
    from spatial_cv import make_folds,audit
    w=load_well_status();y=w.y.to_numpy(int);xy=w[["x_utm","y_utm"]].to_numpy(float)
    fold,block,splits=make_folds(w)
    pred=pd.read_csv(OUT/"predictions/step17_oof_predictions_all.csv",dtype={"sample_id":str})
    pred=pred.set_index("sample_id").loc[w.sample_id.astype(str)]
    rows=[]
    for k,(tr,te) in enumerate(splits):
        it,iv=inner_block_split(tr,block,y=y)
        mn,med,p05=_dist_summary(xy,te,tr)
        # Review 2 has no fixed block overlap and applies the 2 km buffer.
        aud={"design":"step17_historical_5km_2km_full_cohort","block_m":5000,"buffer_m":2000,"repeat_seed":42,"fold":k,
             "training_count":len(tr),"validation_count":len(iv),"test_count":len(te),"inner_search_training_count":len(it),
             "training_perennial":int((1-y[tr]).sum()),"training_dry":int(y[tr].sum()),"inner_search_training_perennial":int((1-y[it]).sum()),"inner_search_training_dry":int(y[it].sum()),
             "validation_perennial":int((1-y[iv]).sum()),"validation_dry":int(y[iv].sum()),"test_perennial":int((1-y[te]).sum()),"test_dry":int(y[te].sum()),
             "training_candidate_before_buffer":len(tr)+int(audit(w,fold,block,splits).iloc[k].dropped_by_buffer),"outer_buffer_dropped":int(audit(w,fold,block,splits).iloc[k].dropped_by_buffer),"inner_buffer_dropped":np.nan,
             "min_test_to_candidate_train_m":mn,"median_test_to_candidate_train_m":med,"p05_test_to_candidate_train_m":p05,"min_test_to_retained_train_m":mn,"median_test_to_retained_train_m":med,"p05_test_to_retained_train_m":p05,
             "retained_train_points_within_810m_of_test":int(sum(bool(v) for v in cKDTree(xy[te]).query_ball_point(xy[tr],r=810))),
             "test_x_min_utm":float(xy[te,0].min()),"test_x_max_utm":float(xy[te,0].max()),"test_y_min_utm":float(xy[te,1].min()),"test_y_max_utm":float(xy[te,1].max()),
             "test_train_shared_blocks":0,"test_train_buffer_violations":0,"min_inner_train_to_validation_m":np.nan,"median_inner_train_to_validation_m":np.nan,"inner_buffer_violations":np.nan,
             "test_bbox_width_km":float(np.ptp(xy[te,0])/1000),"test_bbox_height_km":float(np.ptp(xy[te,1])/1000),"test_distinct_blocks":np.nan,"train_dry_blocks_in_legacy_training":np.nan,
             "test_has_both_classes":bool(len(np.unique(y[te]))==2),"train_has_both_classes":bool(len(np.unique(y[tr]))==2),"validation_has_both_classes":bool(len(np.unique(y[iv]))==2),"status":"historical_reference_only",
             **_extent_fields("training",xy,tr),**_extent_fields("validation",xy,iv),**_extent_fields("test",xy,te),**_extent_fields("inner_search_training",xy,it),
             **_within_nn_fields("training",xy,tr),**_within_nn_fields("validation",xy,iv),**_within_nn_fields("test",xy,te)}
        for model,col in [("RF","rf"),("DNN","dnn"),("CNN","cnn"),("QI-CNN","qi_cnn")]:
            m=_safe_metrics(y[te],pred[col].to_numpy()[te]);rows.append({**aud,"model":model,"selected_inner_objective":np.nan,"search_config_evaluations":np.nan,"search_time_seconds":np.nan,**m})
    return rows


def _plot_performance(results):
    import matplotlib.pyplot as plt
    df=pd.DataFrame(results);d=df[(df.model.isin(["RF","DNN","CNN","QI-CNN"])) & (df.status=="valid")]
    designs=list(dict.fromkeys(s["design"] for s in SPECS));fig,ax=plt.subplots(figsize=(11,5))
    display={"5km_block_0m":"5 km blocks\n0 km buffer","5km_block_2km_buffer":"5 km blocks\n2 km buffer",
             "5km_block_5km_buffer":"5 km blocks\n5 km buffer","10km_block_5km_buffer":"10 km blocks\n5 km buffer",
             "20km_block_10km_buffer":"20 km blocks\n10 km buffer"}
    for m,c in [("RF","#294f7a"),("DNN","#3d8b64"),("CNN","#d47a2b"),("QI-CNN","#914c86")]:
        vals=[];labels=[]
        for design in designs:
            x=d[(d.model==m)&(d.design==design)].pr_auc_dry.dropna().to_numpy()
            if len(x):vals.extend(x.tolist());labels.extend([display[design]]*len(x))
        if vals:ax.scatter(labels,vals,label=m,alpha=.8,s=32,color=c)
    ax.tick_params(axis="x",rotation=0);ax.set(ylabel="Outer-test DRY average precision",title="Outer-test DRY AP on all class-complete folds (undefined folds remain in CSV)")
    ax.grid(axis="y",alpha=.25);ax.legend();fig.tight_layout();fig.savefig(FIG/"step29_pr_auc_by_design.png",dpi=170);plt.close(fig)
    if not d.empty:
        fig,ax=plt.subplots(figsize=(7,5))
        for m,g in d.groupby("model"):
            ax.scatter(g.median_test_to_retained_train_m/1000,g.pr_auc_dry,label=m,alpha=.75)
        ax.set(xlabel="Median nearest test-to-training distance (km)",ylabel="Outer-test DRY average precision",title="Held-out performance vs geographic separation")
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(FIG/"step29_performance_vs_separation.png",dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--prepare-only",action="store_true");args=parser.parse_args()
    for p in [MET,CFG,PRED,CHECK,FIG]:p.mkdir(parents=True,exist_ok=True)
    d,train,ac,designs,aud,assignments,prepared,cluster_box=prepare();save_preparation(d,train,ac,designs,aud,assignments,cluster_box)
    print("Prepared spatial folds:",len(aud),"; development rows:",len(d),"; legacy test remained unopened.",flush=True)
    print(aud[["design","repeat_seed","fold","training_count","validation_count","test_count","training_dry","validation_dry","test_dry","min_test_to_retained_train_m","status"]].to_string(index=False),flush=True)
    if args.prepare_only:return
    rawpatch,_,_=extract_patches(d);rawpatch=encode_channels(rawpatch)
    results,preds,search=run_models(d,prepared,aud,rawpatch)
    cl=_cluster_holdout(d,train)
    for model in ["RF","DNN","CNN","QI-CNN"]:
        results.append({**cl,"model":model,"selected_inner_objective":np.nan,"search_config_evaluations":0,"search_time_seconds":0.,**_safe_metrics(np.zeros(0,dtype=int),None)})
    # Correct cluster rows to explicit undefined test metrics; no model can learn DRY if training count is zero.
    for r in results[-4:]:
        for k in ["roc_auc","pr_auc_dry","balanced_accuracy","macro_f1","dry_precision","dry_recall","tn","fp","fn","tp"]:r[k]=np.nan
    results=historical_review2_rows()+results
    pd.DataFrame(results).to_csv(ROOT/"STEP29_SPATIAL_FOLD_METRICS.csv",index=False)
    pd.DataFrame(preds).to_csv(PRED/"step29_outer_predictions.csv",index=False)
    pd.DataFrame(search).to_csv(MET/"step29_qiea_search_trace.csv",index=False)
    _plot_performance(results)
    print("Step 29 model rows",len(results),"predictions",len(preds),"QIEA trace records",len(search),flush=True)


if __name__=="__main__":main()
