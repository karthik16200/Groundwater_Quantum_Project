"""Step 30 temporal/spatial analysis of the authentic CGWB depth series.

Run from the project root:
    python src/analysis/step30_temporal_groundwater_analysis.py
"""
from __future__ import annotations
import hashlib, json, warnings, platform
from collections import deque
from pathlib import Path
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import scipy
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import friedmanchisquare, kendalltau, pearsonr, theilslopes, wilcoxon

ROOT=Path(__file__).resolve().parents[2]
OBS=ROOT/"data/groundwater/Anantapur_CGWB_WaterLevel_long.csv"
SUMMARY=ROOT/"data/groundwater/Anantapur_CGWB_WaterLevel_station_summary.csv"
BOUNDARY=ROOT/"gis/boundaries/Anantapur_District_Boundary.geojson"
RAINFALL_CSV=ROOT/"data/processed/final_groundwater_features_v3_rainfall_boundary_masked_draft.csv"
RAINFALL_TIF=ROOT/"gis/derived/Anantapur_CHIRPSv3_mean_annual_precipitation_1998_2016_UTM43N.tif"
MET=ROOT/"outputs/metrics"; FIG=ROOT/"STEP30_TEMPORAL_GROUNDWATER_FIGURES"
STATION_OUT=ROOT/"STEP30_STATION_STATISTICS.csv"; TREND_OUT=ROOT/"STEP30_TREND_RESULTS.csv"
MONTHS=[1,5,8,11]; SEASON={1:"January_winter",5:"May_pre_monsoon",8:"August_monsoon",11:"November_post_monsoon"}
TREND_START,TREND_END=1996,2016; MIN_TREND_YEARS=8; N_PERM=1999; N_BOOT=4000; SEED=30

def load_obs():
    d=pd.read_csv(OBS,dtype={"WLCODE":str})
    required={"STATE","DISTRICT","LAT","LON","SITE_TYPE","WLCODE","quarter","depth_to_water_m"}
    if required-set(d): raise ValueError(f"Missing source columns: {sorted(required-set(d))}")
    d["date"]=pd.to_datetime(d.quarter,format="%b %Y",errors="coerce")
    if d.date.isna().any(): raise ValueError("Unparseable source month/year label")
    d["year"]=d.date.dt.year.astype(int);d["month"]=d.date.dt.month.astype(int)
    d["season"]=d.month.map(SEASON)
    d["coordinate_group"]=[f"{a:.6f}_{b:.6f}" for a,b in zip(d.LAT,d.LON)]
    return d

def bh(p):
    p=np.asarray(p,float);q=np.full(len(p),np.nan);ix=np.flatnonzero(np.isfinite(p))
    if not len(ix):return q
    order=ix[np.argsort(p[ix])]; raw=p[order]*len(order)/np.arange(1,len(order)+1)
    q[order]=np.minimum(1,np.minimum.accumulate(raw[::-1])[::-1]);return q

def trend_stats(year,depth):
    x=np.asarray(year,float);y=np.asarray(depth,float);ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
    ix=np.argsort(x);x=x[ix];y=y[ix];n=len(y)
    r={"n_years":n,"first_year":int(x.min()) if n else np.nan,"last_year":int(x.max()) if n else np.nan,
       "year_span":float(x.max()-x.min()) if n else np.nan,"kendall_tau":np.nan,"mk_p_value":np.nan,
       "sen_slope_m_per_year":np.nan,"sen_ci_low_m_per_year":np.nan,"sen_ci_high_m_per_year":np.nan,
       "lag1_adjacent_pairs":0,"lag1_rho":np.nan,"lag1_p_value":np.nan,
       "serial_dependence_flag":False,"trend_status":"insufficient_observations"}
    if n<MIN_TREND_YEARS or len(np.unique(x))<MIN_TREND_YEARS or x.max()-x.min()<MIN_TREND_YEARS-1:return r
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tau,p=kendalltau(x,y,variant="b",method="asymptotic")
        sl=theilslopes(y,x,alpha=.95)
    r.update(kendall_tau=float(tau),mk_p_value=float(p),sen_slope_m_per_year=float(sl.slope),
             sen_ci_low_m_per_year=float(sl.low_slope),sen_ci_high_m_per_year=float(sl.high_slope),
             trend_status="eligible_standard_MK_Sen")
    adj=np.diff(x)==1
    if adj.sum()>=6:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore");rho,lp=pearsonr(y[:-1][adj],y[1:][adj])
        r.update(lag1_adjacent_pairs=int(adj.sum()),lag1_rho=float(rho),lag1_p_value=float(lp),
                 serial_dependence_flag=bool(lp<.05))
        if lp<.05:r["trend_status"]="eligible_but_serial_dependence_caution"
    elif adj.any():
        r["lag1_adjacent_pairs"]=int(adj.sum());r["trend_status"]="eligible_but_lag1_check_underpowered"
    return r

def build_station_stats(d):
    rows=[]
    for code,g in d.groupby("WLCODE",sort=True):
        g=g.sort_values("date");r={"WLCODE":code,"latitude":float(g.LAT.iloc[0]),"longitude":float(g.LON.iloc[0]),
            "coordinate_group":g.coordinate_group.iloc[0],"SITE_TYPE":g.SITE_TYPE.iloc[0],"n_observations":len(g),
            "n_distinct_years":int(g.year.nunique()),"first_observation_month":g.date.min().strftime("%Y-%m"),
            "last_observation_month":g.date.max().strftime("%Y-%m"),"first_year":int(g.year.min()),"last_year":int(g.year.max()),
            "mean_depth_m_bgl":float(g.depth_to_water_m.mean()),"median_depth_m_bgl":float(g.depth_to_water_m.median()),
            "sd_depth_m":float(g.depth_to_water_m.std()),"min_depth_m_bgl":float(g.depth_to_water_m.min()),
            "max_depth_m_bgl":float(g.depth_to_water_m.max()),"negative_depth_observations":int((g.depth_to_water_m<0).sum()),
            "latest_observation_month":g.date.iloc[-1].strftime("%Y-%m"),"latest_depth_m_bgl":float(g.depth_to_water_m.iloc[-1])}
        for m in MONTHS:
            z=g[g.month.eq(m)];s=SEASON[m]
            r[f"n_{s}_readings"]=int(len(z));r[f"n_{s}_years"]=int(z.year.nunique())
            r[f"mean_{s}_m_bgl"]=float(z.depth_to_water_m.mean()) if len(z) else np.nan
            r[f"median_{s}_m_bgl"]=float(z.depth_to_water_m.median()) if len(z) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)

def summaries(d):
    monthly=d.groupby(["month","season"],as_index=False).agg(
        n_readings=("depth_to_water_m","size"),n_stations=("WLCODE","nunique"),
        mean_m_bgl=("depth_to_water_m","mean"),median_m_bgl=("depth_to_water_m","median"),
        sd_m=("depth_to_water_m","std"),q25_m_bgl=("depth_to_water_m",lambda x:x.quantile(.25)),
        q75_m_bgl=("depth_to_water_m",lambda x:x.quantile(.75))).sort_values("month")
    sym=d.groupby(["WLCODE","coordinate_group","year","month"],as_index=False).agg(
        depth_to_water_m=("depth_to_water_m","mean"),n_source_rows=("depth_to_water_m","size"))
    annual=sym.groupby(["year","month"],as_index=False).agg(
        n_stations=("WLCODE","nunique"),n_station_years=("WLCODE","size"),
        mean_station_depth_m_bgl=("depth_to_water_m","mean"),median_station_depth_m_bgl=("depth_to_water_m","median"),
        sd_station_depth_m=("depth_to_water_m","std"))
    annual["season"]=annual.month.map(SEASON)
    return monthly,annual.sort_values(["year","month"]),sym

def bootstrap_median(values,seed):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    if len(a)<2:return np.nan,np.nan
    rng=np.random.default_rng(seed);z=np.empty(N_BOOT)
    for i in range(N_BOOT):z[i]=np.median(rng.choice(a,len(a),replace=True))
    return float(np.quantile(z,.025)),float(np.quantile(z,.975))

def seasonal_comparisons(sym,d):
    wide=sym.pivot(index=["WLCODE","coordinate_group","year"],columns="month",values="depth_to_water_m")
    for m in MONTHS:
        if m not in wide:wide[m]=np.nan
    wide=wide[MONTHS].reset_index();wide=wide[wide.year.between(1998,2016)]
    paired=[];summaries=[]
    for a,b,name in [(5,11,"May_minus_November"),(8,11,"August_minus_November"),(1,5,"January_minus_May")]:
        q=wide.dropna(subset=[a,b])[["WLCODE","coordinate_group","year",a,b]].copy()
        q["comparison"]=name;q["difference_m"]=q[a]-q[b]
        paired.extend(q[["WLCODE","coordinate_group","year","comparison","difference_m"]].to_dict("records"))
        station=q.groupby(["WLCODE","coordinate_group"],as_index=False).difference_m.mean()
        loc=station.groupby("coordinate_group").difference_m.mean()
        if len(loc)>=2:
            try:w=wilcoxon(loc.to_numpy(),alternative="two-sided");stat,p=float(w.statistic),float(w.pvalue)
            except ValueError:stat,p=np.nan,np.nan
        else:stat,p=np.nan,np.nan
        lo,hi=bootstrap_median(loc.to_numpy(),SEED+a+b)
        summaries.append({"comparison":name,"earlier_month":a,"later_month":b,"n_station_year_pairs":len(q),
            "n_stations":int(q.WLCODE.nunique()),"n_coordinate_groups":len(loc),
            "mean_station_year_difference_m":float(q.difference_m.mean()) if len(q) else np.nan,
            "median_station_year_difference_m":float(q.difference_m.median()) if len(q) else np.nan,
            "mean_station_mean_difference_m":float(station.difference_m.mean()) if len(station) else np.nan,
            "median_coordinate_group_difference_m":float(loc.median()) if len(loc) else np.nan,
            "coordinate_cluster_bootstrap_median_ci_low_m":lo,"coordinate_cluster_bootstrap_median_ci_high_m":hi,
            "wilcoxon_location_group_statistic":stat,"wilcoxon_location_group_p_value":p,
            "positive_fraction_location_groups":float((loc>0).mean()) if len(loc) else np.nan})
    complete=wide.dropna(subset=MONTHS);st=complete.groupby(["WLCODE","coordinate_group"])[MONTHS].mean().reset_index()
    loc=st.groupby("coordinate_group")[MONTHS].mean()
    if len(loc)>=3:
        fs,fp=friedmanchisquare(*(loc[m].to_numpy() for m in MONTHS));fr={"n_complete_station_years":len(complete),
            "n_stations":int(complete.WLCODE.nunique()),"n_coordinate_groups":len(loc),"friedman_statistic":float(fs),"p_value":float(fp)}
    else:fr={"n_complete_station_years":len(complete),"n_stations":int(complete.WLCODE.nunique()),
             "n_coordinate_groups":len(loc),"friedman_statistic":np.nan,"p_value":np.nan}
    seasonal=pd.DataFrame(summaries)
    seasonal["wilcoxon_fdr_q_value_three_comparisons"]=bh(seasonal.wilcoxon_location_group_p_value.to_numpy())
    return pd.DataFrame(paired),seasonal,fr

def build_trends(sym):
    s=sym[sym.year.between(TREND_START,TREND_END)]
    rows=[]
    for (code,loc,m),g in s.groupby(["WLCODE","coordinate_group","month"],sort=True):
        t=trend_stats(g.year.to_numpy(),g.depth_to_water_m.to_numpy())
        rows.append({"scope":"station_season","WLCODE":code,"coordinate_group":loc,"season":SEASON[int(m)],
                     "month":int(m),"n_stations":1,"min_stations_per_year":np.nan,
                     "median_stations_per_year":np.nan,"max_stations_per_year":np.nan,**t})
    station=pd.DataFrame(rows)
    if not station.empty:
        station["fdr_q_value_within_season"]=np.nan
        for m in MONTHS:
            ix=station.month.eq(m)&station.mk_p_value.notna()
            station.loc[ix,"fdr_q_value_within_season"]=bh(station.loc[ix,"mk_p_value"].to_numpy())
    regional=[]
    for m in MONTHS:
        q=s[s.month.eq(m)].groupby("year").agg(
            regional_median_m_bgl=("depth_to_water_m","median"),n_stations=("WLCODE","nunique")).reset_index().sort_values("year")
        q=q[q.n_stations>=20];t=trend_stats(q.year.to_numpy(),q.regional_median_m_bgl.to_numpy())
        regional.append({"scope":"regional_seasonal_median_unbalanced_panel","WLCODE":"","coordinate_group":"",
            "season":SEASON[m],"month":m,"n_stations":int(q.n_stations.median()) if len(q) else 0,
            "min_stations_per_year":int(q.n_stations.min()) if len(q) else 0,
            "median_stations_per_year":float(q.n_stations.median()) if len(q) else np.nan,
            "max_stations_per_year":int(q.n_stations.max()) if len(q) else 0,**t})
    regional=pd.DataFrame(regional)
    regional["fdr_q_value_across_regional_seasons"]=bh(regional.mk_p_value.to_numpy())
    return pd.concat([regional,station],ignore_index=True,sort=False),station

def moran_knn(v,xy,k=8,n_perm=N_PERM,seed=SEED):
    v=np.asarray(v,float);xy=np.asarray(xy,float);ok=np.isfinite(v)&np.isfinite(xy).all(axis=1);v=v[ok];xy=xy[ok];n=len(v)
    if n<=k+1 or np.std(v)==0:return {"n_coordinate_groups":n,"k_neighbors":min(k,max(n-1,0)),"moran_i":np.nan,"permutation_p_two_sided":np.nan,"permutations":n_perm}
    _,ix=cKDTree(xy).query(xy,k=k+1);adj=np.zeros((n,n),dtype=np.uint8)
    for i,row in enumerate(ix):
        a=[int(j) for j in np.atleast_1d(row) if int(j)!=i][:k]
        if len(a)<k:a += [j for j in range(n) if j!=i and j not in a][:k-len(a)]
        adj[i,a]=1
    # Symmetric union k-nearest-neighbour graph avoids a directed-weight
    # statistic while retaining an explicit, reproducible neighbourhood.
    adj=np.maximum(adj,adj.T).astype(float);s0=float(adj.sum())
    z=v-v.mean();den=float(z@z);factor=n/s0
    iobs=float(factor*np.sum(z[:,None]*adj*z[None,:])/den)
    rng=np.random.default_rng(seed);ip=np.empty(n_perm)
    for b in range(n_perm):
        zp=rng.permutation(z);ip[b]=factor*np.sum(zp[:,None]*adj*zp[None,:])/den
    exp=-1/(n-1);p=(1+np.sum(np.abs(ip-exp)>=abs(iobs-exp)))/(n_perm+1)
    return {"n_coordinate_groups":n,"k_neighbors":k,"moran_i":iobs,"permutation_p_two_sided":float(p),
            "permutations":n_perm,"permutation_mean":float(ip.mean()),"null_expectation":exp}

def spatial_variation(stations,station_trends):
    loc=stations.groupby("coordinate_group",as_index=False).agg(
        latitude=("latitude","first"),longitude=("longitude","first"),n_stations=("WLCODE","nunique"),
        all_season_mean_m_bgl=("mean_depth_m_bgl","mean"),
        november_mean_m_bgl=("mean_November_post_monsoon_m_bgl","mean"))
    nov=station_trends[(station_trends.month==11)&station_trends.sen_slope_m_per_year.notna()].groupby("coordinate_group").sen_slope_m_per_year.mean()
    loc["november_sen_slope_m_per_year"]=loc.coordinate_group.map(nov)
    tx=Transformer.from_crs("EPSG:4326","EPSG:32643",always_xy=True)
    loc["x_utm_m"],loc["y_utm_m"]=tx.transform(loc.longitude.to_numpy(),loc.latitude.to_numpy())
    rows=[]
    for i,(measure,col) in enumerate([("all_season_station_mean","all_season_mean_m_bgl"),
        ("station_november_mean","november_mean_m_bgl"),("station_november_sen_slope","november_sen_slope_m_per_year")]):
        q=loc[loc[col].notna()]
        rows.append({"measure":measure,"value_column":col,"units":"m/year" if "slope" in measure else "m bgl",
                     **moran_knn(q[col],q[["x_utm_m","y_utm_m"]],seed=SEED+i)})
    out=pd.DataFrame(rows)
    out["permutation_q_value_across_three_measures"]=bh(out.permutation_p_two_sided.to_numpy())
    return loc,out

def rainfall_match_audit(d):
    out={"observation_rows":int(len(d)),"stations":int(d.WLCODE.nunique()),
         "date_specific_rainfall_station_year_month_records":0,
         "time_match_status":"not possible: available rainfall is one 1998-2016 annual-mean climatology raster",
         "accepted_rainfall_feature":False,"causal_analysis_performed":False}
    if not RAINFALL_CSV.exists() or not RAINFALL_TIF.exists():
        out["spatial_match_status"]="raster or draft feature CSV unavailable";return out
    rf=pd.read_csv(RAINFALL_CSV,dtype={"sample_id":str}).set_index("sample_id")
    col="mean_annual_precipitation_1998_2016_mm_per_year"
    meta=d.groupby("WLCODE").agg(latitude=("LAT","first"),longitude=("LON","first"))
    values=rf.reindex(meta.index)[col]
    raw_dir=ROOT/"data/external/chirps_v3"
    local_timeseries_files=sum(1 for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".tif",".tiff",".nc",".csv"})
    out.update({"climatology_feature_column":col,"climatology_spatially_matched_stations":int(values.notna().sum()),
        "climatology_spatial_match_denominator":int(len(meta)),"draft_rows_missing_rainfall_total":int(rf[col].isna().sum()),
        "draft_feature_table_rows":int(len(rf)),"local_monthly_or_annual_rainfall_files":int(local_timeseries_files)})
    with rasterio.open(RAINFALL_TIF) as ds:
        tx=Transformer.from_crs("EPSG:4326",ds.crs,always_xy=True);x,y=tx.transform(meta.longitude.to_numpy(),meta.latitude.to_numpy())
        v=np.asarray([z[0] for z in ds.sample(list(zip(x,y)))],float);ok=np.isfinite(v)&(v!=ds.nodata)
        out.update({"raster_crs":str(ds.crs),"raster_resolution_m":list(map(float,ds.res)),
            "raster_nodata":float(ds.nodata) if ds.nodata is not None else None,"raster_spatially_matched_stations":int(ok.sum()),
            "raster_station_sample_min_mm_per_year":float(v[ok].min()) if ok.any() else None,
            "raster_station_sample_max_mm_per_year":float(v[ok].max()) if ok.any() else None})
    return out

def forecasting_feasibility(d):
    # Candidate cohort counts are based on observed-row availability only;
    # no measured depth values or model metrics are used to allocate groups.
    periods=[
        {"name":"training","start_year":1996,"end_year":2008,"minimum_observations_per_location":4,"quota":100},
        {"name":"validation","start_year":2009,"end_year":2012,"minimum_observations_per_location":2,"quota":30},
        {"name":"test","start_year":2013,"end_year":2016,"minimum_observations_per_location":2,"quota":40}]
    eligible={}
    for p in periods:
        c=d[d.year.between(p["start_year"],p["end_year"])].groupby("coordinate_group").size()
        eligible[p["name"]]=set(c[c>=p["minimum_observations_per_location"]].index)
        p["eligible_coordinate_groups"]=int(len(eligible[p["name"]]))
    # Edmonds-Karp max flow verifies that disjoint location groups can meet
    # the proposed cohort quotas. It does not select a final partition.
    source="__source__";sink="__sink__";res={}
    def edge(a,b,capacity):
        res.setdefault(a,{})[b]=capacity;res.setdefault(b,{})[a]=0
    for p in periods:edge("period:"+p["name"],sink,p["quota"])
    groups=set().union(*eligible.values())
    for g in groups:
        node="location:"+str(g);edge(source,node,1)
        for p in periods:
            if g in eligible[p["name"]]:edge(node,"period:"+p["name"],1)
    total=0
    while True:
        parent={source:None};queue=deque([source])
        while queue and sink not in parent:
            u=queue.popleft()
            for v,c in res.get(u,{}).items():
                if c>0 and v not in parent:parent[v]=u;queue.append(v)
        if sink not in parent:break
        aug=float("inf");v=sink
        while parent[v] is not None:aug=min(aug,res[parent[v]][v]);v=parent[v]
        v=sink
        while parent[v] is not None:
            u=parent[v];res[u][v]-=aug;res[v][u]=res[v].get(u,0)+aug;v=u
        total+=aug
    allocated={p["name"]:int(p["quota"]-res["period:"+p["name"]][sink]) for p in periods}
    return {"status":"design_only_not_run",
        "target":"CGWB quarterly depth-to-water observation (m bgl), separate from PERENNIAL/DRY classification",
        "grouping_unit":"six-decimal coordinate group; station IDs at identical coordinates stay together",
        "cohort_periods":periods,"proposed_disjoint_location_quotas":{p["name"]:p["quota"] for p in periods},
        "max_flow_feasible_allocations":allocated,"max_flow_total":int(total),
        "quota_feasible":bool(all(allocated[p["name"]]==p["quota"] for p in periods)),
        "partition_selection_rule":"Freeze a deterministic location-group assignment using observation availability and geographic coverage only, before fitting; do not inspect depth outcomes or scores.",
        "validation_protocol":"Fit/tune using training groups and observations from 1996-2008; evaluate validation groups only on 2009-2012; freeze model choices; refit on training+validation groups using records no later than 2012; evaluate once on disjoint test groups using 2013-2016 observations.",
        "comparators":["training-set global mean","training-set survey-month climatology","training-only linear year plus survey-month baseline","Step 26 Ridge with terrain/hydrology and calendar terms","Step 26 Random Forest with the same inputs"],
        "metrics":["MAE","RMSE","R2 where defined"],"uncertainty":"paired differences with coordinate-group bootstrap; also report per-period and per-survey-month results",
        "predictors":"Only the existing nine verified static Step 26 station features plus survey month/calendar year. No time-matched rainfall, pumping, or changing aquifer covariates are presently available.",
        "limitations":"Exploratory only: about 40 independent test coordinate groups, sparse records, no date-specific rainfall, and temporal extrapolation of static-feature models. This is groundwater-depth prediction, not a groundwater-potential map validation."}

def data_audit(d,stations,annual,season_tests,rain):
    boundary=gpd.read_file(BOUNDARY).to_crs("EPSG:4326");geom=boundary.geometry.union_all()
    pts=gpd.GeoDataFrame(stations,geometry=gpd.points_from_xy(stations.longitude,stations.latitude),crs=4326)
    inside=int(pts.geometry.apply(geom.covers).sum());source=pd.read_csv(SUMMARY,dtype={"WLCODE":str})
    latest=d.sort_values("date").groupby("WLCODE").tail(1).set_index("WLCODE").depth_to_water_m
    stored=source.set_index("WLCODE").latest_depth_m
    ym=d.groupby(["year","month"]).WLCODE.nunique()
    common_station_ids={}
    for m in MONTHS:
        q=d[d.month.eq(m)&d.year.between(TREND_START,TREND_END)]
        sets=[set(g.WLCODE.astype(str)) for _,g in q.groupby("year") if g.WLCODE.nunique()>=20]
        common_station_ids[SEASON[m]]=int(len(set.intersection(*sets))) if sets else 0
    coord_n=stations.groupby("coordinate_group").WLCODE.nunique()
    return {"source_path":str(OBS.relative_to(ROOT)),"source_sha256":hashlib.sha256(OBS.read_bytes()).hexdigest(),
        "provenance":"CGWB data re-published by craigdsouza/cgwb; its provenance record reports original CGWB email supply and credits Tejasvi Hora. Original email or agency portal package not independently inspected.",
        "depth_unit":"m below ground level (m bgl), per source provenance; larger positive numbers mean deeper water table",
        "time_precision":"source provides month/year quarter labels, not exact measurement dates",
        "n_readings":int(len(d)),"n_stations":int(d.WLCODE.nunique()),"date_start":d.date.min().strftime("%Y-%m"),
        "date_end":d.date.max().strftime("%Y-%m"),"quarter_month_counts":{str(k):int(v) for k,v in d.month.value_counts().sort_index().items()},
        "missing_source_fields":{k:int(v) for k,v in d.isna().sum().items()},"duplicate_full_rows":int(d.duplicated().sum()),
        "duplicate_station_month_rows":int(d.duplicated(["WLCODE","date"]).sum()),
        "stations_with_coordinate_changes":int(d.groupby("WLCODE")[["LAT","LON"]].nunique().gt(1).any(axis=1).sum()),
        "duplicate_coordinate_groups":int((coord_n>1).sum()),
        "duplicate_coordinate_station_records":int(stations.coordinate_group.isin(coord_n[coord_n>1].index).sum()),
        "site_type_station_counts":{str(k):int(v) for k,v in stations.SITE_TYPE.value_counts().items()},
        "stations_inside_boundary":inside,"boundary_total_stations":int(len(stations)),
        "negative_depth_records":d.loc[d.depth_to_water_m<0,["WLCODE","quarter","depth_to_water_m"]].to_dict("records"),
        "observations_per_station_min_median_max":[int(stations.n_observations.min()),float(stations.n_observations.median()),int(stations.n_observations.max())],
        "distinct_years_per_station_min_median_max":[int(stations.n_distinct_years.min()),float(stations.n_distinct_years.median()),int(stations.n_distinct_years.max())],
        "stations_with_one_reading":int((stations.n_observations==1).sum()),
        "station_month_coverage":{SEASON[m]:{"stations":int((stations[f"n_{SEASON[m]}_readings"]>0).sum()),
            "median_years_per_station":float(stations[f"n_{SEASON[m]}_years"].median()),
            "stations_with_at_least_8_years":int((stations[f"n_{SEASON[m]}_years"]>=8).sum())} for m in MONTHS},
        "annual_station_coverage_min_median_max":{SEASON[int(m)]:[int(g.min()),float(g.median()),int(g.max())]
            for m,g in ym.groupby(level=1)},
        "station_ids_observed_in_every_included_regional_trend_year":common_station_ids,
        "stored_station_summary_ids_match":bool(set(source.WLCODE)==set(stations.WLCODE)),
        "stored_latest_depth_matches":int((stored.reindex(latest.index)-latest).abs().le(1e-8).sum()),
        "rainfall_match":rain,"seasonal_tests":season_tests,"forecasting_feasibility":forecasting_feasibility(d),
        "missingness_note":"Long-format source stores observed readings only. An absent station-month-year cannot be distinguished as missed survey versus station not yet/no longer monitored.",
        "no_imputation_or_source_measurement_changes":True,
        "trend_method":{"period":[TREND_START,TREND_END],"minimum_years":MIN_TREND_YEARS,
            "MK":"Kendall tau-b / Mann-Kendall equivalent, asymptotic two-sided p; station-trend BH q within month and regional-trend BH q across the four survey months",
            "Sen":"Theil-Sen slope and nominal 95% slope interval using calendar-year spacing",
            "dependence":"Lag-1 diagnostic uses pairs from adjacent calendar years; dependence and underpowered checks are flagged."},
        "moran_method":"Global Moran I on unique coordinate-group means, symmetric union 8-nearest-neighbour binary graph, 1,999 two-sided permutation pseudo-p.",
        "forecasting_decision":"No forecast was fitted in Step 30. A small station-location-disjoint chronological pilot is feasible by group availability and is specified separately; it is exploratory only and has no Step 30 performance result.",
        "interpretation_limits":["No exact day is available.","Annual regional medians have changing station coverage.","Trend tests may be affected by serial and spatial dependence.","The rainfall climatology is not contemporaneous and cannot establish a rainfall effect.",
            "Depth regression is distinct from the PERENNIAL/DRY well-status proxy.","No independent map validation or causal claim is made."]}

def add_environment(audit):
    import matplotlib, geopandas
    audit["analysis_runtime"]={"python":platform.python_version(),"pandas":pd.__version__,
        "numpy":np.__version__,"scipy":scipy.__version__,"geopandas":geopandas.__version__,
        "rasterio":rasterio.__version__,"matplotlib":matplotlib.__version__,"random_seed":SEED,
        "bootstrap_replicates":N_BOOT,"moran_permutations":N_PERM}
    return audit

def make_figures(d,annual,paired,station_trends,loc):
    FIG.mkdir(parents=True,exist_ok=True)
    colors=["#4477AA","#CC6677","#228833","#AA3377"]
    fig,ax=plt.subplots(figsize=(9,5.5))
    vals=[d.loc[d.month.eq(m),"depth_to_water_m"].to_numpy() for m in MONTHS]
    bp=ax.boxplot(vals,tick_labels=[SEASON[m].replace("_"," ") for m in MONTHS],showfliers=False,patch_artist=True)
    for b,c in zip(bp["boxes"],colors):b.set_facecolor(c);b.set_alpha(.65)
    ax.set_ylabel("Depth to water (m below ground level; m bgl)")
    ax.set_title("CGWB observations by survey month (unequal station/year coverage)")
    ax.grid(axis="y",alpha=.25);fig.tight_layout();fig.savefig(FIG/"step30_monthly_depth_distributions.png",dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,5.8))
    for m,c in zip(MONTHS,colors):
        q=annual[annual.month.eq(m)].sort_values("year")
        ax.plot(q.year,q.median_station_depth_m_bgl,marker="o",ms=3,lw=1.5,color=c,
                label=f"{SEASON[m].replace('_',' ')}; station n {int(q.n_stations.min())}–{int(q.n_stations.max())}")
    ax.set_xlabel("Year");ax.set_ylabel("Median station depth (m bgl)")
    ax.set_title("Annual survey-month medians; station composition changes over time")
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(FIG/"step30_annual_month_medians.png",dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(9.5,4.8))
    for m,c in zip(MONTHS,colors):
        q=annual[annual.month.eq(m)].sort_values("year")
        ax.plot(q.year,q.n_stations,marker="o",ms=3,lw=1.3,color=c,
                label=SEASON[m].replace("_"," "))
    ax.set_xlabel("Year");ax.set_ylabel("Stations with a reading")
    ax.set_title("Uneven annual station coverage by survey month")
    ax.grid(alpha=.25);ax.legend(ncol=2,fontsize=8);fig.tight_layout()
    fig.savefig(FIG/"step30_annual_station_coverage.png",dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.5,5.4))
    season_trends=station_trends[station_trends.sen_slope_m_per_year.notna()]
    vals=[season_trends.loc[season_trends.month.eq(m),"sen_slope_m_per_year"].to_numpy() for m in MONTHS]
    bp=ax.boxplot(vals,tick_labels=[SEASON[m].replace("_"," ") for m in MONTHS],showfliers=True,patch_artist=True)
    for b,c in zip(bp["boxes"],colors):b.set_facecolor(c);b.set_alpha(.65)
    ax.axhline(0,color="black",lw=.8);ax.set_ylabel("Station Sen slope (m bgl per year)")
    ax.set_title(f"Station seasonal trends with ≥{MIN_TREND_YEARS} observed years")
    ax.grid(axis="y",alpha=.25);fig.tight_layout()
    fig.savefig(FIG/"step30_station_sen_slopes.png",dpi=180);plt.close(fig)

    q=paired[paired.comparison.eq("May_minus_November")]
    yearly=q.groupby("year").agg(median_difference_m=("difference_m","median"),
        n_stations=("WLCODE","nunique"),n_station_year_pairs=("difference_m","size")).reset_index()
    fig,ax=plt.subplots(figsize=(9.5,5.4))
    ax.plot(yearly.year,yearly.median_difference_m,marker="o",color="#4477AA")
    ax.axhline(0,color="black",lw=.8);ax.set_xlabel("Year");ax.set_ylabel("Paired May − November depth (m bgl)")
    ax.set_title("Same-station/year pre- to post-monsoon paired differences")
    ax.grid(alpha=.25);fig.tight_layout();fig.savefig(FIG/"step30_paired_may_november_by_year.png",dpi=180);plt.close(fig)

    boundary=gpd.read_file(BOUNDARY).to_crs("EPSG:4326")
    fig,axs=plt.subplots(1,2,figsize=(12,5.5),constrained_layout=True)
    sc=axs[0].scatter(loc.longitude,loc.latitude,c=loc.november_mean_m_bgl,cmap="viridis",s=24,
                      edgecolors="none")
    fig.colorbar(sc,ax=axs[0],label="Station mean November depth (m bgl)")
    axs[0].set_title("Spatial variation: November station means")
    s2=loc.dropna(subset=["november_sen_slope_m_per_year"])
    if len(s2):
        vmax=np.nanquantile(np.abs(s2.november_sen_slope_m_per_year),.95)
        sc2=axs[1].scatter(s2.longitude,s2.latitude,c=s2.november_sen_slope_m_per_year,
            cmap="coolwarm",vmin=-vmax if vmax else -1,vmax=vmax if vmax else 1,s=24,edgecolors="none")
        fig.colorbar(sc2,ax=axs[1],label="November Sen slope (m bgl/year)")
    axs[1].set_title("Spatial variation: November trend (eligible stations)")
    for ax in axs:
        boundary.boundary.plot(ax=ax,color="black",linewidth=.7)
        ax.set_xlabel("Longitude (EPSG:4326)");ax.set_ylabel("Latitude (EPSG:4326)");ax.grid(alpha=.2)
    fig.suptitle("CGWB station summaries; coincident station coordinates are grouped")
    fig.savefig(FIG/"step30_spatial_variation.png",dpi=180);plt.close(fig)

def main():
    MET.mkdir(parents=True,exist_ok=True)
    d=load_obs()
    stations=build_station_stats(d)
    monthly,annual,sym=summaries(d)
    paired,season_tests,friedman=seasonal_comparisons(sym,d)
    trends,station_trends=build_trends(sym)
    loc,moran=spatial_variation(stations,station_trends)
    rain=rainfall_match_audit(d)
    audit=add_environment(data_audit(d,stations,annual,{"paired_comparisons":season_tests.to_dict("records"),
        "friedman":friedman},rain))
    (ROOT/"outputs/configs").mkdir(parents=True,exist_ok=True)
    (ROOT/"outputs/configs/step30_forecasting_experiment_design.json").write_text(
        json.dumps(audit["forecasting_feasibility"],indent=2,allow_nan=False),encoding="utf-8")
    STATION_OUT.parent.mkdir(parents=True,exist_ok=True)
    stations.to_csv(STATION_OUT,index=False,float_format="%.8g")
    trends.to_csv(TREND_OUT,index=False,float_format="%.8g")
    monthly.to_csv(MET/"step30_monthly_depth_summary.csv",index=False,float_format="%.8g")
    annual.to_csv(MET/"step30_annual_month_depth_summary.csv",index=False,float_format="%.8g")
    paired.to_csv(MET/"step30_paired_station_year_differences.csv",index=False,float_format="%.8g")
    season_tests.to_csv(MET/"step30_seasonal_comparison_statistics.csv",index=False,float_format="%.8g")
    loc.to_csv(MET/"step30_spatial_station_summaries.csv",index=False,float_format="%.8g")
    moran.to_csv(MET/"step30_spatial_autocorrelation.csv",index=False,float_format="%.8g")
    (MET/"step30_temporal_groundwater_audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False,default=lambda x:None),encoding="utf-8")
    make_figures(d,annual,paired,station_trends,loc)
    print(json.dumps({"observations":len(d),"stations":len(stations),"trends":len(trends),
        "seasonal_comparisons":season_tests.to_dict("records"),"friedman":friedman,"moran":moran.to_dict("records"),
        "rainfall":rain,"audit_file":str(MET/"step30_temporal_groundwater_audit.json")},indent=2,default=str))

if __name__=="__main__":
    main()
