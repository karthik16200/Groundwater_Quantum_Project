"""Finalize Step 29 audit fields without fitting or rerunning any model.

Rebuilds deterministic partition metadata, enriches the existing model-fold
CSV with geographic extents/nearest-neighbour spacing and explicit single-
class-test statuses, then refreshes the audit plots from saved metrics.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
import step29_spatial_generalization as s


def main():
    d,train,ac,designs,aud,assignments,prepared,cluster_box=s.prepare()
    s.save_preparation(d,train,ac,designs,aud,assignments,cluster_box)

    p=ROOT/"STEP29_SPATIAL_FOLD_METRICS.csv"
    metrics=pd.read_csv(p)
    extra=[]
    for prefix in ["training","validation","inner_search_training"]:
        extra += [f"{prefix}_{k}" for k in ["x_min_utm","x_max_utm","y_min_utm","y_max_utm","bbox_width_km","bbox_height_km"]]
    for prefix in ["training","validation","test"]:
        extra += [f"{prefix}_nn_{k}" for k in ["min_m","median_m","p05_m"]]

    historic=s.historical_review2_rows()
    nonhistoric=metrics[metrics.status!="historical_reference_only"].copy()
    # The historical rows are regenerated only from the saved Step 17 OOF
    # prediction file; no model is retrained.
    nonhistoric=nonhistoric[~nonhistoric.design.eq("step17_historical_5km_2km_full_cohort")]
    # Make the finalizer idempotent when the metrics CSV already has these
    # enrichment fields from an earlier finalization.
    nonhistoric=nonhistoric.drop(columns=[c for c in extra if c in nonhistoric.columns])
    regular=nonhistoric[~nonhistoric.design.eq("geographic_cluster_holdout")].merge(
        aud[["design","repeat_seed","fold"]+extra],on=["design","repeat_seed","fold"],how="left",validate="many_to_one")
    cluster=nonhistoric[nonhistoric.design.eq("geographic_cluster_holdout")].copy()
    cl=s._cluster_holdout(d,train)
    for col in extra:
        if col in cl:cluster[col]=cl[col]
    combined=pd.concat([pd.DataFrame(historic),regular,cluster],ignore_index=True,sort=False)
    tn,fp,fn=combined["tn"],combined["fp"],combined["fn"]
    pp=tn/(tn+fn).where((tn+fn)!=0)
    pr=tn/(tn+fp).where((tn+fp)!=0)
    combined["perennial_precision"]=pp
    combined["perennial_recall"]=pr
    combined["perennial_f1"]=2*pp*pr/(pp+pr).where((pp+pr)!=0)
    # A successful fit on a one-class outer test fold is retained, but its
    # threshold-free binary ranking metrics are undefined and marked as such.
    mask=(combined.status=="valid") & (~combined.test_has_both_classes.fillna(False))
    combined.loc[mask,"status"]="valid_single_class_test"
    combined.to_csv(p,index=False)
    s._plot_performance(combined.to_dict(orient="records"))
    print(f"Finalized {len(combined)} fold/model rows; no model fitting performed.")
    print("Added train/validation/test extents, within-role nearest-neighbour spacing, cluster-holdout assignments, and single-class-test status.")


if __name__=="__main__":main()
