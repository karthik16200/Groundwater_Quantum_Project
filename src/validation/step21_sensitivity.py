"""
Step 21, Part C - Sensitivity (feature-group ablation).
Only terrain and hydrology groups exist in this project (rainfall, soil, geology, LULC, NDVI,
lineaments were never obtained - see MISSING_DATA.md); this script ablates what is ACTUALLY available
and explicitly states what cannot be tested. Same spatial CV, same RF protocol as every other
ablation already in step17_model_comparison.csv - reused here for a fair, apples-to-apples comparison.
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/models")); sys.path.insert(0, str(ROOT / "src/validation"))
from step17_common import *
from spatial_cv import load_well_status, make_folds
from sklearn.ensemble import RandomForestClassifier

OUT = ROOT / "outputs"

TERRAIN = ["elevation_m", "slope_deg", "profile_curvature", "twi", "aspect_sin", "aspect_cos"]
HYDROLOGY = ["drainage_density_km_per_km2", "dist_to_drainage_m", "dist_to_waterbody_m"]
GROUPS = {
    "full_8layer_9channel (baseline, = step17 RF row)": CHANNEL_NAMES,
    "terrain_only (elevation+slope+curvature+twi+aspect)": TERRAIN,
    "hydrology_only (drainage density+dist_drainage+dist_waterbody)": HYDROLOGY,
    "terrain_without_elevation": [c for c in TERRAIN if c != "elevation_m"],
    "hydrology_without_dist_waterbody": [c for c in HYDROLOGY if c != "dist_to_waterbody_m"],
}
NOT_AVAILABLE = ["rainfall", "soil", "geology/lithology", "LULC", "NDVI", "lineaments"]


def rf(seed=SEED):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=seed)


def main():
    w = load_well_status(); y = w.y.values
    P, C, rc = extract_patches(w); Xc = encode_channels(C)
    col = {n: i for i, n in enumerate(CHANNEL_NAMES)}
    fold, block, splits = make_folds(w)

    rows = []
    for gname, feats in GROUPS.items():
        idx = [col[f] for f in feats]
        oof = np.full(len(w), np.nan)
        for tr, te in splits:
            m = rf().fit(Xc[tr][:, idx], y[tr])
            oof[te] = m.predict_proba(Xc[te][:, idx])[:, 1]
        mm = metrics_row(y, oof)
        rows.append(dict(feature_group=gname, n_channels=len(idx), channels=",".join(feats),
                         roc_auc=mm["roc_auc"], pr_auc_dry=mm["pr_auc_dry"], balanced_accuracy=mm["balanced_accuracy"],
                         macro_f1=mm["macro_f1"], dry_precision=mm["dry_precision"], dry_recall=mm["dry_recall"]))
        print(gname, "->", {k: round(v, 3) for k, v in rows[-1].items() if k in ("roc_auc", "pr_auc_dry", "balanced_accuracy", "macro_f1")})

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "metrics/step21_feature_group_sensitivity.csv", index=False)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [g.split(" (")[0] for g in res.feature_group]
    xw = np.arange(len(res)); width = 0.2
    for i, metric in enumerate(["roc_auc", "pr_auc_dry", "balanced_accuracy", "macro_f1"]):
        ax.bar(xw + i * width, res[metric], width, label=metric)
    ax.set_xticks(xw + 1.5 * width); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_title("Feature-group ablation (Random Forest, same 5-fold spatial CV)\nOnly terrain+hydrology exist - see report for the 6 unavailable groups")
    ax.legend(fontsize=8); plt.tight_layout()
    plt.savefig(OUT / "figures/step21_feature_group_sensitivity.png", dpi=150); plt.close()

    note = {"not_available_feature_groups": NOT_AVAILABLE,
            "reason": "never obtained for this project - see MISSING_DATA.md and STEP19_DATA_INTEGRATION_REPORT.md",
            "fabricated_substitute_used": False}
    (OUT / "metrics/step21_sensitivity_unavailable_groups.json").write_text(json.dumps(note, indent=1))
    print("\nNOT available, honestly excluded from ablation:", NOT_AVAILABLE)


if __name__ == "__main__":
    main()
