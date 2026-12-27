"""
Step 17 - Quantum-inspired CNN (nested, leakage-safe) + budget-matched random-search control.

PRE-DECLARED RULES (written before any QI-CNN result was seen):
  * Fitness = mean PR-AUC (DRY positive) over 2 buffered inner spatial folds computed ONLY inside the
    outer training fold. The outer test fold is never touched by the optimiser.
  * The QIEA and random search get the same number of distinct fitness evaluations.
  * Final-map model rule: the model with the highest pooled out-of-fold PR-AUC among
    {Random Forest, DNN, CNN, QI-CNN}; ties/overlapping CIs are reported as such, not resolved by fiat.

Search space (15 bits): 8 layer-mask bits (aspect controls sin+cos together) | 2 bits patch size {5,7,9,11}
  | 1 bit conv1 filters {8,16} | 1 bit conv2 filters {16,32} | 1 bit dense {16,32} | 1 bit dropout {0.2,0.4}
  | 1 bit learning rate {1e-3,3e-3}.  Epochs fixed at 8.

Run: python3 src/models/step17_run_qi_cnn.py
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "optimization"))
from step17_common import *
from spatial_cv import load_well_status, make_folds, BUFFER_M
from qiea import QIEA, random_search
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold

OUT = ROOT / "outputs"; N_BITS = 15
SIZES = [5, 7, 9, 11]
# encoded channel order: [elev, slope, curv, twi, dd, dtd, dtw, asp_sin, asp_cos]; layer order: [elev, slope, aspect, curv, twi, dd, dtd, dtw]
LAYER_TO_CH = {0: [0], 1: [1], 2: [7, 8], 3: [2], 4: [3], 5: [4], 6: [5], 7: [6]}

def decode(bits):
    mask = bits[:8]; chans = sorted(c for i in range(8) if mask[i] for c in LAYER_TO_CH[i])
    b = lambda s, e: int("".join(map(str, bits[s:e])), 2)
    return dict(layers=[BAND_NAMES[i] for i in range(8) if mask[i]], channels=chans, patch=SIZES[b(8, 10)],
                f1=[8, 16][bits[10]], f2=[16, 32][bits[11]], dense=[16, 32][bits[12]], dropout=[0.2, 0.4][bits[13]], lr=[1e-3, 3e-3][bits[14]])

def inner_folds(idx, xy, y, block, n=2, seed=SEED):
    sg = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed); tree = cKDTree(xy[idx]); out = []
    for a, b in sg.split(idx, y[idx], groups=block[idx]):
        near = set(np.concatenate(tree.query_ball_point(xy[idx][b], r=BUFFER_M)))
        out.append((idx[[i for i in a if i not in near]], idx[b]))
    return out

def fit_predict(cfg, Z, y, tr, te, seed, epochs=8):
    set_seeds(seed)
    X = crop(Z, cfg["patch"])[..., cfg["channels"]]
    m = build_cnn(cfg["patch"], len(cfg["channels"]), cfg["f1"], cfg["f2"], cfg["dense"], cfg["dropout"], cfg["lr"])
    m.fit(X[tr], y[tr], epochs=epochs, batch_size=128, class_weight=class_weight(y[tr]), verbose=0)
    return m, m.predict(X[te], verbose=0).ravel()

def make_fitness(Z, y, folds):
    def fit(bits):
        if bits[:8].sum() == 0: return -1.0
        cfg = decode(bits); s = []
        for j, (a, b) in enumerate(folds):
            _, p = fit_predict(cfg, Z, y, a, b, SEED + j)
            s.append(average_precision_score(y[b], p) if y[b].sum() > 0 else 0.0)
        return float(np.mean(s))
    return fit

def main(pop=6, gens=7):
    w = load_well_status(); y = w.y.values; xy = w[["x_utm", "y_utm"]].values
    fold, block, splits = make_folds(w)
    P, C, rc = extract_patches(w); Xp = encode_channels(P)
    oof = pd.DataFrame({"sample_id": w.sample_id, "fold": fold, "qi_cnn": np.nan, "random_search_cnn": np.nan})
    ck = OUT / "metrics/step17_qi_checkpoints"; ck.mkdir(exist_ok=True); t0 = time.time()
    for k, (tr, te) in enumerate(splits):
        f = ck / f"fold{k}.json"
        if f.exists():
            r = json.loads(f.read_text()); oof.loc[te, "qi_cnn"] = r["qi_test_scores"]; oof.loc[te, "random_search_cnn"] = r["rs_test_scores"]; continue
        Z = PatchScaler().fit(Xp[tr]).transform(Xp)
        folds = inner_folds(tr, xy, y, block); fit = make_fitness(Z, y, folds)
        q = QIEA(N_BITS, fit, pop_size=pop, generations=gens, seed=SEED + k); qb, qf = q.run()
        rb, rf_, rh = random_search(N_BITS, fit, n_evals=q.n_evals, seed=SEED + k)
        res = {}
        for name, bits in (("qi", qb), ("rs", rb)):
            cfg = decode(bits); _, p = fit_predict(cfg, Z, y, tr, te, SEED + k); res[name] = (cfg, p)
        r = dict(fold=k, n_evals=q.n_evals, qi_inner_fitness=qf, rs_inner_fitness=rf_, qi_config=res["qi"][0], rs_config=res["rs"][0],
                 qi_history=q.history, rs_history=rh, qi_bits=[int(b) for b in qb], rs_bits=[int(b) for b in rb],
                 qi_test_scores=res["qi"][1].tolist(), rs_test_scores=res["rs"][1].tolist(),
                 qi_test_roc=metrics_row(y[te], res["qi"][1])["roc_auc"], rs_test_roc=metrics_row(y[te], res["rs"][1])["roc_auc"])
        f.write_text(json.dumps(r, default=float)); oof.loc[te, "qi_cnn"] = res["qi"][1]; oof.loc[te, "random_search_cnn"] = res["rs"][1]
        print(f"fold {k}: evals={q.n_evals} inner QIEA={qf:.3f} RS={rf_:.3f} | {time.time()-t0:.0f}s", flush=True)
    oof.to_csv(OUT / "predictions/step17_oof_predictions_qi.csv", index=False); print("saved")

if __name__ == "__main__":
    main()
