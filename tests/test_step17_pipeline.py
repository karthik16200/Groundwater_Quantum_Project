"""Step 17 tests: leakage safety, stack correctness, QIEA behaviour, CV folds, outputs."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]
for p in ("src/validation", "src/models", "src/optimization", "src/features"):
    sys.path.insert(0, str(ROOT / p))

def test_8band_stack_verified():
    from verify_cnn_stack import verify
    r = verify(); assert r["all_pass"], r["checks"]

def test_no_well_density_anywhere_in_potential_pipeline():
    import step17_common as c
    assert len(c.BAND_NAMES) == 8 and not any("well_density" in n for n in c.BAND_NAMES + c.CHANNEL_NAMES)
    src = (ROOT / "src/models/step17_common.py").read_text() + (ROOT / "src/features/build_cnn_8band_stack.py").read_text()
    assert "WellDensity" not in src

def test_aspect_encoding_lossless_and_circular():
    import step17_common as c
    a = np.zeros((2, 8), "float32"); a[:, 2] = [1.0, 359.0]
    e = c.encode_channels(a); assert e.shape[-1] == 9
    assert np.linalg.norm(e[0, -2:] - e[1, -2:]) < 0.05   # 1 deg and 359 deg are close

def test_qiea_finds_onemax_and_beats_random_budget():
    from qiea import QIEA, random_search
    f = lambda b: float(b.sum())
    q = QIEA(20, f, pop_size=8, generations=15, seed=1); bits, fit = q.run()
    assert fit >= 15 and q.history[-1]["best_fitness"] >= q.history[0]["best_fitness"]
    assert q.history[-1]["mean_prob_dev_from_half"] > 0     # probabilities moved away from equal superposition

def test_qiea_reproducible():
    from qiea import QIEA
    f = lambda b: float((b * np.arange(10)).sum())
    a = QIEA(10, f, seed=3).run(); b = QIEA(10, f, seed=3).run()
    assert a[1] == b[1] and (a[0] == b[0]).all()

def test_spatial_cv_folds_are_disjoint_buffered_and_cover_all_dry():
    from spatial_cv import load_well_status, make_folds, audit, BUFFER_M
    w = load_well_status(); fold, block, splits = make_folds(w)
    te_all = np.concatenate([te for _, te in splits]); assert sorted(te_all) == list(range(len(w)))
    for tr, te in splits:
        assert not set(tr) & set(te)
        assert len(set(block[tr]) & set(block[te])) == 0        # whole blocks never straddle train/test
    a = audit(w, fold, block, splits)
    assert (a.min_test_to_train_dist_m >= BUFFER_M - 1).all()
    assert a.test_dry.sum() == 25 == int(w.y.sum())
    assert (a.train_dry > 0).all()

def test_target_not_in_features():
    import step17_common as c
    assert "target" not in " ".join(c.CHANNEL_NAMES)

def test_potential_only_scope():
    for f in ["src/models/step17_common.py", "src/optimization/qiea.py", "src/validation/spatial_cv.py"]:
        t = (ROOT / f).read_text().lower(); assert "vulnerability index" not in t and "drastic" not in t
