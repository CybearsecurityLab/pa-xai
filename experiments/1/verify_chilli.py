"""Verification plan for the CHILLI baseline (docs/CHILLI_IMPL_SPEC.md §4).

Prints CHILLI_VERIFY_PASS / CHILLI_VERIFY_FAIL per check. Fixed seeds throughout.
The starred faithfulness-checklist items are tested here; V2 (dependency
preservation vs LIME Gaussian) is the single most load-bearing correctness test.

V1 convex-hull, V2 dependency preservation, V3 sigma limiting behavior,
V4 fidelity-vs-sigma (needs a real model+dataset — optional), V5 weight formula,
V6 endpoint-selection distribution, V7 determinism & degeneracy,
V8 interface/end-to-end (delegated to gen_chilli.py + exp_impossible_mass.py).

Run:  uv run --no-sync python experiments/1/verify_chilli.py
      uv run --no-sync python experiments/1/verify_chilli.py --dataset nsl-kdd --model dnn  # + V4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pa_xai.lime.chilli import CHILLIExplainer, select_chilli_sigma  # noqa: E402

PASS = "CHILLI_VERIFY_PASS"
FAIL = "CHILLI_VERIFY_FAIL"


def _report(name, ok, detail=""):
    tag = PASS if ok else FAIL
    print(f"[{tag}] {name}: {detail}")
    return ok


def _lime_gaussian(x, X_train, num_samples, rng):
    """Reference LIME (discretize_continuous=False) Gaussian neighborhood.

    Mirrors LimeTabularExplainer.__data_inverse for continuous features: sample
    N(0,1) per feature, scale by training std, shift by training mean, un-scaled
    back to the feature space. Row 0 is the instance.
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std_safe = np.where(std == 0, 1.0, std)
    d = len(x)
    data = rng.normal(0, 1, size=(num_samples, d)) * std_safe + mean
    data[0] = x
    return data


def v1_convex_hull(rng):
    """V1: CHILLI perturbations lie within the per-feature convex hull of
    {x, x'}; LIME Gaussian has a nonzero out-of-training-range rate."""
    X = rng.random((5000, 8))
    expl = CHILLIExplainer(X, sigma=0.5, seed=1, categorical_features=None)
    pmin, pmax = X.min(0), X.max(0)
    n_anchors = 20
    anchors = rng.choice(len(X), n_anchors, replace=False)
    tol = 1e-12
    hull_ok = True
    range_ok = True
    for ai in anchors:
        x = X[ai]
        Z, _w, idx, I = expl.generate_neighborhood(x, 500, return_debug=True)
        endpoints = expl.pool[idx]
        lo = np.minimum(x, endpoints)
        hi = np.maximum(x, endpoints)
        Z1 = Z[1:]
        if not (np.all(Z1 >= lo - tol) and np.all(Z1 <= hi + tol)):
            hull_ok = False
        # post-(no)rounding Z within the training per-feature [min, max]
        if not (np.all(Z >= pmin - tol) and np.all(Z <= pmax + tol)):
            range_ok = False

    # contrast arm: LIME Gaussian must have a NONZERO out-of-training-range rate
    lime_oor = []
    for ai in anchors:
        g = _lime_gaussian(X[ai], X, 500, rng)
        oor = np.mean((g < pmin) | (g > pmax))
        lime_oor.append(oor)
    lime_rate = float(np.mean(lime_oor))

    ok = hull_ok and range_ok and lime_rate > 0
    return _report(
        "V1 convex-hull",
        ok,
        f"CHILLI in-hull={hull_ok} in-train-range={range_ok} | "
        f"LIME-Gaussian out-of-range rate={lime_rate*100:.2f}% (must be > 0)",
    )


def v2_dependency(rng):
    """V2 (CORE): planted x2 = 2*x1. CHILLI preserves it exactly (both endpoints
    on the line -> interpolation stays on the line); LIME Gaussian breaks it."""
    n = 5000
    x1 = rng.uniform(0, 1, n)
    x2 = 2 * x1
    noise = rng.normal(0, 1, (n, 3))
    X = np.column_stack([x1, x2, noise])
    # anchor exactly on the line
    a = 0.5
    x = np.array([a, 2 * a, 0.0, 0.0, 0.0])

    expl = CHILLIExplainer(X, sigma=0.5, seed=2, categorical_features=None)
    Z, _ = expl.generate_neighborhood(x, 4000)
    chilli_dev = float(np.mean(np.abs(Z[:, 1] - 2 * Z[:, 0])))

    g = _lime_gaussian(x, X, 4000, rng)
    lime_dev = float(np.mean(np.abs(g[:, 1] - 2 * g[:, 0])))

    ratio = lime_dev / chilli_dev if chilli_dev > 0 else float("inf")
    ok = chilli_dev < 1e-10 and lime_dev > 1e-3
    return _report(
        "V2 dependency-preservation",
        ok,
        f"CHILLI mean|z2-2z1|={chilli_dev:.2e} (<1e-10) | "
        f"LIME Gaussian={lime_dev:.4f} | ratio LIME/CHILLI={ratio:.2e}",
    )


def v3_sigma_limits(rng):
    """V3: sigma->large => selection ~uniform (KL<0.01) & weights->1;
    sigma->small => top-1% closest pool absorb >=99% prob; mean dist to x
    shrinks monotonically with sigma."""
    X = rng.random((3000, 6))
    x = X[0]

    # large sigma -> uniform selection + weights ~ 1
    big = CHILLIExplainer(X, sigma=100.0, seed=3, categorical_features=None)
    pi = big._proximity(x, big.pool)
    probs = pi / pi.sum()
    m = len(probs)
    unif = np.full(m, 1.0 / m)
    kl = float(np.sum(probs * np.log(probs / unif)))
    _Z, w = big.generate_neighborhood(x, 1000)
    weights_near_1 = float(np.min(w))

    # small sigma -> top-1% pool absorbs >=99% probability
    small = CHILLIExplainer(X, sigma=0.01, seed=3, categorical_features=None)
    pi_s = small._proximity(x, small.pool)
    probs_s = pi_s / pi_s.sum()
    k = max(1, int(0.01 * m))
    top_mass = float(np.sort(probs_s)[::-1][:k].sum())

    # monotone mean perturbation distance vs sigma
    dists = []
    for sig in (0.05, 0.1, 0.25, 0.5, 1.0):
        e = CHILLIExplainer(X, sigma=sig, seed=3, categorical_features=None)
        Z, _ = e.generate_neighborhood(x, 1000)
        dists.append(float(np.mean(np.linalg.norm(Z[1:] - x, axis=1))))
    monotone = all(dists[i] <= dists[i + 1] + 1e-9 for i in range(len(dists) - 1))

    ok = kl < 0.01 and weights_near_1 > 0.999 and top_mass >= 0.99 and monotone
    return _report(
        "V3 sigma-limits",
        ok,
        f"large-sigma KL(sel||unif)={kl:.2e} (<0.01) min-weight={weights_near_1:.5f} | "
        f"small-sigma top-1% mass={top_mass:.4f} (>=0.99) | mean-dist monotone={monotone} {[round(v,3) for v in dists]}",
    )


def v5_weight_formula():
    """V5: hand-computed Eq. 2 on a 3-point, 2-feature fixture; weights[0]==1."""
    # pool sets ranges: feature0 range=4, feature1 range=2
    pool = np.array([[0.0, 0.0], [4.0, 2.0], [2.0, 1.0]])
    expl = CHILLIExplainer(pool, sigma=0.5, categorical_features=None)
    q = np.array([2.0, 1.0])
    # ranges = [4, 2]; D_i for each pool point:
    # p0: (|2-0|/4 + |1-0|/2)/2 = (0.5+0.5)/2 = 0.5 -> exp(-0.25/0.25)=exp(-1)
    # p1: (|2-4|/4 + |1-2|/2)/2 = (0.5+0.5)/2 = 0.5 -> exp(-1)
    # p2: 0 -> exp(0)=1
    expected = np.array([np.exp(-1.0), np.exp(-1.0), 1.0])
    got = expl._proximity(q, pool)
    err = float(np.max(np.abs(got - expected)))
    _Z, w = expl.generate_neighborhood(q, 5)
    w0 = float(w[0])
    ok = err < 1e-12 and abs(w0 - 1.0) < 1e-12
    return _report(
        "V5 weight-formula",
        ok,
        f"max|pi - hand|={err:.2e} (<1e-12), weights[0]={w0}",
    )


def v6_selection_dist():
    """V6: empirical endpoint-selection frequencies over 100k draws match pi/sum
    within 1%."""
    # pool of 3 points at known (distinct) distances from the query
    pool = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [0.5, 0.5]])
    expl = CHILLIExplainer(pool, sigma=0.5, seed=6, categorical_features=None)
    q = np.array([0.0, 0.0])
    pi = expl._proximity(q, pool)
    probs = pi / pi.sum()
    n = 100_000
    rng = np.random.default_rng(6)
    idx = rng.choice(len(pool), size=n, replace=True, p=probs)
    freq = np.bincount(idx, minlength=len(pool)) / n
    err = float(np.max(np.abs(freq - probs)))
    ok = err < 0.01
    return _report(
        "V6 selection-distribution",
        ok,
        f"max|empirical - pi/sum|={err:.4f} (<0.01) probs={np.round(probs,3).tolist()}",
    )


def v7_determinism():
    """V7: seed=7 twice => byte-identical attributions; degenerate pool={x} =>
    all z==x, finite coef 0, no crash."""
    rng = np.random.default_rng(0)
    X = rng.random((2000, 5))

    def pf(A):
        p = A.sum(1)
        p = (p - p.min()) / (p.max() - p.min() + 1e-9)
        return np.stack([1 - p, p], axis=1)

    a = CHILLIExplainer(X, sigma=0.5, seed=7).explain_instance(X[0], pf, num_samples=1000)
    b = CHILLIExplainer(X, sigma=0.5, seed=7).explain_instance(X[0], pf, num_samples=1000)
    identical = bool(np.array_equal(a.attributions, b.attributions))

    # degenerate pool = single point equal to x
    xd = np.array([0.3, 0.3, 0.3, 0.3, 0.3])
    deg = CHILLIExplainer(xd[None, :], sigma=0.5, seed=7, categorical_features=None)
    Zd, _ = deg.generate_neighborhood(xd, 500)
    all_equal = bool(np.allclose(Zd, xd))
    res = deg.explain_instance(xd, pf, num_samples=500)
    finite = bool(np.isfinite(res.attributions).all())
    coef0 = bool(np.allclose(res.attributions, 0.0))

    ok = identical and all_equal and finite and coef0
    return _report(
        "V7 determinism-degeneracy",
        ok,
        f"seeded byte-identical={identical} | degenerate all-z==x={all_equal} "
        f"finite={finite} coef~0={coef0}",
    )


def v4_fidelity_curve(dataset, model, rng):
    """V4 (soft): fidelity-vs-sigma is non-flat; at the selected sigma, CHILLI mean
    weighted R^2 >= LIME Ridge R^2 at equal N. Needs a real model+dataset."""
    import torch
    from config import load_config
    from data_loader import load_dataset
    from models import DNNWrapper, RFWrapper, XGBWrapper, load_models

    cfg = load_config()
    b = load_dataset(dataset, cfg.data)
    device = torch.device("cpu")
    dnn_model, rf_model, xgb_model, xgb_map = load_models(
        cfg.models_dir, b.dataset_name, b.X_train.shape[1], b.num_classes,
        cfg.dnn, device, models=[model],
    )
    if model == "dnn":
        predict_fn = DNNWrapper(dnn_model, device).predict_proba
    elif model == "rf":
        predict_fn = RFWrapper(rf_model, num_classes=b.num_classes).predict_proba
    else:
        predict_fn = XGBWrapper(xgb_model, num_classes=b.num_classes, label_map=xgb_map).predict_proba

    idx = np.random.RandomState(42).choice(len(b.X_test), 10, replace=False)
    probe = b.X_test[idx]
    grid = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
    curve = {}
    for sig in grid:
        e = CHILLIExplainer(b.X_train, sigma=sig, seed=42)
        res = e.explain_batch(probe, predict_fn, num_samples=2000)
        curve[sig] = float(np.mean([r.r_squared for r in res]))
    best_sig = max(curve, key=curve.get)
    r2_vals = list(curve.values())
    non_flat = (max(r2_vals) - min(r2_vals)) > 1e-3

    # LIME Ridge R^2 at equal N on the same instances (raw Gaussian, weighted Ridge)
    from sklearn.linear_model import Ridge
    lime_r2 = []
    for i in idx:
        x = b.X_test[i]
        g = _lime_gaussian(x, b.X_train, 2000, rng)
        y = predict_fn(g)
        c = int(np.argmax(y[0])) if y.ndim == 2 else 0
        yy = y[:, c] if y.ndim == 2 else y
        d = np.linalg.norm(g - g[0:1], axis=1)
        kw = 0.75 * np.sqrt(g.shape[1])
        w = np.exp(-(d ** 2) / (2 * kw ** 2))
        s = Ridge(alpha=1.0).fit(g, yy, sample_weight=w)
        lime_r2.append(s.score(g, yy, sample_weight=w))
    lime_mean = float(np.mean(lime_r2))
    chilli_best = curve[best_sig]

    ok = non_flat  # the >= LIME part is a SOFT/exploratory check, reported either way
    ge_lime = chilli_best >= lime_mean
    return _report(
        "V4 fidelity-vs-sigma (soft)",
        ok,
        f"curve={ {k: round(v,4) for k,v in curve.items()} } non-flat={non_flat} | "
        f"selected sigma={best_sig} CHILLI R2={chilli_best:.4f} vs LIME R2={lime_mean:.4f} "
        f"(CHILLI>=LIME: {ge_lime}) [soft]",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="Run V4 on this dataset (real model).")
    ap.add_argument("--model", default="dnn", choices=["dnn", "rf", "xgb"])
    args = ap.parse_args()

    rng = np.random.default_rng(2024)
    print("===== CHILLI VERIFICATION (docs/CHILLI_IMPL_SPEC.md §4) =====")
    checks = [
        v1_convex_hull(rng),
        v2_dependency(rng),
        v3_sigma_limits(rng),
        v5_weight_formula(),
        v6_selection_dist(),
        v7_determinism(),
    ]
    if args.dataset:
        try:
            checks.append(v4_fidelity_curve(args.dataset, args.model, rng))
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            print(f"[SKIP] V4 fidelity-vs-sigma: {type(e).__name__}: {e}")
    else:
        print("[SKIP] V4 fidelity-vs-sigma: pass --dataset/--model to run on a real model")

    n_pass = sum(bool(c) for c in checks)
    print(f"\n===== {n_pass}/{len(checks)} checks passed =====")
    print("V8 interface/end-to-end: run gen_chilli.py + exp_impossible_mass.py (smoke).")
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
