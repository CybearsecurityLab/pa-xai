"""Verification scaffold for the FULL PA GUARANTEE (100% protocol-aware attribution).

Asserts that every PA XAI method places ZERO attribution mass on protocol-impossible
features for protocol-mismatched (non-TCP) flows, without regressing speed or the
SHAP local-accuracy identity.

This file is structured so the LIME and gradient agents can add their checks without
conflict: ``verify_shap()`` is implemented here; ``verify_lime()`` / ``verify_gradient()``
are stubs guarded by ``--methods``.  Each method function returns a list of result
dicts; ``main`` aggregates, prints a PASS table and exits nonzero on any failure.

Usage:
    uv run --no-sync python experiments/1/verify_pa_100.py --methods shap \
        --datasets cic-ids-2017 cse-cic-ids2018 unsw-nb15 [--n-flows 30]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from _results_root import results_root

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import load_config                       # noqa: E402
from data_loader import load_dataset                 # noqa: E402
from models import load_models                       # noqa: E402
from pa_xai.core.schemas import get_schema, _is_tcp, TCP_PROTOCOL_INT  # noqa: E402
from pa_xai.core.alignment import align_schema, tcp_label_value_for    # noqa: E402
from pa_xai.core.constraints import impossible_indices_for            # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP         # noqa: E402
from exp_impossible_mass import impossible_mass      # noqa: E402

RESULTS = results_root()
TIMINGS_PATH = RESULTS / "verify_pa_100_timings.json"

# Correctness-bar tolerances.
MASS_TOL = 1e-6          # per-row max impossible mass, NEW path
ADD_TREE_TOL = 1e-3      # tree additivity (exact algorithm)
ADD_DEEP_TOL = 1e-2      # deep additivity (approximate DeepSHAP), relative
TOPK = 10
TCP_OVERLAP_MIN = 6      # >= 6/10 top-10 overlap on TCP flows vs old path
SPEED_TOL = 0.10         # NEW per-sample ms within +10% of OLD

# In-scope datasets (intact protocol column after alignment).
DEFAULT_DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"]


# ---------------------------------------------------------------------------
# Shared setup helpers
# ---------------------------------------------------------------------------

def _select_flows(bundle, schema, n_nontcp: int, n_tcp: int, seed: int = 42):
    """Return (X_nontcp, X_tcp): scaled test flows split by protocol."""
    pidx = schema.protocol_index
    raw_proto = bundle.scaler.inverse_transform(bundle.X_test)[:, pidx]
    is_tcp = np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw_proto])
    rng = np.random.RandomState(seed)
    nontcp_idx = np.where(~is_tcp)[0]
    tcp_idx = np.where(is_tcp)[0]
    nsel = rng.choice(nontcp_idx, size=min(n_nontcp, len(nontcp_idx)), replace=False)
    tsel = (rng.choice(tcp_idx, size=min(n_tcp, len(tcp_idx)), replace=False)
            if len(tcp_idx) else np.empty(0, dtype=int))
    return bundle.X_test[nsel], bundle.X_test[tsel]


def _per_row_max_mass(attrs: np.ndarray, impossible_idx) -> float:
    """Per-row MAX (not mean) impossible mass fraction — the acceptance metric."""
    a = np.abs(attrs)
    total = a.sum(axis=1)
    total[total == 0] = 1.0
    frac = a[:, impossible_idx].sum(axis=1) / total
    return float(frac.max()) if len(frac) else 0.0


def _top_overlap(a: np.ndarray, b: np.ndarray, k: int = TOPK) -> float:
    """Mean top-k feature-index overlap count between two attribution matrices."""
    out = []
    for ra, rb in zip(np.abs(a), np.abs(b)):
        sa = set(np.argsort(ra)[::-1][:k])
        sb = set(np.argsort(rb)[::-1][:k])
        out.append(len(sa & sb))
    return float(np.mean(out)) if out else float(k)


# ---------------------------------------------------------------------------
# SHAP verification
# ---------------------------------------------------------------------------

def _build_shap(schema, model, bundle, backend, scaler, n_background, summary_k):
    from pa_xai import ProtocolAwareSHAP
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    return ProtocolAwareSHAP(
        schema, model, bundle.X_train, bundle.y_train,
        backend=backend, n_background=n_background,
        tcp_label_value=tcp_label_value,
        scaler=scaler, background_summary_k=summary_k,
    )


def _shap_tree_native(model, background, X, expl_helper):
    """OLD path: native TreeExplainer on the (unenforced) master background, no projection."""
    import shap
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        old = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
        sv = old.shap_values(X, check_additivity=False)
    preds = expl_helper._predict_classes_tree(X)
    return expl_helper._extract_batch(sv, preds, len(X))


def _shap_deep_native(expl_helper, X, device):
    """OLD path: native Deep/GradientExplainer on the master background, no projection."""
    import shap
    import warnings
    base_model, use_grad = expl_helper._get_deep_model()
    bg = torch.tensor(expl_helper._background, dtype=torch.float32).to(device)
    prev = torch.backends.cudnn.enabled
    if use_grad:
        torch.backends.cudnn.enabled = False
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            old = (shap.GradientExplainer(base_model, bg) if use_grad
                   else shap.DeepExplainer(base_model, bg))
            xt = torch.tensor(X, dtype=torch.float32).to(device)
            sv = old.shap_values(xt) if use_grad else old.shap_values(xt, check_additivity=False)
            with torch.no_grad():
                preds = torch.argmax(base_model(xt), dim=1).cpu().numpy()
    finally:
        if use_grad:
            torch.backends.cudnn.enabled = prev
    return expl_helper._extract_batch(sv, preds, len(X))


def _tree_additivity(expl, model, X_udp, schema, results, tag):
    """Tree exact additivity: shap check_additivity=True + manual identity (RF proba)."""
    import shap
    import warnings
    raw_p = expl._raw_protocol(X_udp)
    resid = 0.0
    ok = True
    is_rf = hasattr(model, "predict_proba") and not hasattr(model, "get_booster")
    for key in np.unique(raw_p):
        rows = np.where(raw_p == key)[0][:20]
        Xg = expl._project_instances(X_udp[rows], int(key))
        explr = expl._get_tree_explainer(int(key))
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                explr.shap_values(Xg, check_additivity=True)
        except Exception as e:  # shap raises AssertionError-like on violation
            ok = False
            resid = max(resid, 1.0)
            results.append(("FAIL", tag, f"tree check_additivity raised: {type(e).__name__}"))
        if is_rf:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                sv = explr.shap_values(Xg, check_additivity=False)
            ev = np.asarray(explr.expected_value)
            proba = model.predict_proba(Xg)
            sv_arr = np.stack(sv, 0) if isinstance(sv, list) else sv  # (C,N,D) or (N,D,C)
            for i in range(len(Xg)):
                for c in range(proba.shape[1]):
                    phi = sv_arr[c, i] if sv_arr.ndim == 3 and sv_arr.shape[0] == proba.shape[1] else sv_arr[i, :, c]
                    resid = max(resid, abs(phi.sum() + ev[c] - proba[i, c]))
    status = "PASS" if (ok and resid < ADD_TREE_TOL) else "FAIL"
    results.append((status, tag, f"tree additivity residual={resid:.2e} (tol {ADD_TREE_TOL})"))
    return resid


def _deep_additivity(expl, base_model, X_udp, device, results, tag):
    """Deep additivity (approximate): |Σφ_c + ev_c - f_c(x)| relative < 1e-2 on predicted class."""
    import warnings
    key = int(expl._raw_protocol(X_udp[:1])[0])
    rows = X_udp[:min(20, len(X_udp))]
    explr, bg = expl._get_deep_explainer(key)
    use_grad = expl._deep_use_gradient
    Xp = expl._project_instances(rows, key)
    prev = torch.backends.cudnn.enabled
    if use_grad:
        torch.backends.cudnn.enabled = False
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            xt = torch.tensor(Xp, dtype=torch.float32).to(device)
            sv = explr.shap_values(xt) if use_grad else explr.shap_values(xt, check_additivity=False)
            with torch.no_grad():
                fx = base_model(xt).cpu().numpy()
                ev = base_model(bg).mean(0).cpu().numpy()
    finally:
        if use_grad:
            torch.backends.cudnn.enabled = prev
    sv_arr = np.stack(sv, 0) if isinstance(sv, list) else sv
    preds = fx.argmax(1)
    rel = 0.0
    for i in range(len(Xp)):
        c = int(preds[i])
        phi = sv_arr[c, i] if (sv_arr.ndim == 3 and sv_arr.shape[0] == fx.shape[1]) else sv_arr[i, :, c]
        lhs = phi.sum() + ev[c]
        denom = max(abs(fx[i, c]), 1e-6)
        rel = max(rel, abs(lhs - fx[i, c]) / denom)
    status = "PASS" if rel < ADD_DEEP_TOL else "FAIL"
    results.append((status, tag, f"deep additivity rel residual={rel:.2e} (tol {ADD_DEEP_TOL})"))
    return rel


def verify_shap(ds, bundle, schema, models, device, args, results, timings):
    """SHAP checks (plan §5 items 1-5, 7). Appends (status, tag, detail) to results."""
    dnn, rf, xgb_model = models
    imp_udp = schema.tcp_only_indices  # impossible set for non-TCP CIC flows
    X_udp, X_tcp = _select_flows(bundle, schema, args.n_flows, args.n_tcp)
    n_bg, sk = args.n_background, args.background_summary_k

    tree_specs = [("RF", rf), ("XGB", xgb_model)]
    for mname, model in tree_specs:
        if model is None:
            results.append(("SKIP", f"{ds}/SHAP-{mname}", "model not on disk"))
            continue
        expl = _build_shap(schema, model, bundle, "tree", bundle.scaler, n_bg, sk)

        # NEW impossible mass
        t0 = time.time()
        new_attr = expl.explain_batch_tree(X_udp)
        new_ms = (time.time() - t0) / len(X_udp) * 1000
        new_max = _per_row_max_mass(new_attr, imp_udp)
        new_mean, new_top, _, _ = impossible_mass(new_attr, imp_udp)

        # OLD impossible mass + timing (native, unenforced background, no projection)
        t0 = time.time()
        old_attr = _shap_tree_native(model, expl._background, X_udp, expl)
        old_ms = (time.time() - t0) / len(X_udp) * 1000
        old_mean, old_top, _, _ = impossible_mass(old_attr, imp_udp)

        status = "PASS" if (new_max < MASS_TOL and new_top == 0.0) else "FAIL"
        results.append((status, f"{ds}/SHAP-{mname}",
                        f"impossible mass OLD={old_mean:.4f}->NEW max={new_max:.2e} mean={new_mean:.2e}; "
                        f"top10 OLD={old_top:.3f}->NEW={new_top:.3f}"))

        # Instance-projection no-op on real flows
        raw_p = expl._raw_protocol(X_udp)
        noop = 0.0
        for key in np.unique(raw_p):
            rows = np.where(raw_p == key)[0]
            noop = max(noop, float(np.max(np.abs(expl._project_instances(X_udp[rows], int(key)) - X_udp[rows]))))
        results.append(("PASS" if noop == 0.0 else "FAIL", f"{ds}/SHAP-{mname}",
                        f"instance-projection no-op max|Δ|={noop:.2e}"))

        # Additivity
        _tree_additivity(expl, model, X_udp, schema, results, f"{ds}/SHAP-{mname}")

        # Speed
        speed_ok = new_ms <= old_ms * (1 + SPEED_TOL) or new_ms - old_ms < 0.5
        results.append(("PASS" if speed_ok else "WARN", f"{ds}/SHAP-{mname}",
                        f"per-sample ms OLD={old_ms:.2f} NEW={new_ms:.2f} (+{(new_ms/old_ms-1)*100:.0f}%)"))
        timings.append({"dataset": ds, "method": f"SHAP-{mname}", "backend": "tree",
                        "old_ms": old_ms, "new_ms": new_ms})

        # TCP non-regression (sanity: top-10 overlap + identical preds)
        if len(X_tcp):
            new_tcp = expl.explain_batch_tree(X_tcp)
            old_tcp = _shap_tree_native(model, expl._background, X_tcp, expl)
            ov = _top_overlap(new_tcp, old_tcp)
            # Projection is a no-op on TCP flows (empty impossible set), so the
            # NEW path predicts on the same rows as OLD — classes must be identical.
            key_tcp = int(expl._raw_protocol(X_tcp[:1])[0])
            pn = expl._predict_classes_tree(expl._project_instances(X_tcp, key_tcp))
            po = expl._predict_classes_tree(X_tcp)
            preds_same = bool(np.array_equal(pn, po))
            results.append(("PASS" if (ov >= TCP_OVERLAP_MIN and preds_same) else "WARN",
                            f"{ds}/SHAP-{mname}",
                            f"TCP non-regression top10 overlap={ov:.1f}/10 preds_identical={preds_same}"))

    # DNN (deep backend)
    if dnn is None:
        results.append(("SKIP", f"{ds}/SHAP-DNN", "dnn not on disk"))
        return
    expl = _build_shap(schema, dnn, bundle, "deep", bundle.scaler, n_bg, sk)
    base_model, _ = expl._get_deep_model()

    t0 = time.time()
    new_attr = expl.explain_batch_deep(X_udp)
    new_ms = (time.time() - t0) / len(X_udp) * 1000
    new_max = _per_row_max_mass(new_attr, imp_udp)
    new_mean, new_top, _, _ = impossible_mass(new_attr, imp_udp)

    t0 = time.time()
    old_attr = _shap_deep_native(expl, X_udp, device)
    old_ms = (time.time() - t0) / len(X_udp) * 1000
    old_mean, old_top, _, _ = impossible_mass(old_attr, imp_udp)

    status = "PASS" if (new_max < MASS_TOL and new_top == 0.0) else "FAIL"
    results.append((status, f"{ds}/SHAP-DNN",
                    f"impossible mass OLD={old_mean:.4f}->NEW max={new_max:.2e} mean={new_mean:.2e}; "
                    f"top10 OLD={old_top:.3f}->NEW={new_top:.3f}"))

    raw_p = expl._raw_protocol(X_udp)
    noop = 0.0
    for key in np.unique(raw_p):
        rows = np.where(raw_p == key)[0]
        noop = max(noop, float(np.max(np.abs(expl._project_instances(X_udp[rows], int(key)) - X_udp[rows]))))
    results.append(("PASS" if noop == 0.0 else "FAIL", f"{ds}/SHAP-DNN",
                    f"instance-projection no-op max|Δ|={noop:.2e}"))

    _deep_additivity(expl, base_model, X_udp, device, results, f"{ds}/SHAP-DNN")

    speed_ok = new_ms <= old_ms * (1 + SPEED_TOL) or new_ms - old_ms < 0.5
    results.append(("PASS" if speed_ok else "WARN", f"{ds}/SHAP-DNN",
                    f"per-sample ms OLD={old_ms:.2f} NEW={new_ms:.2f} (+{(new_ms/old_ms-1)*100:.0f}%)"))
    timings.append({"dataset": ds, "method": "SHAP-DNN", "backend": "deep",
                    "old_ms": old_ms, "new_ms": new_ms})

    if len(X_tcp):
        new_tcp = expl.explain_batch_deep(X_tcp)
        old_tcp = _shap_deep_native(expl, X_tcp, device)
        ov = _top_overlap(new_tcp, old_tcp)
        results.append(("PASS" if ov >= TCP_OVERLAP_MIN else "WARN", f"{ds}/SHAP-DNN",
                        f"TCP non-regression top10 overlap={ov:.1f}/10"))


# ---------------------------------------------------------------------------
# Stubs for other agents
# ---------------------------------------------------------------------------

def verify_lime(ds, bundle, schema, models, device, args, results, timings):
    """LIME agent (Agent 2) adds its checks here."""
    results.append(("SKIP", f"{ds}/LIME", "not implemented in this scaffold (Agent 2)"))


def verify_gradient(ds, bundle, schema, models, device, args, results, timings):
    """Gradient agent (Agent 3) adds IG/DeepLIFT/GradInput/Occlusion checks here."""
    results.append(("SKIP", f"{ds}/GRADIENT", "not implemented in this scaffold (Agent 3)"))


METHOD_FNS = {"shap": verify_shap, "lime": verify_lime, "gradient": verify_gradient}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--methods", nargs="+", default=["shap"], choices=list(METHOD_FNS))
    ap.add_argument("--n-flows", type=int, default=30, help="non-TCP flows per dataset")
    ap.add_argument("--n-tcp", type=int, default=10, help="TCP flows for non-regression")
    ap.add_argument("--n-background", type=int, default=100)
    ap.add_argument("--background-summary-k", type=int, default=50)
    args = ap.parse_args()

    cfg = load_config()
    # SMOTE only oversamples minority/attack rows in X_train; the benign SHAP
    # background and X_test evaluation flows are identical with it off, so we
    # disable it here purely to speed up loading of the large datasets.
    cfg.data.apply_smote = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: list[tuple[str, str, str]] = []
    timings: list[dict] = []

    for ds in args.datasets:
        print(f"\n=== {ds} ===", flush=True)
        bundle = load_dataset(ds, cfg.data)
        schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), bundle.feature_names)
        if schema.protocol_index is None or not schema.tcp_only_indices:
            results.append(("SKIP", ds, "no protocol split / no tcp_only features"))
            continue
        dnn, rf, xgb_model, _ = load_models(
            cfg.models_dir, ds, bundle.X_train.shape[1], bundle.num_classes,
            cfg.dnn, device, models=["dnn", "rf", "xgb"], expected_split_mode=bundle.split_info.get("split_mode"),
        )
        models = (dnn, rf, xgb_model)
        for m in args.methods:
            try:
                METHOD_FNS[m](ds, bundle, schema, models, device, args, results, timings)
            except Exception as e:
                import traceback
                traceback.print_exc()
                results.append(("FAIL", f"{ds}/{m.upper()}", f"exception: {type(e).__name__}: {e}"))

    # Merge-on-write (append-only results rule): load any existing timings and
    # replace/append rows keyed by (dataset, method), preserving rows produced by
    # prior runs (other datasets/methods) that this invocation did not touch.
    merged: dict[tuple, dict] = {}
    if TIMINGS_PATH.exists():
        try:
            existing = json.loads(TIMINGS_PATH.read_text())
        except (json.JSONDecodeError, OSError):
            existing = []
        for row in existing:
            merged[(row.get("dataset"), row.get("method"))] = row
    for row in timings:
        merged[(row.get("dataset"), row.get("method"))] = row
    TIMINGS_PATH.write_text(json.dumps(list(merged.values()), indent=2))

    print("\n" + "=" * 100)
    print(f"{'STATUS':6} {'CHECK':28} DETAIL")
    print("-" * 100)
    for status, tag, detail in results:
        print(f"{status:6} {tag:28} {detail}")
    print("=" * 100)
    n_fail = sum(1 for s, _, _ in results if s == "FAIL")
    n_warn = sum(1 for s, _, _ in results if s == "WARN")
    print(f"{n_fail} FAIL, {n_warn} WARN, "
          f"{sum(1 for s,_,_ in results if s=='PASS')} PASS, "
          f"{sum(1 for s,_,_ in results if s=='SKIP')} SKIP")
    print(f"Timings written to {TIMINGS_PATH}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
