"""Which zeros on protocol-impossible features are guarantees, and which are arithmetic?

Several methods report exactly zero attribution mass on the features a flow's
protocol cannot express. The number is identical; the reason is not, and a table
that prints them side by side claims an equivalence it has not tested.

Two ways to arrive at zero:

* **By construction.** The generator resamples the protocol column, so the
  neighborhood genuinely contains rows whose protocol-specific features are
  non-zero, and the estimator still cannot place mass on the anchor's impossible
  set. Varying those features changes nothing, because the guarantee never
  depended on them being constant.
* **By arithmetic.** On a non-TCP flow the TCP-only features are already zero.
  A zero-masking neighborhood never varies them, a linear surrogate gives a
  constant column zero weight, and a difference-based attribution subtracts zero
  from zero. Nothing is guaranteed; the zero evaporates the moment those columns
  carry signal.

This scores every method that reports a zero, plus the protocol-aware methods as
a positive control, under one probe: give the impossible features values drawn
from real TCP flows and re-measure the mass. A construction-level zero holds. An
arithmetic zero does not.

The probe deliberately builds rows no real flow could take (a non-TCP anchor
carrying TCP state). That is what makes it a counterfactual: the reported probe
values are diagnostic magnitudes, not behaviour on realizable traffic, and the
paper must never print them as the method's impossible mass.

Run:
    PA_EXP1_RESULTS_ROOT=experiments/1/results/leakage_safe \
    uv run --no-sync python experiments/5/exp_zero_provenance.py --dataset unsw-nb15
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "1"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from models import load_models, RFWrapper  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP  # noqa: E402

from pa_xai import get_schema  # noqa: E402
from pa_xai.core.alignment import align_schema  # noqa: E402
from pa_xai.core.constraints import impossible_indices_for  # noqa: E402
from pa_xai.core.schemas import _is_tcp  # noqa: E402


def impossible_mass(attr: np.ndarray, imp: np.ndarray) -> float:
    """Share of absolute attribution mass sitting on the impossible set."""
    a = np.abs(np.asarray(attr, dtype=np.float64))
    tot = a.sum()
    return float(a[imp].sum() / tot) if tot > 0 else 0.0


def fill_impossible(X: np.ndarray, imp: np.ndarray, donors: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Give the impossible coordinates values real TCP flows actually take.

    Donor values rather than invented ones, so the probed coordinates span a
    range the model has genuinely seen.
    """
    out = X.copy()
    if len(donors) == 0 or len(imp) == 0:
        return out
    pick = rng.integers(0, len(donors), size=len(out))
    out[:, imp] = donors[np.ix_(pick, imp)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="unsw-nb15")
    ap.add_argument("--only", nargs="*", default=None,
                    help="score only these methods and merge into the artifact")
    ap.add_argument("--out", default="experiments/5/results/zero_provenance.json")
    args = ap.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_dataset(args.dataset, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[args.dataset]), bundle.feature_names)

    dnn, rf, _, _ = load_models(
        cfg.models_dir, bundle.dataset_name, bundle.X_train.shape[1], bundle.num_classes,
        cfg.dnn, device, models=["dnn", "rf"],
        expected_split_mode=bundle.split_info.get("split_mode"),
    )
    rf_wrap = RFWrapper(rf, num_classes=bundle.num_classes)

    raw = bundle.scaler.inverse_transform(bundle.X_test)[:, schema.protocol_index]
    is_tcp = np.array([_is_tcp(float(p), schema.protocol_encoding) for p in raw])
    # Shuffled once under a fixed seed. The methods below stop when the mean is
    # pinned down, and they consume flows in order, so an unshuffled list would
    # make every stopping prefix the first n flows of the test split: the interval
    # would bound precision while saying nothing about representativeness.
    rows = np.where(~is_tcp)[0]
    np.random.default_rng(0).shuffle(rows)
    donors = bundle.X_test[np.where(is_tcp)[0]].astype(np.float64)
    imp = impossible_indices_for(schema, float(raw[rows[0]]), schema.protocol_encoding)
    X = bundle.X_test[rows].astype(np.float64)
    Xv = fill_impossible(X, imp, donors, np.random.default_rng(1))

    print(f"{args.dataset}: {len(rows)} non-TCP flows (every one in the test split), {len(imp)} impossible features, "
          f"{len(donors)} TCP donors", flush=True)
    print(f"  impossible-column variance in the anchors: as-is "
          f"{X[:, imp].var(axis=0).max():.3e}, probed {Xv[:, imp].var(axis=0).max():.3e}",
          flush=True)

    results = {"dataset": args.dataset, "n_flows_available": int(len(rows)),
               "n_impossible_features": int(len(imp)),
               "probe": "impossible coordinates filled from real TCP flows; the "
                        "resulting rows are counterfactual and their masses are "
                        "diagnostic magnitudes, not behaviour on real traffic",
               "methods": {}}

    def half_width(vals: list[float]) -> float:
        """95% half-width of the mean over flows, the unit that varies here."""
        a = np.asarray(vals, dtype=np.float64)
        if len(a) < 2:
            return float("inf")
        return float(1.96 * a.std(ddof=1) / np.sqrt(len(a)))

    wanted = set(args.only) if args.only else None

    def skip(name: str) -> bool:
        return wanted is not None and name not in wanted

    def record(name: str, a_asis: np.ndarray, a_probe: np.ndarray,
               n_used: int | None = None, hw: float | None = None) -> None:
        m0 = float(np.mean([impossible_mass(a, imp) for a in np.atleast_2d(a_asis)]))
        m1 = float(np.mean([impossible_mass(a, imp) for a in np.atleast_2d(a_probe)]))
        if m0 <= 1e-12:
            verdict = ("guarantee: zero survives the probe" if m1 <= 1e-12 else
                       "arithmetic: the zero held only while the columns were constant")
        else:
            verdict = "no zero to explain; mass moves with the probe"
        results["methods"][name] = {"impossible_mass_as_measured": m0,
                                    "impossible_mass_under_probe": m1,
                                    "verdict": verdict,
                                    "n_flows_scored": int(n_used if n_used is not None
                                                          else len(np.atleast_2d(a_asis))),
                                    "probe_ci95_half_width": (None if hw is None else float(hw))}
        print(f"  {name:14s} as-measured={m0:.4f}  under-probe={m1:.4f}   {verdict}",
              flush=True)

    # ---- gradient methods, standard and protocol-aware -------------------
    from explainers import explain_deeplift, explain_ig  # noqa: E402
    from pa_explainers import pa_explain_deeplift, pa_explain_ig  # noqa: E402

    for label, fn in (("std-IG", explain_ig), ("std-DeepLIFT", explain_deeplift)):
        if skip(label):
            continue
        a0 = fn(dnn, X.astype(np.float32), device, cfg.explainer).attributions
        a1 = fn(dnn, Xv.astype(np.float32), device, cfg.explainer).attributions
        record(label, a0, a1)

    for label, fn in (("PA-IG", pa_explain_ig), ("PA-DeepLIFT", pa_explain_deeplift)):
        if skip(label):
            continue
        a0 = fn(dnn, X.astype(np.float32), bundle.X_train, bundle.y_train,
                bundle.dataset_name, device, cfg.explainer, model_name="DNN",
                feature_names=list(bundle.feature_names), scaler=bundle.scaler).attributions
        a1 = fn(dnn, Xv.astype(np.float32), bundle.X_train, bundle.y_train,
                bundle.dataset_name, device, cfg.explainer, model_name="DNN",
                feature_names=list(bundle.feature_names), scaler=bundle.scaler).attributions
        record(label, a0, a1)

    # ---- the perturbation methods that report a zero ---------------------
    # A zero has to be probed wherever it is claimed, and PA-LIME and PA-SHAP claim
    # one. Both are expensive per flow, so they use the same stopping rule as the
    # surrogates below rather than a fixed count.
    from pa_explainers import pa_explain_lime, pa_explain_shap_tree  # noqa: E402

    TARGET_HW_P = 0.01
    MIN_FLOWS_P = 100
    n_p = min(len(X), 400)
    for label in ("PA-LIME", "PA-SHAP"):
        if skip(label):
            continue
        a0, a1, per_flow = [], [], []
        for k in range(0, n_p, 50):
            sl = slice(k, min(k + 50, n_p))
            if label == "PA-LIME":
                r0 = pa_explain_lime(rf_wrap.predict_proba, X[sl].astype(np.float32),
                                     bundle.X_train, bundle.dataset_name, "RF",
                                     cfg.explainer, feature_names=list(bundle.feature_names),
                                     scaler=bundle.scaler)
                r1 = pa_explain_lime(rf_wrap.predict_proba, Xv[sl].astype(np.float32),
                                     bundle.X_train, bundle.dataset_name, "RF",
                                     cfg.explainer, feature_names=list(bundle.feature_names),
                                     scaler=bundle.scaler)
            else:
                r0 = pa_explain_shap_tree(rf_wrap.model, X[sl].astype(np.float32),
                                          bundle.X_train, bundle.y_train, bundle.dataset_name,
                                          cfg.explainer, model_name="RF",
                                          feature_names=list(bundle.feature_names),
                                          scaler=bundle.scaler)
                r1 = pa_explain_shap_tree(rf_wrap.model, Xv[sl].astype(np.float32),
                                          bundle.X_train, bundle.y_train, bundle.dataset_name,
                                          cfg.explainer, model_name="RF",
                                          feature_names=list(bundle.feature_names),
                                          scaler=bundle.scaler)
            a0.extend(np.atleast_2d(r0.attributions))
            a1.extend(np.atleast_2d(r1.attributions))
            per_flow.extend(impossible_mass(a, imp) for a in np.atleast_2d(r1.attributions))
            hw = half_width(per_flow)
            print(f"  {label}: n={len(per_flow)}, half-width {hw:.4f}", flush=True)
            if len(per_flow) >= MIN_FLOWS_P and hw < TARGET_HW_P:
                break
        record(label, np.array(a0), np.array(a1), n_used=len(per_flow),
               hw=half_width(per_flow))

    # ---- the surrogate baselines that report a zero ----------------------
    from adapters.xnids import schema_group_index  # noqa: E402
    from pa_xai.baselines.lemna import LemnaExplainer  # noqa: E402
    from pa_xai.baselines.xnids import XnidsExplainer  # noqa: E402

    gi = schema_group_index(schema, X.shape[1])
    surrogates = {
        "LEMNA": LemnaExplainer(rf_wrap.predict_proba, n_samples=2000, n_components=3, seed=0),
        "xNIDS": XnidsExplainer(rf_wrap.predict_proba, group_index=gi, n_samples=2000, seed=0),
    }
    # Each surrogate explanation is a convex solve, so scoring every non-TCP flow
    # for these two is not affordable. Rather than cap at a convenient number, the
    # loop runs until the mean it reports is pinned down: it stops when the 95%
    # half-width over flows falls below TARGET_HW, and records the n and the
    # half-width it stopped at so the number carries its own justification.
    TARGET_HW = 0.01
    MIN_FLOWS = 100
    for name, ex in surrogates.items():
        if skip(name):
            continue
        a0, a1, per_flow_probe = [], [], []
        for k, (x0, x1) in enumerate(zip(X, Xv), start=1):
            for src, dest in ((x0, a0), (x1, a1)):
                t = int(np.asarray(rf_wrap.predict_proba(src[None, :])).argmax())
                dest.append(ex.explain_instance(src, target=t))
            per_flow_probe.append(impossible_mass(a1[-1], imp))
            hw = half_width(per_flow_probe)
            if k >= MIN_FLOWS and hw < TARGET_HW:
                print(f"  {name}: stopped at n={k}, 95% half-width {hw:.4f}", flush=True)
                break
            if k % 50 == 0:
                print(f"  {name}: n={k}, half-width {hw:.4f}", flush=True)
        record(name, np.array(a0), np.array(a1), n_used=len(per_flow_probe),
               hw=half_width(per_flow_probe))

    # ---- the remaining table rows ----------------------------------------
    # These do not report a zero, so there is no zero to defend, but the column
    # asks a question that is defined for any attribution: how much mass lands on
    # the impossible coordinates once those coordinates carry values a real flow
    # could take. Leaving them blank would put an unexplained dash next to a
    # measured one.
    from explainers import explain_chilli, explain_lime, explain_shap_rf  # noqa: E402

    for label in ("std-LIME", "std-SHAP", "CHILLI"):
        if skip(label):
            continue
        a0, a1, per_flow = [], [], []
        for k in range(0, min(len(X), 400), 50):
            sl = slice(k, min(k + 50, len(X)))
            if label == "std-SHAP":
                r0 = explain_shap_rf(rf_wrap.model, X[sl].astype(np.float32), cfg.explainer)
                r1 = explain_shap_rf(rf_wrap.model, Xv[sl].astype(np.float32), cfg.explainer)
            else:
                fn = explain_lime if label == "std-LIME" else explain_chilli
                r0 = fn(rf_wrap.predict_proba, X[sl].astype(np.float32), bundle.X_train,
                        list(bundle.feature_names), bundle.num_classes, "RF", cfg.explainer)
                r1 = fn(rf_wrap.predict_proba, Xv[sl].astype(np.float32), bundle.X_train,
                        list(bundle.feature_names), bundle.num_classes, "RF", cfg.explainer)
            a0.extend(np.atleast_2d(r0.attributions))
            a1.extend(np.atleast_2d(r1.attributions))
            per_flow.extend(impossible_mass(a, imp) for a in np.atleast_2d(r1.attributions))
            hw = half_width(per_flow)
            print(f"  {label}: n={len(per_flow)}, half-width {hw:.4f}", flush=True)
            if len(per_flow) >= 100 and hw < 0.01:
                break
        record(label, np.array(a0), np.array(a1), n_used=len(per_flow),
               hw=half_width(per_flow))

    # ---- DeepAID, which also reports a zero -------------------------------
    # Its attribution is |x - x*| restricted to the K selected coordinates, so the
    # zero could come from the search never selecting an impossible coordinate, or
    # from those coordinates being equal in x and x* because both are zero. Giving
    # them values separates the two, and the reference search is run on the probed
    # rows exactly as on the originals.
    from adapters.deepaid import build_benign_ae  # noqa: E402
    from bench_config import BenchmarkConfig  # noqa: E402
    from vendor.deepaid_tabular import TabularReferenceSearch  # noqa: E402

    bp = BenchmarkConfig().deepaid
    if skip("DeepAID"):
        ae = thres = searcher = None
    else:
        ae, thres, _ = build_benign_ae(bundle, bp, seed=0)
        # The autoencoder is built on the device its own config names, which is not
        # necessarily the one this script chose for the gradient methods.
        searcher = TabularReferenceSearch(ae, thres, X.shape[1], steps=bp.steps, lr=bp.lr,
                                          k=bp.k, eps=bp.eps, lbd=bp.lbd, device=bp.device)
    da0, da1, per_flow_da = [], [], []
    n_da = 0 if searcher is None else min(len(X), 400)
    for i in range(n_da):
        for src, dest in ((X[i], da0), (Xv[i], da1)):
            out = searcher.forward(np.asarray(src, dtype=np.float32),
                                   MIN=bp.ref_min, MAX=bp.ref_max)
            row = np.zeros(X.shape[1], dtype=np.float64)
            row[out["index_inc"]] = out["dense_diff"][out["index_inc"]]
            dest.append(row)
        per_flow_da.append(impossible_mass(da1[-1], imp))
        hw = half_width(per_flow_da)
        if (i + 1) >= 100 and hw < 0.01:
            print(f"  DeepAID: stopped at n={i + 1}, 95% half-width {hw:.4f}", flush=True)
            break
    if searcher is not None:
        record("DeepAID", np.array(da0), np.array(da1), n_used=len(per_flow_da),
               hw=half_width(per_flow_da))

    out_path = Path(args.out)
    if out_path.exists() and wanted is not None:
        # Adding a method must not discard the ones already measured.
        prior = json.loads(out_path.read_text())
        prior.setdefault("methods", {}).update(results["methods"])
        prior["n_flows_available"] = results["n_flows_available"]
        results = prior
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}", flush=True)
    print("ZERO_PROVENANCE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
