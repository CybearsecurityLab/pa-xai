"""Decisive re-measurement: is standard-LIME's J=1.0 "perfect stability" real,
or an RNG-state-reuse artifact of random_state=None under the loky backend?

The shipped stability metric (metrics.py::stability_batched) tiles samples x runs
into ONE loky-parallel explain call; LimeTabularExplainer(random_state=None) binds
the GLOBAL RandomState, which is pickled (frozen) into every worker -> identical
perturbations across "independent" runs -> J=1.0.  PA-LIME's fuzzer draws from the
in-process global RNG (state advances) -> genuine ~0.4 variation.  So the reported
Std(1.0)-vs-PA(0.34-0.78) stability CONTRAST may be a seeding/backend confound.

This script measures BOTH standard-LIME and PA-LIME stability with GENUINELY
INDEPENDENT per-run randomness (explicit distinct random_state per run, run
sequentially), on the SAME instances / same k / same num_samples.  If properly
seeded standard-LIME stability ~= PA-LIME stability, the contrast is an artifact
and the paper's "LIME perfect-stability artifact" must be reframed as evaluation
hygiene, not protocol awareness.
"""

import argparse
import json
import logging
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
from models import load_models, DNNWrapper, RFWrapper, XGBWrapper  # noqa: E402
from pa_explainers import pa_explain_lime, DATASET_SCHEMA_MAP  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("lime_stab")

RESULTS = results_root()
PERUNIT = RESULTS / "perunit"


def topk_from_imp(imp, k):
    return set(np.argsort(np.abs(imp))[::-1][:k].tolist())


def jaccard_over_runs(run_topks):
    js = []
    for i in range(len(run_topks)):
        for j in range(i + 1, len(run_topks)):
            a, b = run_topks[i], run_topks[j]
            u = len(a | b)
            js.append(len(a & b) / u if u else 1.0)
    return float(np.mean(js)) if js else 1.0


def std_lime_stability(predict_fn, X_train_sub, feature_names, num_classes, X_inst,
                       num_samples, num_features, k, n_runs):
    """std-LIME top-k stability with INDEPENDENT random_state per run.

    One explainer per run (constructed on a SUBSAMPLE of X_train so the per-call
    feature-stat init is cheap -- the full cse X_train is ~1.8M rows), reused
    across all instances. Different random_state per run => genuinely independent
    perturbation draws (the whole point: exposes whether J=1.0 was an RNG artifact).
    """
    from lime.lime_tabular import LimeTabularExplainer
    per_inst = [[] for _ in range(len(X_inst))]
    for r in range(n_runs):
        expl = LimeTabularExplainer(
            X_train_sub, feature_names=feature_names,
            class_names=[str(c) for c in range(num_classes)],
            mode="classification", discretize_continuous=False, random_state=1000 + r,
        )
        for i, x in enumerate(X_inst):
            pred = int(np.argmax(predict_fn(x.reshape(1, -1))[0]))
            e = expl.explain_instance(x, predict_fn, num_features=num_features,
                                      num_samples=num_samples, labels=[pred])
            imp = np.zeros(X_train_sub.shape[1])
            for fi, wt in e.as_map()[pred]:
                imp[fi] = abs(wt)
            per_inst[i].append(topk_from_imp(imp, k))
    # Per-sample Jaccard (shape (n_instances,)) alongside the mean, so measure()
    # can dump the per-sample array for the compute_cis bootstrap CI (S5).
    per_sample = np.asarray([jaccard_over_runs(tk) for tk in per_inst], dtype=np.float64)
    return float(np.mean(per_sample)), per_sample


def measure(ds, cfg, device, n_instances=15, n_runs=5, k=10):
    bundle = load_dataset(ds, cfg.data)
    dnn, rf, xgb, _ = load_models(cfg.models_dir, bundle.dataset_name,
                                  bundle.X_train.shape[1], bundle.num_classes,
                                  cfg.dnn, device, models=["dnn", "rf", "xgb"], expected_split_mode=bundle.split_info.get("split_mode"))
    fns = {}
    if dnn is not None: fns["DNN"] = DNNWrapper(dnn, device).predict_proba
    if rf is not None:  fns["RF"] = RFWrapper(rf, num_classes=bundle.num_classes).predict_proba
    if xgb is not None: fns["XGB"] = XGBWrapper(xgb, num_classes=bundle.num_classes).predict_proba

    rng = np.random.RandomState(0)
    idx = rng.choice(len(bundle.X_test), size=n_instances, replace=False)
    X = bundle.X_test[idx]
    ns, nf = cfg.explainer.lime_num_samples, cfg.explainer.lime_num_features
    # subsample X_train for LIME feature stats (full cse X_train ~1.8M rows -> slow init)
    sub = rng.choice(len(bundle.X_train), size=min(20000, len(bundle.X_train)), replace=False)
    X_train_sub = bundle.X_train[sub]

    rows = []
    for model_type, predict_fn in fns.items():
        std_stab, std_per_sample = std_lime_stability(
            predict_fn, X_train_sub, bundle.feature_names,
            bundle.num_classes, X, ns, nf, k, n_runs)
        # ---- PA LIME: batch ALL instances per run (one call/run amortizes fuzzer+predict setup) ----
        pa_runs = []
        for r in range(n_runs):
            np.random.seed(2000 + r)  # genuinely different draw each run
            res = pa_explain_lime(predict_fn, X, X_train_sub, ds, model_type, cfg.explainer,
                                  feature_names=bundle.feature_names, scaler=bundle.scaler)
            pa_runs.append(np.asarray(res.attributions))  # (n_instances, features)
        pa_per_sample = np.asarray([
            jaccard_over_runs([topk_from_imp(pa_runs[r][i], k) for r in range(n_runs)])
            for i in range(len(X))
        ], dtype=np.float64)
        pa_stab = float(np.mean(pa_per_sample))
        # S5: per-sample Jaccard arrays (shape (n_instances,)) for compute_cis CI.
        PERUNIT.mkdir(parents=True, exist_ok=True)
        np.savez(PERUNIT / f"lime_stability_persample_{ds}_{model_type}.npz",
                 std=std_per_sample, pa=pa_per_sample)

        logger.info(f"[{ds}] {model_type}: std-LIME(seeded)={std_stab:.3f}  PA-LIME(seeded)={pa_stab:.3f}  "
                    f"delta={pa_stab-std_stab:+.3f}")
        rows.append({"dataset": ds, "model": model_type,
                     "std_lime_stability_seeded": std_stab,
                     "pa_lime_stability_seeded": pa_stab})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cic-ids-2017", "unsw-nb15", "cse-cic-ids2018"])
    args = ap.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    for ds in args.datasets:
        # Isolate per-dataset failures so one dataset crashing does NOT abort the
        # loop and (via the merge below) leave the surviving datasets' rows intact.
        # Narrow, documented set (repo rule: no bare/broad except): OSError covers
        # missing model/data files (FileNotFoundError is a subclass); ValueError /
        # KeyError cover schema/shape mismatches and DATASET_SCHEMA_MAP misses;
        # RuntimeError covers torch/CUDA errors and loky BrokenProcessPool (a
        # RuntimeError subclass); ImportError covers pa_xai submodule loads;
        # ArithmeticError covers numerical failures. The failing dataset is logged
        # so a silent row drop is impossible.
        try:
            all_rows.extend(measure(ds, cfg, device))
        except (OSError, ValueError, KeyError, RuntimeError, ImportError, ArithmeticError) as e:
            logger.error(f"[{ds}] FAILED: {type(e).__name__}: {e}", exc_info=True)

    # MERGE semantics (never overwrite): re-running a SUBSET of datasets must NOT
    # wipe rows for datasets it did not touch (e.g. an existing nsl-kdd / iiot row
    # from a prior run). Mirror main.py::phase_evaluate's M6 fix: snapshot the
    # existing JSON, read it back keyed by row identity, update/append this run's
    # rows, write the sorted union.
    #
    # Row key = (dataset, model): measure() emits exactly one row per (dataset,
    # model) pair (std + PA stability live in the SAME row), so this pair uniquely
    # identifies a row -- there is no per-method fan-out to disambiguate.
    out_path = RESULTS / "lime_stability_remeasure.json"

    def _stab_key(row: dict) -> tuple:
        return (row.get("dataset"), row.get("model"))

    merged: dict[tuple, dict] = {}
    if out_path.exists():
        # Snapshot first (cheap insurance -- preserves the pre-merge state).
        ts = time.strftime("%Y%m%d_%H%M%S")
        snapshot_path = out_path.parent / f"{out_path.stem}_{ts}.json"
        try:
            snapshot_path.write_text(out_path.read_text())
        except OSError as e:
            logger.warning("could not snapshot %s (%s)", out_path, e)
        # Load existing rows so this run preserves the datasets it did not measure.
        try:
            existing = json.loads(out_path.read_text())
            for row in existing:
                merged[_stab_key(row)] = row
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning("could not read existing stability results %s (%s); rewriting", out_path, e)

    # New rows update/append (this run's cells win on their keys).
    for row in all_rows:
        merged[_stab_key(row)] = row

    union = sorted(merged.values(), key=lambda r: (str(r.get("dataset")), str(r.get("model"))))
    out_path.write_text(json.dumps(union, indent=2))
    logger.info(f"Stability results saved to {out_path} ({len(all_rows)} new, {len(union)} total rows)")
    all_rows = union
    print("\n===== LIME STABILITY, PROPERLY SEEDED (independent per-run randomness) =====")
    print(f"{'dataset':18} {'model':5} {'std-LIME':>9} {'PA-LIME':>9} {'delta':>7}")
    for r in all_rows:
        print(f"{r['dataset']:18} {r['model']:5} {r['std_lime_stability_seeded']:9.3f} "
              f"{r['pa_lime_stability_seeded']:9.3f} {r['pa_lime_stability_seeded']-r['std_lime_stability_seeded']:+7.3f}")
    print("\nIf std-LIME(seeded) is NOT ~1.0 and ~= PA-LIME, the shipped J=1.0 contrast is an RNG artifact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
