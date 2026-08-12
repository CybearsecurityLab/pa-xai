#!/usr/bin/env python3
"""One-off adapter: regenerate Experiment-4 PROTOCOL-AWARE feature selections
from Experiment-1's FRESH (post-baseline-fix) PA attribution arrays, by
re-ANALYZING (not re-explaining).

Per the Appendix-F regen plan (docs/APPENDIXF_DIMRED_REGEN_PLAN.md):
  * For each of the 6 figure PA methods x 5 datasets, compute
    importance = mean|attr| over exp1's fresh (5000, n_features) arrays,
    feed it into exp4's own `_iterative_prune` (cuML RF proxy) with the
    standard XAISelectionConfig, and write the resulting PA selections.
  * Merge-update selection_summary.json in place (replace only the 6 PA
    entries; keep every other entry verbatim).
  * Reseed benchmark_partial.jsonl from the backed-up benchmark_results.json
    MINUS the PA methods whose selected index SET actually changed, so that
    `--phase benchmark` recomputes ONLY the changed PA methods and carries
    everything else (statistical + normal-XAI + Full + Occlusion/GradInput +
    unchanged-PA) over unchanged.

Does NOT edit any existing module. Read-only w.r.t. exp1. Writes only under
experiments/4/results/<ds>/{selections,benchmark_partial.jsonl}.
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

# --- path setup mirrors experiments/4/main.py ---
_exp4_dir = os.path.dirname(os.path.abspath(__file__))
_commons_dir = os.path.join(_exp4_dir, "..", "commons")
_exp1_dir = os.path.join(_exp4_dir, "..", "1")
sys.path.insert(0, _commons_dir)
sys.path.insert(0, _exp1_dir)
sys.path.insert(0, _exp4_dir)

from config import load_experiment_config  # noqa: E402
from data_loader import load_dataset as load_dataset_exp1  # noqa: E402
from xai_selection import _attributions_to_importance, _iterative_prune  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("regen_pa")

# exp4 selection method name -> exp1 attribution array basename (6 figure methods)
METHOD_TO_EXP1_ARRAY = {
    "PA-SHAP-DNN": "DNN_SHAP",
    "PA-SHAP-RF": "RF_SHAP",
    "PA-LIME-DNN": "DNN_LIME",
    "PA-LIME-RF": "RF_LIME",
    "PA-IG-DNN": "DNN_IG",
    "PA-DeepLIFT-DNN": "DNN_DeepLIFT",
}

# num_explain_samples for the calibration set (config.yaml top-level = 5000)
N_EXPLAIN = 5000

DEFAULT_ORDER = ["nsl-kdd", "cic-ids-2017", "unsw-nb15", "cic-iiot-2025", "cse-cic-ids2018"]


def _json_serialize(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def process_dataset(ds_name: str, config, backup_root: Path) -> dict:
    logger.info("=" * 60)
    logger.info(f"DATASET: {ds_name}")
    logger.info("=" * 60)

    pa_expl_dir = config.exp1_output_dir / "protocol-aware" / ds_name / "explanations"
    sel_dir = config.output_dir / ds_name / "selections"
    ds_backup = backup_root / ds_name

    # --- load dataset identically to exp4 (same YAML/config, seed 42) ---
    t_load = time.time()
    dataset = load_dataset_exp1(ds_name, config.data)
    logger.info(f"  Loaded {ds_name} in {time.time() - t_load:.1f}s; "
                f"X_train={dataset.X_train.shape} X_test={dataset.X_test.shape}")
    n_features = dataset.X_train.shape[1]

    # --- congruence assertion: exp1 explain-set == exp4's RandomState(42) draw ---
    n = min(N_EXPLAIN, len(dataset.X_test))
    expected_idx = np.random.RandomState(42).choice(len(dataset.X_test), size=n, replace=False)
    exp1_idx = np.load(pa_expl_dir / "explain_indices.npy")
    if not (exp1_idx.shape == expected_idx.shape and np.array_equal(exp1_idx, expected_idx)):
        raise AssertionError(
            f"[{ds_name}] CONGRUENCE FAILED: exp1 explain_indices "
            f"(shape {exp1_idx.shape}) != RandomState(42).choice(len(X_test)={len(dataset.X_test)}, "
            f"{n}). Fresh arrays are NOT on the same explain set -> fallback to full re-explain (plan §7)."
        )
    logger.info(f"  Congruence OK: {n} explain indices match RandomState(42) draw.")

    # --- backed-up old selection_summary (for merge) + old benchmark (for reseed) ---
    old_summary_path = ds_backup / "selections" / "selection_summary.json"
    with open(old_summary_path) as f:
        summary = json.load(f)          # list of dicts; we merge-update in place
    summary_by_name = {e["method_name"]: e for e in summary}

    results = {"dataset": ds_name, "n_features": int(n_features), "methods": {}}

    for method, arr_base in METHOD_TO_EXP1_ARRAY.items():
        arr_path = pa_expl_dir / f"{arr_base}_attributions.npy"
        arr = np.load(arr_path)
        # arrays are (n_explain, n_features) 2-D
        if arr.ndim != 2 or arr.shape[1] != n_features:
            raise AssertionError(
                f"[{ds_name}] {method}: array {arr_path.name} shape {arr.shape} "
                f"incompatible with n_features={n_features}"
            )
        importance = _attributions_to_importance(arr)  # mean|attr| over samples

        t0 = time.time()
        selected_indices, _hist = _iterative_prune(
            importance,
            dataset.X_train, dataset.y_train,
            dataset.X_val, dataset.y_val,
            dataset.feature_names,
            config.xai,
        )
        elapsed = time.time() - t0
        selected_indices = np.sort(np.asarray(selected_indices))

        # compare selected SET to old on-disk selection (from backup)
        old_idx_path = ds_backup / "selections" / f"{method}_indices.npy"
        old_indices = np.sort(np.load(old_idx_path)) if old_idx_path.exists() else None
        changed = old_indices is None or not np.array_equal(selected_indices, old_indices)

        # write new selection arrays (overwrite the 6 PA pairs only)
        np.save(sel_dir / f"{method}_indices.npy", selected_indices)
        np.save(sel_dir / f"{method}_rankings.npy", importance)

        # merge-update this method's summary entry
        summary_by_name[method] = {
            "method_name": method,
            "n_original": int(n_features),
            "n_selected": int(len(selected_indices)),
            "selection_time_s": float(elapsed),
            "selected_features": [dataset.feature_names[i] for i in selected_indices],
        }

        old_n = len(old_indices) if old_indices is not None else None
        results["methods"][method] = {
            "arr": arr_base,
            "arr_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(arr_path.stat().st_mtime)),
            "arr_shape": list(arr.shape),
            "old_n_selected": old_n,
            "new_n_selected": int(len(selected_indices)),
            "changed_set": bool(changed),
        }
        logger.info(
            f"  {method:16s} arr={arr_base:12s} ({arr_path.stat().st_mtime and 'fresh'}) "
            f"old_n={old_n} -> new_n={len(selected_indices)}  changed_set={changed}"
        )

    # --- write merged selection_summary.json (preserve original order) ---
    merged = [summary_by_name[e["method_name"]] for e in summary]
    with open(sel_dir / "selection_summary.json", "w") as f:
        json.dump(merged, f, indent=2, default=_json_serialize)
    logger.info(f"  Merged selection_summary.json written ({len(merged)} entries).")

    # --- reseed benchmark_partial.jsonl (Step B) ---
    changed_methods = {m for m, r in results["methods"].items() if r["changed_set"]}
    old_bench_path = ds_backup / "benchmark_results.json"
    with open(old_bench_path) as f:
        old_bench = json.load(f)
    # group old rows by selection_method
    rows_by_method: dict[str, list] = {}
    for row in old_bench:
        rows_by_method.setdefault(row["selection_method"], []).append(row)

    partial_path = config.output_dir / ds_name / "benchmark_partial.jsonl"
    kept = []
    with open(partial_path, "w") as f:
        for m, rows in rows_by_method.items():
            if m in changed_methods:
                continue  # force retrain
            f.write(json.dumps({"method": m, "metrics": rows}, default=_json_serialize) + "\n")
            kept.append(m)
    results["reseed"] = {
        "partial_path": str(partial_path),
        "changed_pa_methods_excluded": sorted(changed_methods),
        "methods_kept": sorted(kept),
        "n_kept": len(kept),
    }
    logger.info(
        f"  Reseeded {partial_path.name}: kept {len(kept)} methods, "
        f"excluded (will retrain): {sorted(changed_methods)}"
    )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_ORDER)
    ap.add_argument("--backup-root", required=True,
                    help="exp4_prebackup dir holding pre-fix selections + benchmark_results.json")
    ap.add_argument("--out", default=None, help="path to write JSON report of old->new")
    args = ap.parse_args()

    config = load_experiment_config(None)
    backup_root = Path(args.backup_root)

    report = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "datasets": {}}
    for ds in args.datasets:
        report["datasets"][ds] = process_dataset(ds, config, backup_root)

    out = args.out or (config.output_dir / "regen_pa_report_20260726.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2, default=_json_serialize)
    logger.info(f"ADAPTER DONE. Report written to {out}")

    # concise old->new table
    logger.info("\n==== OLD -> NEW n_selected (changed_set) ====")
    for ds, d in report["datasets"].items():
        for m, r in d["methods"].items():
            logger.info(f"  {ds:16s} {m:16s} {r['old_n_selected']} -> {r['new_n_selected']}  "
                        f"{'CHANGED' if r['changed_set'] else 'same'}")


if __name__ == "__main__":
    main()
