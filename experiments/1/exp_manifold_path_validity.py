"""Does projecting the integration path onto the feasible set repair it?

The straight-line integration path between two feasible endpoints preserves every
linear and convex constraint, and breaks the derived ones: a rate is a quotient
and a length variance is a square, and interpolating either independently of its
operands leaves the manifold. This measures both paths under the SAME full
constraint check, per constraint family, and reports what each repairs.

It also measures what the repair costs. Projecting bends the path, so the
attribution must accumulate the true tangent and the completeness identity
becomes an empirical bound. Both are recorded here rather than asserted:

  * full-check validity of every evaluation point, per family, per path
  * the completeness residual of the resulting attributions, per path
  * impossible-attribution mass, which must stay exactly zero under projection

Points are taken from the explainer itself, so what is scored is the path that
is actually deployed rather than a reconstruction of it.

Run:
    PA_EXP1_RESULTS_ROOT=experiments/1/results/leakage_safe \
    uv run --no-sync python experiments/1/exp_manifold_path_validity.py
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

from config import load_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from models import load_models  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP  # noqa: E402

from pa_xai import get_schema  # noqa: E402
from pa_xai.core.alignment import align_schema, tcp_label_value_for  # noqa: E402
from pa_xai.core.validity import ALL_CATEGORIES, validity_report  # noqa: E402
from pa_xai.ig.explainer import ProtocolAwareIG  # noqa: E402

DATASETS = ["cic-ids-2017", "cse-cic-ids2018", "unsw-nb15"]


def score_path(points_raw: np.ndarray, schema, encoding: str) -> dict:
    """Full-check and per-family validity over every point of a path."""
    rep = validity_report(points_raw, schema, protocol_encoding=encoding)
    out = {"n_points": int(points_raw.shape[0]), "full_check_valid": float(rep.valid_rate)}
    violate = rep.category_rates()
    per = {}
    for cat in ALL_CATEGORIES:
        n_inst = int(rep.per_constraint_instances.get(cat, 0))
        if n_inst == 0:
            continue          # the schema carries no constraint of this family
        per[cat] = {"valid": float(1.0 - float(violate.get(cat, 0.0))),
                    "n_constraints": n_inst}
    out["per_family"] = per
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--n-flows", type=int, default=200)
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--out", default="experiments/1/results/leakage_safe/manifold_path_validity.json")
    args = ap.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = []

    for ds in args.datasets.split(","):
        ds = ds.strip()
        if not ds:
            continue
        print(f"\n=== {ds} ===", flush=True)
        bundle = load_dataset(ds, cfg.data)
        schema = align_schema(get_schema(DATASET_SCHEMA_MAP[ds]), bundle.feature_names)
        if schema.protocol_index is None:
            print(f"[{ds}] no protocol column; skipped", flush=True)
            continue

        dnn, _, _, _ = load_models(
            cfg.models_dir, bundle.dataset_name, bundle.X_train.shape[1],
            bundle.num_classes, cfg.dnn, device, models=["dnn"],
            expected_split_mode=bundle.split_info.get("split_mode"),
        )
        tcp_val = tcp_label_value_for(schema)

        rng = np.random.default_rng(0)
        idx = rng.choice(len(bundle.X_test), min(args.n_flows, len(bundle.X_test)),
                         replace=False)
        X = bundle.X_test[idx].astype(np.float64)

        rec = {"dataset": ds, "n_flows": int(len(idx)), "n_steps": int(args.n_steps),
               "n_population": int(len(bundle.X_test)), "paths": {}}

        for mode in ("straight", "manifold"):
            ig = ProtocolAwareIG(
                schema=schema, model=dnn, X_train=bundle.X_train,
                path_mode=mode, scaler=bundle.scaler, tcp_label_value=tcp_val,
            )
            all_points, deltas, imp_mass = [], [], []
            for row in X:
                with torch.no_grad():
                    logits = dnn(torch.tensor(row[None, :], dtype=torch.float32,
                                              device=device))
                target = int(logits.argmax(dim=1).item())
                all_points.append(ig.path_points(row, target, args.n_steps))
                res = ig.explain_instance(row, target=target, n_steps=args.n_steps,
                                          return_convergence_delta=True)
                attr = np.asarray(res.attributions).ravel()
                deltas.append(abs(float(res.convergence_delta))
                              if getattr(res, "convergence_delta", None) is not None
                              else float("nan"))
                imp = ig._impossible_indices(row)
                tot = float(np.abs(attr).sum())
                imp_mass.append(float(np.abs(attr[imp]).sum() / tot) if tot > 0 and len(imp) else 0.0)

            pts = np.vstack(all_points)
            encoding, *_ = ig._resolve_encoding(
                row * (bundle.scaler.data_max_ - bundle.scaler.data_min_) + bundle.scaler.data_min_
            )
            scored = score_path(pts, schema, encoding)
            d = np.asarray(deltas, dtype=float)
            scored["completeness_abs_delta_mean"] = float(np.nanmean(d))
            scored["completeness_abs_delta_max"] = float(np.nanmax(d))
            scored["impossible_mass_mean"] = float(np.mean(imp_mass))
            scored["impossible_mass_max"] = float(np.max(imp_mass))
            rec["paths"][mode] = scored

            print(f"[{ds}/{mode}] full-check {scored['full_check_valid']*100:.3f}%  "
                  f"completeness |delta| mean {scored['completeness_abs_delta_mean']:.4g} "
                  f"max {scored['completeness_abs_delta_max']:.4g}  "
                  f"impossible mass max {scored['impossible_mass_max']:.3g}", flush=True)

        records.append(rec)
        del bundle
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(records, indent=2))
        print(f"[checkpoint] wrote {len(records)} record(s) to {out}", flush=True)

    print("MANIFOLD_PATH_VALIDITY_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
