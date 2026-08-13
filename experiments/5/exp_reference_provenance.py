"""Why do the reference rows score below one when real flows score one?

Under the corrected quantization tolerance real test flows are valid at 1.000, so
a reference column reading 0.672 for the gradient methods and about 0.84 for both
SHAP arms is not a rounding effect. Either those rows are not the real flows they
are described as, or the check is wrong. Two candidates, both testable:

* **SMOTE.** The SHAP background is drawn from the training matrix, and that
  matrix is oversampled. A SMOTE row is an interpolation between two flows, which
  is exactly the kind of vector the audit calls unrealizable. If this is the
  cause, the pre-oversampling pool scores far higher than the training matrix.
* **Impossible-coordinate hardening.** The gradient reference is a real flow of
  the target protocol whose protocol-impossible coordinates are then overwritten
  from the explained flow, so the guarantee holds for every baseline including the
  fallback. That makes the reference a hybrid of two flows, and a quantity derived
  from the overwritten coordinates need no longer agree with them.

Both would be properties of the construction rather than defects of the check, and
both belong in the paper if true.

Run:
    PA_EXP1_RESULTS_ROOT=experiments/1/results/leakage_safe \
    uv run --no-sync python experiments/5/exp_reference_provenance.py --dataset unsw-nb15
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

from bench_config import load_exp1_config  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from models import load_models  # noqa: E402
from pa_explainers import DATASET_SCHEMA_MAP  # noqa: E402

from pa_xai import get_schema  # noqa: E402
from pa_xai.core.alignment import align_schema  # noqa: E402
from pa_xai.core.validity import quantization_steps, validity_report  # noqa: E402


def rate(X, schema, steps) -> float:
    if len(X) == 0:
        return float("nan")
    return float(validity_report(np.asarray(X, dtype=np.float64), schema,
                                 protocol_encoding=schema.protocol_encoding,
                                 feature_steps=steps).valid_rate)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="unsw-nb15")
    ap.add_argument("--n", type=int, default=20000, help="rows sampled per population")
    ap.add_argument("--out", default="experiments/5/results/reference_provenance.json")
    args = ap.parse_args()

    cfg = load_exp1_config()
    bundle = load_dataset(args.dataset, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[args.dataset]), bundle.feature_names)
    steps = quantization_steps(bundle.scaler)
    inv = bundle.scaler.inverse_transform
    rng = np.random.default_rng(0)

    def sample(X):
        X = np.asarray(X)
        if len(X) <= args.n:
            return X
        return X[rng.choice(len(X), size=args.n, replace=False)]

    out = {"dataset": args.dataset, "populations": {}}

    def note(name, X):
        r = rate(inv(sample(X)), schema, steps)
        out["populations"][name] = {"valid_rate": r, "n_available": int(len(X))}
        print(f"  {name:34s} {r:.4f}   (n available {len(X):,})", flush=True)
        return r

    print(f"{args.dataset}: reference populations", flush=True)
    note("test flows", bundle.X_test)
    train_rate = note("training matrix (as used)", bundle.X_train)

    # ---- candidate 1: oversampling ---------------------------------------
    presmote_rate = None
    try:
        from modelbank import load_presmote_train
        pre = load_presmote_train(args.dataset, cfg)
        presmote_rate = note("training pool before oversampling", pre)
    except (ImportError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"  pre-oversampling pool unavailable: {type(exc).__name__}: {exc}",
              flush=True)

    # ---- candidate 2: the hardened gradient reference ---------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dnn, _, _, _ = load_models(cfg.models_dir, bundle.dataset_name,
                               bundle.X_train.shape[1], bundle.num_classes, cfg.dnn,
                               device, models=["dnn"],
                               expected_split_mode=bundle.split_info.get("split_mode"))
    from pa_xai.ig.explainer import ProtocolAwareIG
    # Constructed exactly as the deployed explainer is, including the path mode, so
    # the references examined here are the ones the attributions actually used.
    ig = ProtocolAwareIG(
        schema, dnn, np.asarray(bundle.X_train, dtype=np.float32),
        scaler=bundle.scaler,
        path_mode=getattr(cfg.explainer, "ig_path_mode", "manifold"),
    )

    anchors = sample(bundle.X_test)[:2000]
    with torch.no_grad():
        targets = dnn(torch.tensor(np.asarray(anchors, dtype=np.float32)).to(device)
                      ).argmax(1).cpu().numpy()
    picked, hardened = [], []
    for row, t in zip(anchors, targets):
        base = ig._baselines_cp.get((int(t), float(row[schema.protocol_index])))
        if base is None:
            base = ig._baselines[int(t)]
        picked.append(base)
        hardened.append(ig._select_baseline(np.asarray(row, dtype=np.float64), int(t)))
    r_picked = note("gradient reference, as selected", np.array(picked))
    r_hard = note("gradient reference, after hardening", np.array(hardened))

    out["verdicts"] = {
        "oversampling": (
            "not testable here" if presmote_rate is None else
            "the training matrix is the cause: the pre-oversampling pool scores higher"
            if presmote_rate - train_rate > 0.05 else
            "oversampling does not explain the training matrix's rate"),
        "hardening": (
            "hardening is the cause: overwriting the impossible coordinates breaks "
            "relations the selected flow satisfied"
            if r_picked - r_hard > 0.05 else
            "hardening is not the cause; the selected flows already score this way"),
    }
    for k, v in out["verdicts"].items():
        print(f"  VERDICT {k}: {v}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}", flush=True)
    print("REFERENCE_PROVENANCE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
