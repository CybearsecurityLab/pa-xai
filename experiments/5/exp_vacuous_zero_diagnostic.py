"""Is a baseline's zero impossible-attribution mass a guarantee, or a dead column?

Several baselines report exactly 0 mass on protocol-impossible features, the same
number the protocol-aware methods prove. The numbers are equal; the reasons are
not, and the table cannot tell them apart on its own.

For a UDP flow the TCP-only features are already zero. A method whose
neighborhood is built by zero-masking therefore never varies those coordinates:
the column is constant, a constant column carries no signal, and any linear
surrogate gives it exactly zero weight. The zero follows from the sampling scheme
meeting an already-zero feature, and it disappears the moment those features vary.

The protocol-aware guarantee is not of that kind: the deployed fuzzer RESAMPLES
the protocol column, so its neighborhood does contain rows whose protocol-specific
features are non-zero, and the surrogate still cannot place mass on the anchor's
impossible set (Theorem 1).

This script separates the two by re-running each baseline's estimator on a
neighborhood in which the impossible features DO vary, holding everything else
fixed. A method with a construction-level guarantee keeps its zero. A method
whose zero was an artifact of dead columns does not.

The variation is applied ONLY in this diagnostic. It is not how the baselines are
scored in the benchmark table, where each method runs exactly as published.

Run:
    PA_EXP1_RESULTS_ROOT=experiments/1/results/leakage_safe \
    uv run --no-sync python experiments/5/exp_vacuous_zero_diagnostic.py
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

from adapters.xnids import schema_group_index  # noqa: E402
from pa_xai import get_schema  # noqa: E402
from pa_xai.core.alignment import align_schema  # noqa: E402
from pa_xai.core.constraints import impossible_indices_for  # noqa: E402
from pa_xai.core.schemas import _is_tcp  # noqa: E402
from pa_xai.baselines.lemna import LemnaExplainer  # noqa: E402
from pa_xai.baselines.xnids import XnidsExplainer  # noqa: E402


def impossible_mass(attr: np.ndarray, imp: np.ndarray) -> float:
    tot = np.abs(attr).sum()
    return float(np.abs(attr[imp]).sum() / tot) if tot > 0 else 0.0


def vary_impossible(Z: np.ndarray, imp: np.ndarray, donors: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Make the impossible coordinates vary, using values real TCP flows take.

    Values are drawn from actual TCP flows rather than invented, so the varied
    column spans a range the model has genuinely seen.
    """
    Z = Z.copy()
    if len(donors) == 0 or len(imp) == 0:
        return Z
    pick = rng.integers(0, len(donors), size=Z.shape[0])
    Z[:, imp] = donors[np.ix_(pick, imp)]
    return Z


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="unsw-nb15")
    ap.add_argument("--n-flows", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=500)
    ap.add_argument("--out", default="experiments/5/results/vacuous_zero_diagnostic.json")
    args = ap.parse_args()

    cfg = load_config()
    bundle = load_dataset(args.dataset, cfg.data)
    schema = align_schema(get_schema(DATASET_SCHEMA_MAP[args.dataset]), bundle.feature_names)
    _, rf, _, _ = load_models(
        cfg.models_dir, bundle.dataset_name, bundle.X_train.shape[1], bundle.num_classes,
        cfg.dnn, torch.device("cpu"), models=["rf"],
        expected_split_mode=bundle.split_info.get("split_mode"),
    )
    wrapper = RFWrapper(rf, num_classes=bundle.num_classes)

    raw = bundle.scaler.inverse_transform(bundle.X_test)[:, schema.protocol_index]
    is_tcp = np.array([_is_tcp(float(p), "integer") for p in raw])
    udp_rows = np.where(~is_tcp)[0][: args.n_flows]
    donors = bundle.X_test[np.where(is_tcp)[0][:2000]].astype(np.float64)
    imp = impossible_indices_for(schema, 17.0, "integer")
    d = bundle.X_test.shape[1]

    print(f"{args.dataset}: {len(udp_rows)} UDP flows, {len(imp)} impossible features, "
          f"{len(donors)} TCP donor rows", flush=True)

    gi = schema_group_index(schema, d)
    methods = {
        "LEMNA": LemnaExplainer(wrapper.predict_proba, n_samples=args.n_samples,
                                n_components=3, seed=0),
        "xNIDS": XnidsExplainer(wrapper.predict_proba, group_index=gi,
                                n_samples=args.n_samples, seed=0),
    }

    results = {"dataset": args.dataset, "n_flows": int(len(udp_rows)),
               "n_impossible_features": int(len(imp)), "methods": {}}

    for name, ex in methods.items():
        as_published, with_variation, col_var_pub, col_var_var = [], [], [], []
        for row in udp_rows:
            x = bundle.X_test[row].astype(np.float64)
            target = int(np.asarray(wrapper.predict_proba(x[None, :])).argmax())
            rng = np.random.default_rng(0)

            Z = ex._neighborhood(x, rng)
            col_var_pub.append(float(Z[:, imp].var(axis=0).max()))
            y = np.asarray(wrapper.predict_proba(Z.astype(np.float32)))[:, target]
            as_published.append(impossible_mass(ex._fit(Z, y), imp))

            Zv = vary_impossible(Z, imp, donors, np.random.default_rng(1))
            col_var_var.append(float(Zv[:, imp].var(axis=0).max()))
            yv = np.asarray(wrapper.predict_proba(Zv.astype(np.float32)))[:, target]
            with_variation.append(impossible_mass(ex._fit(Zv, yv), imp))

        results["methods"][name] = {
            "impossible_mass_as_published": float(np.mean(as_published)),
            "impossible_mass_when_impossible_features_vary": float(np.mean(with_variation)),
            "max_column_variance_as_published": float(np.mean(col_var_pub)),
            "max_column_variance_with_variation": float(np.mean(col_var_var)),
        }
        r = results["methods"][name]
        print(f"\n{name}", flush=True)
        print(f"  as published:            mass={r['impossible_mass_as_published']:.4f}  "
              f"max column variance={r['max_column_variance_as_published']:.3e}", flush=True)
        print(f"  impossible features vary: mass={r['impossible_mass_when_impossible_features_vary']:.4f}  "
              f"max column variance={r['max_column_variance_with_variation']:.3e}", flush=True)

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}", flush=True)
    print("VACUOUS_ZERO_DIAGNOSTIC_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
