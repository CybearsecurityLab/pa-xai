#!/usr/bin/env python3
"""PA-LIME v2 runner — the pre-registered 2x2 (docs/PREREG_PA_LIME_V2.md, §3.4).

Exposes all four arms of the frozen 2x2 behind CLI flags:

    {neighborhood: fuzzer | projection} x {width_basis: d | d_eff}

    | Arm | --neighborhood | --width-basis |
    |-----|----------------|---------------|
    | A (deployed PA-LIME) | fuzzer     | d      |
    | B                    | projection | d      |
    | C                    | fuzzer     | d_eff  |
    | D                    | projection | d_eff  |

This module is IMPORTABLE (``from pa_lime_v2_runner import ARMS, build_explainer,
run_arm, arm_kwargs``) and CLI-runnable. It does NOT run a scored/full
experiment: ``--smoke`` exercises every arm on tiny synthetic arrays without
loading any dataset, and ``--help`` works without importing heavy deps. The
scored path is intentionally guarded behind ``--scored`` and raises
``NotImplementedError`` here so no full run can be launched by accident (per the
P0.5 build-only constraint).

Output root (only used if a future scored path writes anything):
``$PA_EXP1_RESULTS_ROOT`` (default ``experiments/1/results``). Append-only.
"""

from __future__ import annotations

import argparse
import os

# ---------------------------------------------------------------------------
# The frozen 2x2. Keys are the arm letters; values are the (neighborhood,
# width_basis) kwargs handed to ProtocolAwareLIME.explain_batch / explain_instance.
# NO arms beyond these four (frozen decision rule, §3.4).
# ---------------------------------------------------------------------------
ARMS: dict[str, dict[str, str]] = {
    "A": {"neighborhood": "fuzzer", "width_basis": "d"},      # deployed PA-LIME
    "B": {"neighborhood": "projection", "width_basis": "d"},
    "C": {"neighborhood": "fuzzer", "width_basis": "d_eff"},
    "D": {"neighborhood": "projection", "width_basis": "d_eff"},
}


def arm_for(neighborhood: str, width_basis: str) -> str:
    """Return the arm letter for a (neighborhood, width_basis) pair."""
    for letter, kw in ARMS.items():
        if kw["neighborhood"] == neighborhood and kw["width_basis"] == width_basis:
            return letter
    raise ValueError(
        f"({neighborhood!r}, {width_basis!r}) is not one of the four frozen arms; "
        f"allowed: {sorted(ARMS.values(), key=str)}"
    )


def arm_kwargs(arm: str) -> dict[str, str]:
    """Return the explain_* kwargs for an arm letter ('A'..'D')."""
    try:
        return dict(ARMS[arm.upper()])
    except KeyError:
        raise ValueError(f"unknown arm {arm!r}; choose one of {sorted(ARMS)}") from None


def results_root() -> str:
    """Output root for any (future) scored writes; append-only. Env-overridable."""
    return os.environ.get("PA_EXP1_RESULTS_ROOT", "experiments/1/results")


def build_explainer(schema, X_train=None, tcp_label_value=None, scaler=None):
    """Construct a ProtocolAwareLIME. Arms are selected at explain time (the arm
    only changes explain_* kwargs), so one explainer serves all four cells."""
    from pa_xai import ProtocolAwareLIME

    return ProtocolAwareLIME(
        schema, X_train=X_train, tcp_label_value=tcp_label_value, scaler=scaler,
    )


def run_arm(
    explainer,
    X_explain,
    predict_fn,
    *,
    neighborhood: str,
    width_basis: str,
    num_samples: int = 2000,
    n_jobs: int | None = None,
    predict_batch_size: int | None = 32768,
):
    """Run one arm of the 2x2 over ``X_explain`` and return the ExplanationResults.

    Thin wrapper over ``explainer.explain_batch`` that just forwards the arm's
    ``neighborhood`` / ``width_basis`` selectors. Selectable + importable; no I/O.
    """
    return explainer.explain_batch(
        X_explain,
        predict_fn,
        num_samples=num_samples,
        n_jobs=n_jobs,
        predict_batch_size=predict_batch_size,
        neighborhood=neighborhood,
        width_basis=width_basis,
    )


# ---------------------------------------------------------------------------
# Smoke path: synthetic, memory-gated, no dataset load.
# ---------------------------------------------------------------------------
def _smoke_schema():
    """A tiny CIC-like schema with one TCP-only (pinnable) discrete flag."""
    from pa_xai.core.schemas import DatasetSchema, HierarchicalConstraint

    return DatasetSchema(
        name="smoke",
        feature_names=["proto", "duration", "pkt_max", "pkt_mean", "pkt_min", "syn_flag"],
        protocol_feature="proto",
        non_negative_features=["duration", "pkt_max", "pkt_mean", "pkt_min", "syn_flag"],
        tcp_only_features=["syn_flag"],
        discrete_features=["syn_flag"],
        hierarchical_constraints=[HierarchicalConstraint("pkt_max", "pkt_mean", "pkt_min")],
        protocol_encoding="integer",
    )


def _smoke(num_samples: int = 400) -> int:
    """Exercise all four arms on synthetic UDP flows; print a per-arm summary."""
    import numpy as np

    schema = _smoke_schema()
    rng = np.random.default_rng(0)
    # UDP flows (proto=17): syn_flag is protocol-impossible -> d_eff = d - 1.
    X_train = np.column_stack([
        np.full(500, 17.0),
        rng.uniform(0, 100, 500),
        rng.uniform(40, 80, 500),
        rng.uniform(20, 60, 500),
        rng.uniform(0, 20, 500),
        rng.integers(0, 2, 500).astype(float),
    ])
    X_explain = X_train[:4].copy()

    def predict_fn(X):
        z = 0.1 * X[:, 1] + 0.5 * X[:, 2]
        p1 = 1.0 / (1.0 + np.exp(-(z - z.mean())))
        return np.column_stack([1.0 - p1, p1])

    explainer = build_explainer(schema, X_train=X_train)
    print(f"PA-LIME v2 smoke: d={X_explain.shape[1]}, num_samples={num_samples}, "
          f"results_root={results_root()}")
    ok = True
    for letter, kw in ARMS.items():
        np.random.seed(123)  # arm-comparable neighborhoods
        results = run_arm(
            explainer, X_explain, predict_fn,
            num_samples=num_samples, n_jobs=1, **kw,
        )
        attrs = np.asarray([r.attributions for r in results])
        # Impossible mass on the syn_flag column must be exactly 0 (valid subspace).
        syn_idx = schema.feature_names.index("syn_flag")
        imp_mass = float(np.abs(attrs[:, syn_idx]).max())
        status = "OK" if imp_mass == 0.0 else "FAIL(imp_mass!=0)"
        ok = ok and imp_mass == 0.0
        print(f"  arm {letter} [{kw['neighborhood']:>10} / {kw['width_basis']:>5}]: "
              f"{len(results)} explanations, impossible_mass={imp_mass:.3e} -> {status}")
    print("SMOKE PASS" if ok else "SMOKE FAIL")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--neighborhood", choices=["fuzzer", "projection"], default="fuzzer",
                   help="neighborhood generator (arm selector)")
    p.add_argument("--width-basis", choices=["d", "d_eff"], default="d",
                   help="kernel-width basis (arm selector)")
    p.add_argument("--arm", choices=sorted(ARMS), default=None,
                   help="select an arm letter directly (overrides the two flags above)")
    p.add_argument("--num-samples", type=int, default=400, help="neighborhood size (smoke)")
    p.add_argument("--smoke", action="store_true",
                   help="run the synthetic smoke over all four arms (no dataset load)")
    p.add_argument("--scored", action="store_true",
                   help="(guarded) run the scored 2x2 — intentionally not implemented here")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.arm is not None:
        kw = arm_kwargs(args.arm)
        neighborhood, width_basis = kw["neighborhood"], kw["width_basis"]
    else:
        neighborhood, width_basis = args.neighborhood, args.width_basis

    if args.smoke:
        return _smoke(num_samples=args.num_samples)

    if args.scored:
        raise NotImplementedError(
            "The scored PA-LIME v2 run is intentionally guarded in this build-only "
            "phase (P0.5). Selected arm "
            f"{arm_for(neighborhood, width_basis)} "
            f"(neighborhood={neighborhood}, width_basis={width_basis}). Wire the "
            "scored path to the frozen prereg (docs/PREREG_PA_LIME_V2.md) before running."
        )

    print(f"Selected arm {arm_for(neighborhood, width_basis)}: "
          f"neighborhood={neighborhood}, width_basis={width_basis}. "
          f"Nothing to do (use --smoke for the synthetic check, or --scored once wired). "
          f"results_root={results_root()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
