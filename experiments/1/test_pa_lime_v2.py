"""Unit smoke for PA-LIME v2 (the pre-registered d_eff 2x2).

Run:  uv run --no-sync python -m pytest experiments/1/test_pa_lime_v2.py -q

Asserts:
  (a) d_eff computes correctly: d_eff == d - |I_P| for a UDP flow whose only
      pinnable column (syn_flag, TCP-only) is protocol-impossible.
  (b) all four arms (A/B/C/D) are selectable/constructible and run.
  (c) arm A (fuzzer + width_basis="d") reproduces the DEPLOYED PA-LIME
      _fit_surrogate output BIT-IDENTICALLY (np.array_equal) vs an independent
      replica of the deployed math on the same seeded synthetic neighborhood.

Memory-gated: tiny synthetic arrays only; no dataset load.
"""

import os
import sys

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pa_lime_v2_runner import ARMS, arm_for, arm_kwargs, build_explainer, run_arm  # noqa: E402


def _make_schema():
    from pa_xai.core.schemas import DatasetSchema, HierarchicalConstraint

    return DatasetSchema(
        name="test_v2",
        feature_names=["proto", "duration", "pkt_max", "pkt_mean", "pkt_min", "syn_flag"],
        protocol_feature="proto",
        non_negative_features=["duration", "pkt_max", "pkt_mean", "pkt_min", "syn_flag"],
        tcp_only_features=["syn_flag"],
        discrete_features=["syn_flag"],
        hierarchical_constraints=[HierarchicalConstraint("pkt_max", "pkt_mean", "pkt_min")],
        protocol_encoding="integer",
    )


def _udp_train(rng):
    # UDP flows (proto=17): syn_flag (TCP-only) is protocol-impossible.
    return np.column_stack([
        np.full(300, 17.0),
        rng.uniform(0, 100, 300),
        rng.uniform(40, 80, 300),
        rng.uniform(20, 60, 300),
        rng.uniform(0, 20, 300),
        rng.integers(0, 2, 300).astype(float),
    ])


def _predict_fn(X):
    z = 0.1 * X[:, 1] + 0.5 * X[:, 2]
    p1 = 1.0 / (1.0 + np.exp(-(z - z.mean())))
    return np.column_stack([1.0 - p1, p1])


def _deployed_reference_attrs(explainer, neighborhood, raw_preds):
    """Independent replica of DEPLOYED PA-LIME _fit_surrogate (kw=0.75*sqrt(d),
    valid-subspace ridge fit). Mirrors explainer.py as it stood before the v2
    width_basis change; used to prove arm A is bit-identical."""
    d = neighborhood.shape[1]
    if raw_preds.ndim == 2:
        y = raw_preds[:, int(np.argmax(raw_preds[0]))]
    else:
        y = raw_preds
    query = neighborhood[0:1]
    distances = np.linalg.norm(neighborhood - query, axis=1)
    kernel_width = 0.75 * np.sqrt(d)
    weights = np.exp(-(distances ** 2) / (2 * kernel_width ** 2))
    imp_idx = explainer._impossible_indices(neighborhood)
    surrogate = Ridge(alpha=explainer.ridge_alpha)
    if imp_idx.size == 0:
        surrogate.fit(neighborhood, y, sample_weight=weights)
        return surrogate.coef_
    keep = np.setdiff1d(np.arange(d), imp_idx)
    surrogate.fit(neighborhood[:, keep], y, sample_weight=weights)
    attrs = np.zeros(d, dtype=surrogate.coef_.dtype)
    attrs[keep] = surrogate.coef_
    return attrs


# --------------------------------------------------------------------------- #
# (a) d_eff correctness
# --------------------------------------------------------------------------- #
def test_deff_equals_d_minus_IP():
    schema = _make_schema()
    rng = np.random.default_rng(1)
    X_train = _udp_train(rng)
    explainer = build_explainer(schema, X_train=X_train)

    np.random.seed(7)
    neighborhood = explainer.fuzzer.generate(X_train[0], num_samples=200, sigma=0.05)
    d = neighborhood.shape[1]

    imp_idx = explainer._impossible_indices(neighborhood)
    # Exactly one pinnable column for a UDP flow: syn_flag (TCP-only).
    syn_idx = schema.feature_names.index("syn_flag")
    assert imp_idx.tolist() == [syn_idx], imp_idx
    n_pinned = 1
    d_eff = d - int(imp_idx.size)
    assert d_eff == d - n_pinned == d - 1


def test_deff_width_actually_changes_output():
    """When |I_P|>0, width_basis='d_eff' must yield a DIFFERENT surrogate than
    'd' (proves the d_eff kernel width is wired, not a no-op)."""
    schema = _make_schema()
    rng = np.random.default_rng(2)
    X_train = _udp_train(rng)
    explainer = build_explainer(schema, X_train=X_train)

    np.random.seed(11)
    neighborhood = explainer.fuzzer.generate(X_train[0], num_samples=300, sigma=0.05)
    raw_preds = _predict_fn(neighborhood)

    r_d = explainer._fit_surrogate(neighborhood, raw_preds, 300, None, None, "d")
    r_deff = explainer._fit_surrogate(neighborhood, raw_preds, 300, None, None, "d_eff")
    assert not np.array_equal(r_d.attributions, r_deff.attributions)


# --------------------------------------------------------------------------- #
# (b) all four arms selectable / constructible
# --------------------------------------------------------------------------- #
def test_all_four_arms_selectable_and_run():
    assert set(ARMS) == {"A", "B", "C", "D"}
    schema = _make_schema()
    rng = np.random.default_rng(3)
    X_train = _udp_train(rng)
    X_explain = X_train[:3].copy()
    explainer = build_explainer(schema, X_train=X_train)

    syn_idx = schema.feature_names.index("syn_flag")
    for letter, kw in ARMS.items():
        # round-trip the selector helpers
        assert arm_for(kw["neighborhood"], kw["width_basis"]) == letter
        assert arm_kwargs(letter) == kw
        np.random.seed(21)
        results = run_arm(explainer, X_explain, _predict_fn, num_samples=200,
                          n_jobs=1, **kw)
        assert len(results) == len(X_explain)
        attrs = np.asarray([r.attributions for r in results])
        assert attrs.shape == (len(X_explain), len(schema.feature_names))
        # Impossible mass stays exactly 0 on the pinned column for every arm.
        assert np.abs(attrs[:, syn_idx]).max() == 0.0


def test_projection_neighborhood_pins_protocol_and_discrete():
    """Projection-only cloud must NOT resample the protocol/discrete columns."""
    schema = _make_schema()
    rng = np.random.default_rng(4)
    X_train = _udp_train(rng)
    explainer = build_explainer(schema, X_train=X_train)
    x = X_train[0]

    np.random.seed(5)
    proj = explainer.fuzzer.generate_projection(x, num_samples=250, sigma=0.05)
    proto_idx = schema.protocol_index
    syn_idx = schema.feature_names.index("syn_flag")
    # protocol column pinned to the flow's value on every row
    assert np.all(proj[:, proto_idx] == x[proto_idx])
    # syn_flag (TCP-only, discrete) stays 0 for a UDP flow (enforcer + no resample)
    assert np.all(proj[:, syn_idx] == 0.0)


# --------------------------------------------------------------------------- #
# (c) arm A bit-identity vs deployed PA-LIME
# --------------------------------------------------------------------------- #
def test_arm_A_bit_identical_to_deployed():
    schema = _make_schema()
    rng = np.random.default_rng(9)
    X_train = _udp_train(rng)
    explainer = build_explainer(schema, X_train=X_train)

    # One fixed, seeded synthetic neighborhood shared by both paths.
    np.random.seed(1234)
    neighborhood = explainer.fuzzer.generate(X_train[0], num_samples=400, sigma=0.05)
    raw_preds = _predict_fn(neighborhood)

    # New default path = arm A (fuzzer neighborhood already generated above).
    arm_a = explainer._fit_surrogate(neighborhood, raw_preds, 400, None, None, "d")
    reference = _deployed_reference_attrs(explainer, neighborhood, raw_preds)

    assert arm_a.attributions.shape == reference.shape
    assert np.array_equal(arm_a.attributions, reference), (
        "arm A is NOT bit-identical to deployed PA-LIME:\n"
        f"  max|Δ| = {np.abs(arm_a.attributions - reference).max()}"
    )
    # Sanity: the pinned column was actually exercised (subspace path, not fast path).
    assert explainer._impossible_indices(neighborhood).size == 1


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
