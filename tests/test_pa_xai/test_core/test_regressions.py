"""Regression tests for engine bugs found in the pre-publication audit."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from pa_xai import CIC_IDS_2017, NSL_KDD, ProtocolAwareIG
from pa_xai.core.constraints import ConstraintEnforcer
from pa_xai.core.schemas import DatasetSchema, resolve_protocol_labels


def test_enforcer_is_idempotent_on_builtin_schemas():
    """Derived features (packets/s) must be computed from rounded discrete operands."""
    rng = np.random.RandomState(0)
    schema = CIC_IDS_2017
    X = rng.uniform(0, 500, (200, len(schema.feature_names)))
    enf = ConstraintEnforcer(schema)
    once = enf.enforce(X.copy(), 6, "integer")
    twice = enf.enforce(once.copy(), 6, "integer")
    np.testing.assert_allclose(once, twice)


def test_string_encoding_defaults_to_alphabetical_labels():
    assert resolve_protocol_labels("integer") == (6, 17, 1)
    assert resolve_protocol_labels("string") == (0, 1, 2)
    assert resolve_protocol_labels("string", tcp=9) == (9, 1, 2)
    assert resolve_protocol_labels("auto", protocol_value=2) == (0, 1, 2)
    assert resolve_protocol_labels("auto", protocol_value=17) == (6, 17, 1)


def test_nsl_kdd_enforcer_uses_string_labels_by_default():
    """TCP=0, UDP=1, ICMP=2: UDP rows must not lose connection features,
    ICMP rows must, and TCP rows keep TCP-only features."""
    s = NSL_KDD
    assert s.connection_only_indices, "schema expected to define connection-only features"
    X = np.full((4, len(s.feature_names)), 5.0)
    enf = ConstraintEnforcer(s)

    udp = enf.enforce(X.copy(), 1, "string")
    assert (udp[:, s.connection_only_indices] != 0).any()

    icmp = enf.enforce(X.copy(), 2, "string")
    assert (icmp[:, s.connection_only_indices] == 0).all()

    if s.tcp_only_indices:
        tcp = enf.enforce(X.copy(), 0, "string")
        assert (tcp[:, s.tcp_only_indices] != 0).any()


def test_ig_never_interpolates_protocol_column():
    """Even when the schema omits the protocol from discrete_features, IG must
    flip it discretely: completeness holds and no path point has proto != 6/17."""
    schema = DatasetSchema(
        name="t", feature_names=["proto", "a", "b"], protocol_feature="proto",
        non_negative_features=["a", "b"], tcp_only_features=[], discrete_features=[],
        hierarchical_constraints=[], protocol_encoding="integer",
    )
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 2)).eval()
    seen = []
    model.register_forward_hook(lambda m, i, o: seen.append(i[0][:, 0].detach().clone()))
    X = np.array([[6, 1, 2], [17, 3, 1], [6, 2, 2], [17, 0.5, 0.5]], dtype=np.float32)
    ig = ProtocolAwareIG(schema, model, X)
    seen.clear()
    x = np.array([6.0, 2.0, 1.0], dtype=np.float32)
    res = ig.explain_instance(x, target=0, n_steps=20, return_convergence_delta=True)
    protos = torch.cat(seen).unique().tolist()
    assert set(protos) <= {6.0, 17.0}, protos
    assert abs(res.convergence_delta) < 1e-3


def test_schema_width_mismatch_raises():
    """A layout that differs from the schema (e.g. one-hot NSL-KDD) must not be silently constrained."""
    enf = ConstraintEnforcer(NSL_KDD)
    wrong = np.zeros((3, len(NSL_KDD.feature_names) + 80))
    with pytest.raises(ValueError, match="columns"):
        enf.enforce(wrong, 0, "string")


def test_fuzzer_accepts_zero_dim_sigma():
    from pa_xai.lime.fuzzer import DomainConstraintFuzzer
    x = np.full(len(CIC_IDS_2017.feature_names), 3.0)
    x[CIC_IDS_2017.protocol_index] = 6
    out = DomainConstraintFuzzer(CIC_IDS_2017).generate(x, 5, np.array(0.1))
    assert out.shape == (5, len(x))
