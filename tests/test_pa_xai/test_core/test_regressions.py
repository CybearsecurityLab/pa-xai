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


# ---- engine capabilities added after the audit ----

def _tiny_schema():
    return DatasetSchema(
        name="t", feature_names=["proto", "syn", "dur", "pkts", "rate"],
        protocol_feature="proto", non_negative_features=["syn", "dur", "pkts", "rate"],
        tcp_only_features=["syn"], discrete_features=["proto", "syn", "pkts"],
        hierarchical_constraints=[], protocol_encoding="integer",
        cross_feature_constraints=[__import__("pa_xai").CrossFeatureConstraint("rate", "ratio", ["pkts", "dur"])],
    )


def _tiny_data(n=200, seed=0):
    from sklearn.preprocessing import MinMaxScaler
    rng = np.random.RandomState(seed)
    proto = rng.choice([6, 17], n)
    X = np.column_stack([
        proto, np.where(proto == 6, rng.randint(0, 2, n), 0),
        rng.uniform(1, 100, n), rng.randint(1, 50, n), np.zeros(n),
    ]).astype(float)
    X[:, 4] = X[:, 3] / X[:, 2]
    y = (X[:, 3] > 25).astype(int)
    sc = MinMaxScaler().fit(X)
    return X, y, sc


def test_lime_with_scaler_queries_only_valid_raw_points():
    from pa_xai import ProtocolAwareLIME
    X, y, sc = _tiny_data()
    seen = []

    def predict(Xs):
        seen.append(sc.inverse_transform(Xs))
        return np.column_stack([1 - Xs[:, 3], Xs[:, 3]])

    lime = ProtocolAwareLIME(_tiny_schema(), X_train=sc.transform(X), scaler=sc)
    x = sc.transform(X[:1])[0]
    lime.explain_instance(x, predict, num_samples=300, sigma=0.1)
    raw = seen[0]
    assert set(np.unique(raw[:, 0].round())) <= {6.0, 17.0}
    udp = raw[raw[:, 0].round() == 17]
    assert (udp[:, 1] == 0).all()                        # SYN only on TCP
    np.testing.assert_allclose(raw[:, 3], raw[:, 3].round(), atol=1e-6)  # integer pkts
    ok = raw[:, 2] > 1e-6
    np.testing.assert_allclose(raw[ok, 4], raw[ok, 3] / raw[ok, 2], rtol=1e-6)


def test_kernel_shap_repairs_rows_under_their_own_protocol():
    from pa_xai import ProtocolAwareSHAP
    X, y, sc = _tiny_data()
    seen = []

    def predict(Xs):
        raw = sc.inverse_transform(Xs)
        seen.append(raw)
        return np.column_stack([1 - raw[:, 0] / 17, raw[:, 0] / 17])

    shap = ProtocolAwareSHAP(_tiny_schema(), predict, sc.transform(X), y, backend="kernel",
                             n_background=20, scaler=sc)
    x = sc.transform(X[X[:, 0] == 6][:1])[0]
    res = shap.explain_instance(x, target=1, nsamples=200)
    raw = np.vstack(seen)
    udp = raw[raw[:, 0].round() == 17]
    assert len(udp) and (udp[:, 1] == 0).all()
    # the protocol column is now attributable (it was forced to zero before)
    assert abs(res.attributions[0]) > 1e-6


def test_ig_and_deeplift_protocol_valid_baseline_matches_protocol():
    from pa_xai import ProtocolAwareDeepLIFT
    X, y, sc = _tiny_data()
    Xs = sc.transform(X).astype(np.float32)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 2)).eval()
    xt = Xs[X[:, 0] == 6][0]
    ig = ProtocolAwareIG(_tiny_schema(), model, Xs, y_train=y, protocol_valid=True, scaler=sc)
    r = ig.explain_instance(xt, target=1, n_steps=20, return_convergence_delta=True)
    assert sc.inverse_transform(r.baseline_used[None, :])[0, 0].round() == 6
    dl = ProtocolAwareDeepLIFT(_tiny_schema(), model, Xs, y_train=y, protocol_valid=True, scaler=sc)
    r2 = dl.explain_instance(xt, target=1)
    assert sc.inverse_transform(r2.baseline_used[None, :])[0, 0].round() == 6


def test_protocol_valid_requires_y_train():
    from pa_xai import ProtocolAwareDeepLIFT
    X, y, sc = _tiny_data()
    model = nn.Sequential(nn.Linear(5, 2)).eval()
    with pytest.raises(ValueError, match="y_train"):
        ProtocolAwareIG(_tiny_schema(), model, X.astype(np.float32), protocol_valid=True)
    with pytest.raises(ValueError, match="y_train"):
        ProtocolAwareDeepLIFT(_tiny_schema(), model, X.astype(np.float32), protocol_valid=True)
