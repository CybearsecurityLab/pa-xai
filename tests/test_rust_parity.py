"""Parity, golden-file and end-to-end tests for the compiled hot path.

The NumPy implementation is the reference. Every test here asks the same
question in a different way: does the compiled backend produce what NumPy
produces? Where the answer cannot be "bit-for-bit" (neighborhood generation
draws from a different random stream), the test asserts the invariants and
distributions the reference guarantees instead.

Run the whole suite against both backends:

    uv run --no-sync pytest tests/test_rust_parity.py -v

Regenerate the golden files after an INTENTIONAL change to the constraint
semantics (and never to make a failing test pass):

    uv run --no-sync python tests/test_rust_parity.py --regenerate-golden
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from pa_xai.core import backend as _backend
from pa_xai.core.constraints import ConstraintEnforcer
from pa_xai.core.schemas import get_schema
from pa_xai.core.validity import ALL_CATEGORIES, validity_report
from pa_xai.lime.fuzzer import DomainConstraintFuzzer

GOLDEN_DIR = Path(__file__).parent / "golden"

# Every shipped schema, with the protocol encodings and label values that apply.
SCHEMA_CASES = [
    ("CIC-IDS-2017", "integer", (6, 17, 1)),
    ("CSE-CIC-IDS2018", "integer", (6, 17, 1)),
    ("UNSW-NB15-CICFlowMeter", "integer", (6, 17, 1)),
    ("CIC-IIoT-2025", "integer", (6, 17, 1)),
    # For a label-encoded protocol column the validity predicate hardcodes
    # (tcp=0, udp=17, icmp=1) rather than reading the caller's label values; see
    # test_label_value_asymmetry_between_enforcer_and_predicate. The enforcer must
    # be given the same triple or the two disagree.
    ("NSL-KDD", "string", (0, 17, 1)),
]
PROTOCOLS = [6.0, 17.0, 1.0]
ROW_COUNTS = [1, 7, 2000]

# enforce() is a deterministic sequence of float64 operations in both backends,
# but not the SAME sequence: NumPy makes column-wise passes, the extension makes
# one row-wise pass. Ordering differences are at the ULP level, so parity is
# asserted at 1e-9 absolute rather than exact equality.
ENFORCE_ATOL = 1e-9

requires_rust = pytest.mark.skipif(
    not _backend.rust_available(),
    reason="pa_xai_rs extension not built; run: "
    "uv run maturin build --release -m rust/pa_xai_rs/Cargo.toml",
)


def make_matrix(schema, n_rows: int, protocol: float, seed: int) -> np.ndarray:
    """A realistic random matrix: integral discrete columns, fixed protocol.

    Real flow data has integer counts, and the enforcer derives features from
    rounded operands, so uniform noise everywhere would exercise a regime the
    deployed code never sees.
    """
    rng = np.random.RandomState(seed)
    d = len(schema.feature_names)
    X = rng.uniform(-5, 50, size=(n_rows, d)).astype(np.float64)
    if schema.discrete_indices:
        X[:, schema.discrete_indices] = np.round(X[:, schema.discrete_indices])
    if schema.protocol_index is not None:
        X[:, schema.protocol_index] = protocol
    return X


class backend_env:
    """Context manager pinning ``PA_XAI_BACKEND`` for the duration of a block."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._prev = None

    def __enter__(self):
        self._prev = os.environ.get("PA_XAI_BACKEND")
        os.environ["PA_XAI_BACKEND"] = self.name
        return self

    def __exit__(self, *exc):
        if self._prev is None:
            os.environ.pop("PA_XAI_BACKEND", None)
        else:
            os.environ["PA_XAI_BACKEND"] = self._prev
        return False


# --------------------------------------------------------------------------
# Unit: the compiled schema
# --------------------------------------------------------------------------


@requires_rust
@pytest.mark.parametrize("schema_name,_enc,_labels", SCHEMA_CASES)
def test_compiled_schema_round_trip(schema_name, _enc, _labels):
    """Every shipped schema compiles, and reports the feature count it was given."""
    schema = get_schema(schema_name)
    compiled = _backend.compiled_schema(schema)
    assert compiled.n_features == len(schema.feature_names)


@requires_rust
def test_compiled_schema_rejects_out_of_range_index():
    """A malformed index dict is refused rather than read out of bounds."""
    rs = _backend.rust_module()
    schema = get_schema("CIC-IDS-2017")
    bad = schema.index_dict()
    bad["non_negative"] = [len(schema.feature_names)]  # one past the end
    with pytest.raises(ValueError, match="out of range"):
        rs.Schema.from_dict(bad)


@requires_rust
def test_compiled_schema_is_cached_on_the_schema():
    """Compiling is not repeated per call; the fuzzer hits this once per anchor."""
    schema = get_schema("CIC-IDS-2017")
    first = _backend.compiled_schema(schema)
    assert _backend.compiled_schema(schema) is first


def test_backend_selection_rejects_unknown_value():
    with backend_env("wat"):
        with pytest.raises(ValueError, match="PA_XAI_BACKEND"):
            _backend.backend_name()


def test_backend_defaults_to_numpy():
    prev = os.environ.pop("PA_XAI_BACKEND", None)
    try:
        assert _backend.backend_name() == "numpy"
    finally:
        if prev is not None:
            os.environ["PA_XAI_BACKEND"] = prev


# --------------------------------------------------------------------------
# Parity: enforcement
# --------------------------------------------------------------------------


@requires_rust
@pytest.mark.parametrize("schema_name,encoding,labels", SCHEMA_CASES)
@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("n_rows", ROW_COUNTS)
def test_enforce_parity(schema_name, encoding, labels, protocol, n_rows):
    """Compiled enforcement matches the reference to 1e-9 on every schema."""
    schema = get_schema(schema_name)
    tcp, udp, icmp = labels
    proto = protocol if encoding == "integer" else float(int(protocol) % 3)
    X = make_matrix(schema, n_rows, proto, seed=n_rows + int(protocol))
    enforcer = ConstraintEnforcer(schema)

    with backend_env("numpy"):
        ref = enforcer.enforce(X.copy(), proto, encoding, tcp, udp, icmp)
    with backend_env("rust"):
        got = enforcer.enforce(X.copy(), proto, encoding, tcp, udp, icmp)

    delta = np.max(np.abs(got - ref)) if ref.size else 0.0
    assert delta <= ENFORCE_ATOL, f"max|rust - numpy| = {delta:.3e}"


@requires_rust
@pytest.mark.parametrize("schema_name,encoding,labels", SCHEMA_CASES)
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_enforce_idempotent_under_rust(schema_name, encoding, labels, protocol):
    """Enforcing an enforced matrix does not move it.

    This is the guard on the step ORDER: the eleven steps are sequenced so that
    derived features are computed from final operands, and any reordering in the
    compiled fusion shows up here.
    """
    schema = get_schema(schema_name)
    tcp, udp, icmp = labels
    proto = protocol if encoding == "integer" else float(int(protocol) % 3)
    X = make_matrix(schema, 500, proto, seed=11)
    enforcer = ConstraintEnforcer(schema)
    with backend_env("rust"):
        once = enforcer.enforce(X.copy(), proto, encoding, tcp, udp, icmp)
        twice = enforcer.enforce(once.copy(), proto, encoding, tcp, udp, icmp)
    delta = np.max(np.abs(twice - once))
    assert delta <= 1e-6, f"not idempotent: max|delta| = {delta:.3e}"


@requires_rust
def test_enforce_preserves_float32_caller_dtype():
    """The deployed scaled-space path passes float32 and mutates in place."""
    schema = get_schema("CIC-IDS-2017")
    X = make_matrix(schema, 64, 6.0, seed=3).astype(np.float32)
    enforcer = ConstraintEnforcer(schema)
    with backend_env("rust"):
        out = enforcer.enforce(X, 6.0, "integer")
    assert out is X and X.dtype == np.float32


# --------------------------------------------------------------------------
# Parity: the validity predicate
# --------------------------------------------------------------------------


@requires_rust
@pytest.mark.parametrize("schema_name,encoding,labels", SCHEMA_CASES)
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_validity_masks_are_bit_equal(schema_name, encoding, labels, protocol):
    """Per-category masks and violation counts match the reference EXACTLY.

    Unlike enforcement these are integer and boolean outputs, so any difference
    is a semantic difference, not float noise. Exact equality is the right bar.
    """
    schema = get_schema(schema_name)
    proto = protocol if encoding == "integer" else float(int(protocol) % 3)
    X = make_matrix(schema, 1500, proto, seed=int(protocol) * 7)

    with backend_env("numpy"):
        ref = validity_report(X, schema, protocol_encoding=encoding)
    with backend_env("rust"):
        got = validity_report(X, schema, protocol_encoding=encoding)

    np.testing.assert_array_equal(got.per_row_valid, ref.per_row_valid)
    np.testing.assert_array_equal(got.per_row_violations, ref.per_row_violations)
    assert got.per_constraint_violation_counts == ref.per_constraint_violation_counts
    assert got.per_constraint_instances == ref.per_constraint_instances
    for cat in ALL_CATEGORIES:
        np.testing.assert_array_equal(
            got.per_constraint_row_masks[cat],
            ref.per_constraint_row_masks[cat],
            err_msg=f"category {cat} disagrees",
        )


@requires_rust
@pytest.mark.parametrize("schema_name,encoding,labels", SCHEMA_CASES)
@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_enforced_output_is_valid_under_rust(schema_name, encoding, labels, protocol):
    """The predicate accepts what the enforcer produces: the soundness invariant."""
    schema = get_schema(schema_name)
    tcp, udp, icmp = labels
    proto = protocol if encoding == "integer" else float(int(protocol) % 3)
    X = make_matrix(schema, 1500, proto, seed=5)
    with backend_env("rust"):
        enforced = ConstraintEnforcer(schema).enforce(
            X.copy(), proto, encoding, tcp, udp, icmp
        )
        rep = validity_report(enforced, schema, protocol_encoding=encoding)
    assert rep.valid_rate > 0.999, f"valid rate {rep.valid_rate:.4f}"


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_label_value_asymmetry_between_enforcer_and_predicate(backend):
    """Pins a real asymmetry so it cannot regress silently in either backend.

    ``ConstraintEnforcer.enforce`` honours the caller's ICMP/UDP label values,
    while the validity predicate hardcodes ``(tcp=0, udp=17, icmp=1)`` whenever
    the protocol column is label-encoded. A caller who passes the natural
    NSL-KDD triple ``(0, 1, 2)`` therefore gets output the enforcer considers
    enforced and the predicate considers 0% valid, because the six
    connection-only features are zeroed under one convention and required to be
    zeroed under the other.

    Nothing in the shipped pipeline passes those labels today, which is why the
    existing self-test does not see it. This test asserts the CURRENT behaviour
    of both backends so that a future fix has to be deliberate, and so that the
    compiled backend can never be blamed for it.
    """
    if backend == "rust" and not _backend.rust_available():
        pytest.skip("pa_xai_rs extension not built")
    schema = get_schema("NSL-KDD")
    X = make_matrix(schema, 256, 1.0, seed=5)
    with backend_env(backend):
        mismatched = ConstraintEnforcer(schema).enforce(X.copy(), 1.0, "string", 0, 1, 2)
        bad = validity_report(mismatched, schema, protocol_encoding="string")
        matched = ConstraintEnforcer(schema).enforce(X.copy(), 1.0, "string", 0, 17, 1)
        good = validity_report(matched, schema, protocol_encoding="string")
    assert bad.valid_rate == 0.0
    assert bad.per_constraint_violation_counts["connection_only_zeroing"] == 256
    assert good.valid_rate == 1.0


@requires_rust
def test_validity_detects_corruption():
    """A corrupted feature is caught and attributed to the right category."""
    schema = get_schema("CIC-IDS-2017")
    X = make_matrix(schema, 50, 6.0, seed=1)
    with backend_env("rust"):
        enforced = ConstraintEnforcer(schema).enforce(X.copy(), 6.0, "integer")
        enforced[0, schema.non_negative_indices[0]] = -1.0
        rep = validity_report(enforced, schema, protocol_encoding="integer")
    assert not rep.per_row_valid[0]
    assert rep.per_constraint_violation_counts["non_negativity"] >= 1


# --------------------------------------------------------------------------
# Golden files: both backends must reproduce a frozen expectation
# --------------------------------------------------------------------------


def golden_payload(schema_name: str, encoding: str, labels) -> dict:
    """Frozen summary of enforcement and validity for a fixed seeded input."""
    schema = get_schema(schema_name)
    tcp, udp, icmp = labels
    proto = 6.0 if encoding == "integer" else 0.0
    X = make_matrix(schema, 256, proto, seed=20260811)
    enforced = ConstraintEnforcer(schema).enforce(X.copy(), proto, encoding, tcp, udp, icmp)
    rep = validity_report(X, schema, protocol_encoding=encoding)
    return {
        "schema": schema_name,
        "n_features": len(schema.feature_names),
        # Column checksums rather than the full matrix: sensitive to any change
        # in any cell, but small enough to read in a diff.
        "enforced_col_sums": [round(float(v), 6) for v in enforced.sum(axis=0)],
        "enforced_col_mins": [round(float(v), 6) for v in enforced.min(axis=0)],
        "enforced_col_maxs": [round(float(v), 6) for v in enforced.max(axis=0)],
        "violation_counts": {
            c: int(v) for c, v in rep.per_constraint_violation_counts.items()
        },
        "violations_total": int(rep.per_row_violations.sum()),
        "valid_rows": int(rep.per_row_valid.sum()),
    }


@requires_rust
@pytest.mark.parametrize("schema_name,encoding,labels", SCHEMA_CASES)
def test_golden_file_rust(schema_name, encoding, labels):
    """The compiled backend reproduces the frozen expectation."""
    path = GOLDEN_DIR / f"{schema_name}.json"
    assert path.exists(), f"missing golden file {path}; regenerate it"
    expected = json.loads(path.read_text())
    with backend_env("rust"):
        assert golden_payload(schema_name, encoding, labels) == expected


@pytest.mark.parametrize("schema_name,encoding,labels", SCHEMA_CASES)
def test_golden_file_numpy(schema_name, encoding, labels):
    """The reference backend reproduces it too, so the file pins BEHAVIOUR.

    Without this, a golden file could silently encode a compiled-backend bug.
    """
    path = GOLDEN_DIR / f"{schema_name}.json"
    assert path.exists(), f"missing golden file {path}; regenerate it"
    expected = json.loads(path.read_text())
    with backend_env("numpy"):
        assert golden_payload(schema_name, encoding, labels) == expected


# --------------------------------------------------------------------------
# Neighborhood generation: invariants, not bit-parity
# --------------------------------------------------------------------------


def build_fuzzer(schema, n_train=20000, seed=0):
    """Synthetic training data whose protocol column matches the schema's encoding.

    A label-encoded column (NSL-KDD) carries 0/1/2, an integer-encoded one carries
    the CICFlowMeter numbers. Feeding the wrong family in makes the fuzzer and the
    validity predicate disagree about which protocol a row is, which looks like a
    backend bug and is not.
    """
    rng = np.random.RandomState(seed)
    d = len(schema.feature_names)
    X = rng.uniform(0, 100, size=(n_train, d)).astype(np.float64)
    if schema.discrete_indices:
        X[:, schema.discrete_indices] = np.round(X[:, schema.discrete_indices])
    if schema.protocol_index is not None:
        protocols = [0, 1, 2] if schema.protocol_encoding == "string" else [6, 17, 1]
        X[:, schema.protocol_index] = rng.choice(protocols, size=n_train, p=[0.6, 0.35, 0.05])
    return DomainConstraintFuzzer(schema, X_train=X), X


@requires_rust
@pytest.mark.parametrize("schema_name,encoding,labels", SCHEMA_CASES)
def test_generated_neighborhood_is_valid(schema_name, encoding, labels):
    """Every generated row satisfies the check: the PA guarantee itself."""
    schema = get_schema(schema_name)
    fuzzer, X = build_fuzzer(schema)
    with backend_env("rust"):
        nb = fuzzer.generate(X[0], 2000, 0.1)
        rep = validity_report(nb, schema, protocol_encoding=encoding)
    assert rep.valid_rate > 0.999, f"valid rate {rep.valid_rate:.4f}"


@requires_rust
def test_generated_row_zero_is_the_enforced_anchor():
    """Row 0 is the anchor after enforcement, in both backends."""
    schema = get_schema("CIC-IDS-2017")
    fuzzer, X = build_fuzzer(schema)
    anchor = X[0]
    with backend_env("numpy"):
        ref = fuzzer.generate(anchor, 32, 0.1)[0]
    with backend_env("rust"):
        got = fuzzer.generate(anchor, 32, 0.1)[0]
    np.testing.assert_allclose(got, ref, atol=1e-9)


@requires_rust
def test_generated_neighborhood_is_seed_reproducible():
    """A seed reproduces the SEQUENCE of neighborhoods, not a single cloud.

    Successive calls must differ: a fixed seed that handed every anchor the same
    noise pattern would silently collapse the variation an explanation run
    depends on. Reassigning the seed restarts the sequence, which is what makes a
    run replayable.
    """
    schema = get_schema("CIC-IDS-2017")
    fuzzer, X = build_fuzzer(schema)
    with backend_env("rust"):
        fuzzer.seed = 1234
        a1 = fuzzer.generate(X[0], 500, 0.1)
        a2 = fuzzer.generate(X[0], 500, 0.1)
        fuzzer.seed = 1234  # restart
        b1 = fuzzer.generate(X[0], 500, 0.1)
        b2 = fuzzer.generate(X[0], 500, 0.1)
        fuzzer.seed = 5678
        c1 = fuzzer.generate(X[0], 500, 0.1)

    assert not np.array_equal(a1, a2), "successive calls must not repeat one cloud"
    np.testing.assert_array_equal(a1, b1)
    np.testing.assert_array_equal(a2, b2)
    assert not np.array_equal(a1, c1), "a different seed must give a different cloud"


@requires_rust
def test_generated_rows_are_independent_of_row_scheduling():
    """Row r's values do not depend on how rows are split across threads.

    The parallel sampler derives a stream per row from the one seed. If it
    instead shared a single stream, results would vary with thread scheduling and
    nothing would be reproducible.
    """
    schema = get_schema("CIC-IDS-2017")
    fuzzer, X = build_fuzzer(schema)
    with backend_env("rust"):
        fuzzer.seed = 42
        big = fuzzer.generate(X[0], 4000, 0.1)
        fuzzer.seed = 42
        again = fuzzer.generate(X[0], 4000, 0.1)
    np.testing.assert_array_equal(big, again)


@requires_rust
def test_generated_continuous_perturbation_matches_requested_sigma():
    """Continuous columns are centred on the anchor with the requested spread.

    Checked before enforcement can distort it, by using a schema column that no
    constraint touches.
    """
    schema = get_schema("CIC-IDS-2017")
    fuzzer, X = build_fuzzer(schema)
    constrained = set(schema.discrete_indices) | {schema.protocol_index}
    for cf in schema.cross_feature_index_tuples:
        constrained.add(cf[0])
    for trip in schema.hierarchical_index_triples + schema.std_range_index_triples:
        constrained.update(trip)
    for b in schema.bounded_range_index_bounds:
        constrained.add(b[0])
    for group in schema.all_or_nothing_index_groups:
        constrained.update(group)
    for ant, cons in schema.implication_zero_index_tuples:
        constrained.add(ant)
        constrained.update(cons)
    free = [i for i in range(len(schema.feature_names)) if i not in constrained]
    assert free, "expected at least one unconstrained column to test against"

    anchor = X[0].copy()
    anchor[free] = 500.0  # far from any clamp so enforcement is a no-op here
    sigma = np.zeros(len(schema.feature_names))
    sigma[free] = 5.0
    with backend_env("rust"):
        fuzzer.seed = 7
        nb = fuzzer.generate(anchor, 20000, sigma)
    col = nb[1:, free[0]]
    assert abs(col.mean() - 500.0) < 0.3, f"mean {col.mean():.3f}"
    assert abs(col.std() - 5.0) < 0.3, f"std {col.std():.3f}"


@requires_rust
def test_generated_discrete_marginals_match_the_training_distribution():
    """Resampled discrete features follow their protocol-filtered source.

    A chi-squared style check on the empirical frequencies: the compiled sampler
    draws uniformly with replacement from the same value pool, so the generated
    marginal must track the source marginal.
    """
    schema = get_schema("CIC-IDS-2017")
    rng = np.random.RandomState(0)
    d = len(schema.feature_names)
    n_train = 20000
    X = rng.uniform(0, 100, size=(n_train, d)).astype(np.float64)
    X[:, schema.discrete_indices] = np.round(X[:, schema.discrete_indices])
    X[:, schema.protocol_index] = 6.0
    # A discrete column with a known, deliberately skewed marginal.
    target = [i for i in schema.discrete_indices if i != schema.protocol_index][0]
    X[:, target] = rng.choice([1.0, 2.0, 3.0], size=n_train, p=[0.7, 0.2, 0.1])
    fuzzer = DomainConstraintFuzzer(schema, X_train=X)

    with backend_env("rust"):
        fuzzer.seed = 99
        nb = fuzzer.generate(X[0], 40000, 0.0)
    drawn = nb[1:, target]
    # Only rows that kept protocol 6 resample from this pool.
    keep = np.round(nb[1:, schema.protocol_index]).astype(int) == 6
    drawn = drawn[keep]
    assert len(drawn) > 5000, "too few same-protocol rows to test the marginal"
    for value, expected in ((1.0, 0.7), (2.0, 0.2), (3.0, 0.1)):
        observed = float(np.mean(np.abs(drawn - value) < 0.5))
        assert abs(observed - expected) < 0.03, (
            f"value {value}: observed {observed:.3f}, expected {expected:.3f}"
        )


# --------------------------------------------------------------------------
# End to end: PA-LIME through the compiled path
# --------------------------------------------------------------------------


@requires_rust
def test_end_to_end_pa_lime_impossible_mass_is_zero():
    """The paper's headline guarantee survives the compiled backend.

    A UDP flow cannot express the TCP-only features, so a surrogate fitted on a
    protocol-aware neighborhood must place exactly zero mass on them. This is the
    property the whole engine exists to provide; it is asserted end to end rather
    than at the level of any single kernel.
    """
    from sklearn.linear_model import Ridge

    schema = get_schema("CIC-IDS-2017")
    fuzzer, X = build_fuzzer(schema)
    d = len(schema.feature_names)

    # A model that reads exactly the features a UDP flow cannot express, so a
    # domain-blind surrogate would attribute to them and this test would fail.
    w = np.zeros(d)
    w[schema.tcp_only_indices] = 1.0
    w[0] = 0.5

    def predict(Z):
        return 1.0 / (1.0 + np.exp(-(Z @ w) / 100.0))

    anchor = X[0].copy()
    anchor[schema.protocol_index] = 17.0  # UDP

    with backend_env("rust"):
        nb = fuzzer.generate(anchor, 4000, 0.1)
        rep = validity_report(nb, schema, protocol_encoding="integer")
    assert rep.valid_rate > 0.999

    udp_rows = np.round(nb[:, schema.protocol_index]).astype(int) == 17
    assert udp_rows.sum() > 100, "expected a substantial UDP subpopulation"
    y = predict(nb[udp_rows])
    surrogate = Ridge(alpha=1.0).fit(nb[udp_rows], y)

    # Within the UDP rows the TCP-only columns are pinned to 0, so they carry no
    # variance and can receive no coefficient mass.
    tcp_cols = nb[udp_rows][:, schema.tcp_only_indices]
    assert np.abs(tcp_cols).max() <= 1e-9, "TCP-only features are not pinned on UDP rows"
    mass = np.abs(surrogate.coef_)
    impossible = mass[schema.tcp_only_indices].sum()
    assert impossible / max(mass.sum(), 1e-12) < 1e-6, (
        f"impossible attribution mass {impossible:.3e}"
    )


# --------------------------------------------------------------------------
# Picklability: the deployed PA-LIME path ships the fuzzer to loky workers
# --------------------------------------------------------------------------


@requires_rust
def test_fuzzer_and_schema_stay_picklable_after_compiled_calls():
    """Using the compiled backend must not make the fuzzer unpicklable.

    PA-LIME pickles its fuzzer (schema included) to loky worker processes. If a
    compiled object were cached as an attribute, the first parent-side call would
    silently break that, and cloudpickle raises TypeError rather than
    PicklingError, so the run would crash instead of falling back to threading.
    """
    import pickle

    schema = get_schema("CIC-IDS-2017")
    fuzzer, X = build_fuzzer(schema, n_train=2000)
    with backend_env("rust"):
        fuzzer.generate(X[0], 64, 0.1)  # populates every compiled cache
        validity_report(X[:10], schema, protocol_encoding="integer")
        ConstraintEnforcer(schema).enforce(X[:10].copy(), 6.0, "integer")

    revived = pickle.loads(pickle.dumps(fuzzer))
    assert pickle.loads(pickle.dumps(schema)) is not None
    with backend_env("rust"):
        nb = revived.generate(X[0], 64, 0.1)
    assert nb.shape == (64, len(schema.feature_names))


@requires_rust
def test_refitting_the_fuzzer_invalidates_the_compiled_pools():
    """A refitted fuzzer must not keep sampling from the old pools."""
    schema = get_schema("CIC-IDS-2017")
    fuzzer, X = build_fuzzer(schema)
    target = [i for i in schema.discrete_indices if i != schema.protocol_index][0]

    with backend_env("rust"):
        fuzzer.seed = 3
        fuzzer.generate(X[0], 256, 0.0)
        # Refit on data whose discrete pool holds a single distinctive value.
        X2 = X.copy()
        X2[:, target] = 777.0
        fuzzer._build_distributions(X2)
        fuzzer.seed = 3
        nb = fuzzer.generate(X2[0], 256, 0.0)

    same_proto = np.round(nb[1:, schema.protocol_index]).astype(int) == 6
    assert same_proto.sum() > 10
    assert np.allclose(nb[1:][same_proto, target], 777.0), "stale pool still in use"


# --------------------------------------------------------------------------
# The deployed configuration: scaled space and float32
# --------------------------------------------------------------------------


class _MinMax:
    """Minimal stand-in for the fitted MinMaxScaler the pipeline passes in."""

    def __init__(self, data_min, data_max):
        self.data_min_ = np.asarray(data_min, dtype=np.float64)
        self.data_max_ = np.asarray(data_max, dtype=np.float64)


@requires_rust
def test_generate_in_scaled_space_is_valid_in_raw_units():
    """The deployed path generates scaled, enforces raw, returns scaled.

    Constraints are defined on physical units and MinMax scaling does not commute
    with them, so this round trip is where a whole class of bugs would live. It
    had no coverage at all before.
    """
    schema = get_schema("CIC-IDS-2017")
    rng = np.random.RandomState(0)
    d = len(schema.feature_names)
    raw = rng.uniform(0, 1000, size=(20000, d)).astype(np.float64)
    raw[:, schema.discrete_indices] = np.round(raw[:, schema.discrete_indices])
    raw[:, schema.protocol_index] = rng.choice([6, 17, 1], size=20000, p=[0.6, 0.35, 0.05])
    scaler = _MinMax(raw.min(axis=0), raw.max(axis=0))
    rng_ = (scaler.data_max_ - scaler.data_min_).copy()
    rng_[rng_ < 1e-12] = 1.0
    scaled = (raw - scaler.data_min_) / rng_

    fuzzer = DomainConstraintFuzzer(schema, X_train=scaled, scaler=scaler)
    with backend_env("rust"):
        fuzzer.seed = 11
        nb = fuzzer.generate(scaled[0], 2000, 0.1)
        back = nb * (scaler.data_max_ - scaler.data_min_) + scaler.data_min_
        rep = validity_report(back, schema, protocol_encoding="integer")
    assert rep.valid_rate > 0.999, f"valid rate {rep.valid_rate:.4f}"


@requires_rust
def test_enforce_float32_values_match_the_reference():
    """float32 parity is pinned by VALUE, not merely by dtype.

    The deployed scaled-space path passes float32. Both backends compute in
    float64 internally and cast back, so the tolerance is a float32 ULP scaled to
    the data, not 1e-9.
    """
    schema = get_schema("CIC-IDS-2017")
    X = make_matrix(schema, 512, 6.0, seed=17).astype(np.float32)
    enforcer = ConstraintEnforcer(schema)
    with backend_env("numpy"):
        ref = enforcer.enforce(X.copy(), 6.0, "integer")
    with backend_env("rust"):
        got = enforcer.enforce(X.copy(), 6.0, "integer")
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-3)


# --------------------------------------------------------------------------
# Non-finite inputs: CICFlowMeter emits Inf, and imputation can leave NaN
# --------------------------------------------------------------------------


@requires_rust
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_enforce_matches_reference_on_non_finite_values(bad):
    """NaN and Inf must not diverge between backends.

    Rust's f64 min/max IGNORE NaN where NumPy PROPAGATES it, so a naive clamp
    silently substitutes a bound for NaN. CICFlowMeter emits Inf rates for
    zero-duration flows, so this is a real input, not a synthetic worry.
    """
    schema = get_schema("CIC-IDS-2017")
    X = make_matrix(schema, 64, 6.0, seed=23)
    # Scatter the bad value across a column of every constraint family.
    targets = [schema.non_negative_indices[0], schema.bounded_range_index_bounds[0][0]]
    targets += list(schema.hierarchical_index_triples[0])
    targets += list(schema.std_range_index_triples[0])
    for j, col in enumerate(targets):
        X[j % X.shape[0], col] = bad

    enforcer = ConstraintEnforcer(schema)
    with backend_env("numpy"):
        ref = enforcer.enforce(X.copy(), 6.0, "integer")
    with backend_env("rust"):
        got = enforcer.enforce(X.copy(), 6.0, "integer")
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    np.testing.assert_allclose(got[~np.isnan(ref)], ref[~np.isnan(ref)], atol=1e-9)


@requires_rust
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_validity_matches_reference_on_non_finite_protocol(bad):
    """A non-finite protocol value must gate identically in both backends.

    NumPy's ``round(x).astype(int)`` sends NaN to INT64_MIN; a saturating Rust
    cast would send it to 0, which under label encoding IS the TCP label.
    """
    schema = get_schema("NSL-KDD")
    X = make_matrix(schema, 64, 0.0, seed=29)
    X[0, schema.protocol_index] = bad
    with backend_env("numpy"):
        ref = validity_report(X, schema, protocol_encoding="string")
    with backend_env("rust"):
        got = validity_report(X, schema, protocol_encoding="string")
    np.testing.assert_array_equal(got.per_row_valid, ref.per_row_valid)
    for cat in ALL_CATEGORIES:
        np.testing.assert_array_equal(
            got.per_constraint_row_masks[cat],
            ref.per_constraint_row_masks[cat],
            err_msg=f"category {cat} disagrees on a {bad} protocol",
        )


@requires_rust
def test_validity_parity_with_mixed_protocols_per_row():
    """Per-row protocol gating, not just a single-protocol matrix.

    Every other parity test pins the protocol column to one value, so per-row
    gate selection was never compared between backends.
    """
    schema = get_schema("CIC-IDS-2017")
    rng = np.random.RandomState(31)
    X = make_matrix(schema, 3000, 6.0, seed=31)
    X[:, schema.protocol_index] = rng.choice([6, 17, 1], size=3000)
    with backend_env("numpy"):
        ref = validity_report(X, schema, protocol_encoding="integer")
    with backend_env("rust"):
        got = validity_report(X, schema, protocol_encoding="integer")
    np.testing.assert_array_equal(got.per_row_valid, ref.per_row_valid)
    np.testing.assert_array_equal(got.per_row_violations, ref.per_row_violations)
    for cat in ALL_CATEGORIES:
        np.testing.assert_array_equal(
            got.per_constraint_row_masks[cat], ref.per_constraint_row_masks[cat]
        )


@requires_rust
@pytest.mark.parametrize("protocol", [6.0, 0.0])
def test_auto_protocol_encoding_resolves_identically(protocol):
    """The "auto" encoding rule must agree between backends.

    No shipped schema declares "auto", so this path had no coverage, yet it is
    reachable through the ``protocol_encoding`` argument. NumPy decides from the
    WHOLE column (label-encoded if every value rounds into {0,1,2}); the compiled
    side has to make the same whole-column decision, not a per-row one.
    """
    schema = get_schema("CIC-IDS-2017")
    X = make_matrix(schema, 512, protocol, seed=37)
    with backend_env("numpy"):
        ref = validity_report(X, schema, protocol_encoding="auto")
    with backend_env("rust"):
        got = validity_report(X, schema, protocol_encoding="auto")
    np.testing.assert_array_equal(got.per_row_valid, ref.per_row_valid)
    for cat in ALL_CATEGORIES:
        np.testing.assert_array_equal(
            got.per_constraint_row_masks[cat], ref.per_constraint_row_masks[cat]
        )


@requires_rust
@pytest.mark.parametrize("n_rows", [0, 1])
def test_degenerate_row_counts(n_rows):
    """Empty and single-row matrices behave identically in both backends."""
    schema = get_schema("CIC-IDS-2017")
    X = make_matrix(schema, n_rows, 6.0, seed=2)
    enforcer = ConstraintEnforcer(schema)
    with backend_env("numpy"):
        ref = enforcer.enforce(X.copy(), 6.0, "integer")
        ref_rep = validity_report(X, schema, protocol_encoding="integer")
    with backend_env("rust"):
        got = enforcer.enforce(X.copy(), 6.0, "integer")
        got_rep = validity_report(X, schema, protocol_encoding="integer")
    np.testing.assert_allclose(got, ref, atol=1e-9)
    np.testing.assert_array_equal(got_rep.per_row_valid, ref_rep.per_row_valid)


def _regenerate_golden() -> None:
    """Write the golden files from the REFERENCE backend."""
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    with backend_env("numpy"):
        for schema_name, encoding, labels in SCHEMA_CASES:
            payload = golden_payload(schema_name, encoding, labels)
            path = GOLDEN_DIR / f"{schema_name}.json"
            path.write_text(json.dumps(payload, indent=2) + "\n")
            print(f"wrote {path}")


if __name__ == "__main__":
    import sys

    if "--regenerate-golden" in sys.argv:
        _regenerate_golden()
    else:
        print(__doc__)
