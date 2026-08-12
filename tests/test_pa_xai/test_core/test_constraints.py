import numpy as np
import pytest


def test_non_negativity_clamps_negative_values():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["duration", "bytes", "flag"],
        protocol_feature=None,
        non_negative_features=["duration", "bytes"],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
    )
    enforcer = ConstraintEnforcer(schema)

    neighborhood = np.array([
        [-5.0, 10.0, -1.0],
        [3.0, -2.0, 0.5],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 0] == 0.0
    assert result[0, 1] == 10.0
    assert result[0, 2] == -1.0  # NOT in non_negative list
    assert result[1, 0] == 3.0
    assert result[1, 1] == 0.0
    assert result[1, 2] == 0.5


def test_hierarchical_constraint_enforces_max_ge_mean_ge_min():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, HierarchicalConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["pkt_max", "pkt_mean", "pkt_min"],
        protocol_feature=None,
        non_negative_features=["pkt_max", "pkt_mean", "pkt_min"],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[
            HierarchicalConstraint("pkt_max", "pkt_mean", "pkt_min"),
        ],
        protocol_encoding="integer",
    )
    enforcer = ConstraintEnforcer(schema)

    neighborhood = np.array([
        [2.0, 1.0, 5.0],
        [10.0, 3.0, 7.0],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 1] >= result[0, 2]
    assert result[0, 0] >= result[0, 1]
    assert result[1, 1] >= result[1, 2]
    assert result[1, 0] >= result[1, 1]


def test_discrete_features_are_rounded():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["flag_count", "continuous"],
        protocol_feature=None,
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=["flag_count"],
        hierarchical_constraints=[],
        protocol_encoding="integer",
    )
    enforcer = ConstraintEnforcer(schema)

    neighborhood = np.array([
        [2.7, 3.14],
        [0.3, 1.99],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 0] == 3.0
    assert result[0, 1] == 3.14
    assert result[1, 0] == 0.0
    assert result[1, 1] == 1.99


def test_tcp_only_zeroed_for_udp_integer_encoding():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "syn_flag", "window_bytes", "duration"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=["syn_flag", "window_bytes"],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
    )
    enforcer = ConstraintEnforcer(schema)

    neighborhood = np.array([
        [17.0, 5.0, 1024.0, 100.0],
        [17.0, 3.0, 512.0, 200.0],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=17.0, protocol_encoding="integer")
    assert result[0, 1] == 0.0
    assert result[0, 2] == 0.0
    assert result[0, 3] == 100.0
    assert result[1, 1] == 0.0
    assert result[1, 2] == 0.0


def test_tcp_only_preserved_for_tcp_integer_encoding():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "syn_flag", "duration"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=["syn_flag"],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
    )
    enforcer = ConstraintEnforcer(schema)

    neighborhood = np.array([
        [6.0, 5.0, 100.0],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=6.0, protocol_encoding="integer")
    assert result[0, 1] == 5.0


def test_tcp_only_zeroed_for_non_tcp_string_encoding():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "urgent", "duration"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=["urgent"],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="string",
    )
    enforcer = ConstraintEnforcer(schema)

    neighborhood = np.array([
        [0.0, 5.0, 100.0],
    ])
    result = enforcer.enforce(
        neighborhood, protocol_value=0.0, protocol_encoding="string", tcp_label_value=2
    )
    assert result[0, 1] == 0.0


def test_protocol_column_not_perturbed():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "duration"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
    )
    enforcer = ConstraintEnforcer(schema)

    neighborhood = np.array([
        [17.5, 100.0],
        [6.3, 200.0],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=17.0, protocol_encoding="integer")
    assert result[0, 0] == 17.0
    assert result[1, 0] == 17.0


def test_all_constraints_applied_together():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, HierarchicalConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "duration", "pkt_max", "pkt_mean", "pkt_min", "syn_flag"],
        protocol_feature="proto",
        non_negative_features=["duration", "pkt_max", "pkt_mean", "pkt_min", "syn_flag"],
        tcp_only_features=["syn_flag"],
        discrete_features=["syn_flag"],
        hierarchical_constraints=[
            HierarchicalConstraint("pkt_max", "pkt_mean", "pkt_min"),
        ],
        protocol_encoding="integer",
    )
    enforcer = ConstraintEnforcer(schema)

    neighborhood = np.array([
        [17.0, -3.0, 2.0, 5.0, 1.0, 2.7],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=17.0, protocol_encoding="integer")
    assert result[0, 0] == 17.0
    assert result[0, 1] == 0.0
    assert result[0, 4] <= result[0, 3] <= result[0, 2]
    assert result[0, 5] == 0.0


def test_bounded_range_clamps_to_bounds():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, BoundedRangeConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["port", "rate", "other"],
        protocol_feature=None,
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        bounded_range_constraints=[
            BoundedRangeConstraint("port", 0.0, 65535.0),
            BoundedRangeConstraint("rate", 0.0, 1.0),
        ],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([
        [70000.0, 1.5, 42.0],
        [-100.0, -0.3, 99.0],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 0] == 65535.0
    assert result[0, 1] == 1.0
    assert result[0, 2] == 42.0
    assert result[1, 0] == 0.0
    assert result[1, 1] == 0.0


def test_std_range_clamped_to_max_minus_min():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, StdRangeConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["pkt_max", "pkt_std", "pkt_min"],
        protocol_feature=None,
        non_negative_features=["pkt_max", "pkt_std", "pkt_min"],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        std_range_constraints=[
            StdRangeConstraint("pkt_std", "pkt_max", "pkt_min"),
        ],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([
        [10.0, 20.0, 5.0],
        [100.0, 3.0, 90.0],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 1] == 5.0
    assert result[1, 1] == 3.0


def test_cross_feature_ratio_recomputed():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, CrossFeatureConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["pkts", "duration", "pkts_per_s"],
        protocol_feature=None,
        non_negative_features=["pkts", "duration", "pkts_per_s"],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        cross_feature_constraints=[
            CrossFeatureConstraint("pkts_per_s", "ratio", ["pkts", "duration"]),
        ],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([
        [100.0, 10.0, 999.0],
        [50.0, 0.0, 999.0],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 2] == pytest.approx(10.0)
    assert result[1, 2] == 0.0


def test_cross_feature_sum_ratio_recomputed():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, CrossFeatureConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["fwd_bytes", "bwd_bytes", "duration", "bytes_per_s"],
        protocol_feature=None,
        non_negative_features=["fwd_bytes", "bwd_bytes", "duration", "bytes_per_s"],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        cross_feature_constraints=[
            CrossFeatureConstraint("bytes_per_s", "sum_ratio", ["fwd_bytes", "bwd_bytes", "duration"]),
        ],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([
        [300.0, 200.0, 5.0, 999.0],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 3] == pytest.approx(100.0)


def test_cross_feature_square_recomputed():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, CrossFeatureConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["pkt_std", "pkt_var"],
        protocol_feature=None,
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        cross_feature_constraints=[
            CrossFeatureConstraint("pkt_var", "square", ["pkt_std"]),
        ],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([[4.0, 999.0]])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 1] == pytest.approx(16.0)


def test_cross_feature_equal_recomputed():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, CrossFeatureConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["total_fwd", "subflow_fwd"],
        protocol_feature=None,
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        cross_feature_constraints=[
            CrossFeatureConstraint("subflow_fwd", "equal", ["total_fwd"]),
        ],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([[42.0, 999.0]])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 1] == 42.0


def test_udp_only_zeroed_for_tcp():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "udp_feat", "duration"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        udp_only_features=["udp_feat"],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([[6.0, 5.0, 100.0]])
    result = enforcer.enforce(neighborhood, protocol_value=6.0, protocol_encoding="integer")
    assert result[0, 1] == 0.0


def test_udp_only_preserved_for_udp():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "udp_feat", "duration"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        udp_only_features=["udp_feat"],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([[17.0, 5.0, 100.0]])
    result = enforcer.enforce(neighborhood, protocol_value=17.0, protocol_encoding="integer")
    assert result[0, 1] == 5.0


def test_icmp_only_zeroed_for_tcp():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "icmp_feat", "duration"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        icmp_only_features=["icmp_feat"],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([[6.0, 5.0, 100.0]])
    result = enforcer.enforce(neighborhood, protocol_value=6.0, protocol_encoding="integer")
    assert result[0, 1] == 0.0


def test_connection_only_zeroed_for_icmp():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "num_failed_logins", "logged_in", "duration"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        connection_only_features=["num_failed_logins", "logged_in"],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([[1.0, 5.0, 1.0, 100.0]])
    result = enforcer.enforce(neighborhood, protocol_value=1.0, protocol_encoding="integer")
    assert result[0, 1] == 0.0
    assert result[0, 2] == 0.0
    assert result[0, 3] == 100.0


def test_connection_only_preserved_for_tcp():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["proto", "num_failed_logins", "duration"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        connection_only_features=["num_failed_logins"],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([[6.0, 5.0, 100.0]])
    result = enforcer.enforce(neighborhood, protocol_value=6.0, protocol_encoding="integer")
    assert result[0, 1] == 5.0


def test_duplicate_features_enforced_equal():
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema

    schema = DatasetSchema(
        name="test",
        feature_names=["hdr_len", "hdr_len_dup", "other"],
        protocol_feature=None,
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        duplicate_features=[("hdr_len", "hdr_len_dup")],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([
        [100.0, 999.0, 42.0],
        [200.0, 50.0, 10.0],
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert result[0, 1] == 100.0
    assert result[1, 1] == 200.0


# ---------------------------------------------------------------------------
# M3 co-occurrence constraints (all-or-nothing groups + antecedent-zero
# implications).
# ---------------------------------------------------------------------------


def test_all_or_nothing_index_resolution_guards_missing_features():
    """(a) A group needs >= 2 resolvable members; missing names are skipped and
    a group with < 2 present members is dropped entirely."""
    from pa_xai.core.schemas import DatasetSchema, AllOrNothingConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["a", "b", "c"],
        protocol_feature=None,
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        all_or_nothing_constraints=[
            AllOrNothingConstraint(("a", "nope", "c")),   # -> (0, 2)
            AllOrNothingConstraint(("b", "gone")),         # only 1 present -> dropped
            AllOrNothingConstraint(("x", "y", "z")),       # none present -> dropped
        ],
    )
    assert schema.all_or_nothing_index_groups == [(0, 2)]


def test_implication_index_resolution_guards_missing_features():
    """(a) Implication needs a resolvable antecedent and >= 1 resolvable
    consequent; missing consequents are dropped, missing antecedent kills it."""
    from pa_xai.core.schemas import DatasetSchema, ImplicationZeroConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["ant", "c1", "c2"],
        protocol_feature=None,
        non_negative_features=[],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        implication_zero_constraints=[
            ImplicationZeroConstraint("ant", ("c1", "missing", "c2")),  # -> (0, (1, 2))
            ImplicationZeroConstraint("missing_ant", ("c1",)),           # dropped
            ImplicationZeroConstraint("ant", ("also_missing",)),         # no consequent -> dropped
        ],
    )
    assert schema.implication_zero_index_tuples == [(0, (1, 2))]


def test_all_or_nothing_zeroes_partially_zero_group():
    """(c) A group with ANY ~0 member is zeroed whole; all-nonzero and
    already-all-zero groups are left untouched."""
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, AllOrNothingConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["a", "b", "c"],
        protocol_feature=None,
        non_negative_features=["a", "b", "c"],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        all_or_nothing_constraints=[AllOrNothingConstraint(("a", "b", "c"))],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([
        [0.0, 5.0, 3.0],   # partially zero -> whole group zeroed
        [1.0, 2.0, 3.0],   # all non-zero   -> untouched
        [0.0, 0.0, 0.0],   # all zero       -> untouched
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert list(result[0]) == [0.0, 0.0, 0.0]
    assert list(result[1]) == [1.0, 2.0, 3.0]
    assert list(result[2]) == [0.0, 0.0, 0.0]


def test_implication_zeroes_consequents_when_antecedent_zero():
    """(c) antecedent ~0 => consequents forced to 0; antecedent non-zero leaves
    consequents alone."""
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import DatasetSchema, ImplicationZeroConstraint

    schema = DatasetSchema(
        name="test",
        feature_names=["trig", "x", "y", "z"],
        protocol_feature=None,
        non_negative_features=["trig", "x", "y", "z"],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        implication_zero_constraints=[
            ImplicationZeroConstraint("trig", ("x", "y", "z")),
        ],
    )
    enforcer = ConstraintEnforcer(schema)
    neighborhood = np.array([
        [0.0, 5.0, 6.0, 7.0],   # trigger fires -> x,y,z zeroed
        [3.0, 5.0, 6.0, 7.0],   # trigger idle  -> unchanged
    ])
    result = enforcer.enforce(neighborhood, protocol_value=None, protocol_encoding="integer")
    assert list(result[0]) == [0.0, 0.0, 0.0, 0.0]
    assert list(result[1]) == [3.0, 5.0, 6.0, 7.0]


def test_enforce_is_idempotent_with_cooccurrence_active():
    """(b) enforce(enforce(X)) == enforce(X) on a random matrix with M3
    constraints (plus the surrounding pipeline) active."""
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import (
        DatasetSchema, AllOrNothingConstraint, ImplicationZeroConstraint,
        HierarchicalConstraint, StdRangeConstraint, CrossFeatureConstraint,
    )

    schema = DatasetSchema(
        name="test",
        feature_names=[
            "tot_fwd", "flen_max", "flen_mean", "flen_min", "flen_std",
            "totlen_fwd", "bytes_per_s", "duration",
            "bulk_a", "bulk_b", "bulk_c",
        ],
        protocol_feature=None,
        non_negative_features=[
            "tot_fwd", "flen_max", "flen_mean", "flen_min", "flen_std",
            "totlen_fwd", "bytes_per_s", "duration", "bulk_a", "bulk_b", "bulk_c",
        ],
        tcp_only_features=[],
        discrete_features=["tot_fwd"],
        hierarchical_constraints=[
            HierarchicalConstraint("flen_max", "flen_mean", "flen_min"),
        ],
        protocol_encoding="integer",
        std_range_constraints=[
            StdRangeConstraint("flen_std", "flen_max", "flen_min"),
        ],
        # bytes_per_s depends on totlen_fwd, which is an implication consequent:
        # co-occurrence must run BEFORE cross-feature for this to be idempotent.
        cross_feature_constraints=[
            CrossFeatureConstraint("bytes_per_s", "ratio", ["totlen_fwd", "duration"]),
        ],
        all_or_nothing_constraints=[AllOrNothingConstraint(("bulk_a", "bulk_b", "bulk_c"))],
        implication_zero_constraints=[
            ImplicationZeroConstraint(
                "tot_fwd", ("flen_max", "flen_mean", "flen_min", "flen_std", "totlen_fwd")
            ),
        ],
    )
    enforcer = ConstraintEnforcer(schema)
    rng = np.random.RandomState(7)
    X = rng.uniform(-3, 10, size=(2000, len(schema.feature_names))).astype(np.float64)
    X[:, schema.discrete_indices] = np.round(X[:, schema.discrete_indices])
    once = enforcer.enforce(X.copy(), protocol_value=None, protocol_encoding="integer")
    twice = enforcer.enforce(once.copy(), protocol_value=None, protocol_encoding="integer")
    assert np.max(np.abs(twice - once)) <= 1e-9


def test_enforce_idempotent_when_statgroup_max_min_are_discrete():
    """Regression (step 5b): a stat group whose max/min are DISCRETE but whose
    mean is CONTINUOUS (the CIC-IIoT-2025 pathway).  The hierarchical sort can
    drop the continuous mean into a discrete max/min slot; without step 5b the
    enforced output carries a non-integer in a discrete column, re-enforcement
    rounds it, and (via step 6b) a rounded-to-zero member can zero an entire
    co-occurrence group -> large re-enforce delta.  Step 5b must make this a
    fixed point AND leave the discrete columns integral."""
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.schemas import (
        DatasetSchema, AllOrNothingConstraint, ImplicationZeroConstraint,
        HierarchicalConstraint, StdRangeConstraint,
    )

    schema = DatasetSchema(
        name="statgroup-discrete",
        feature_names=[
            "mss_avg", "mss_max", "mss_min", "mss_std",
            "flags_max", "cnt_a", "cnt_b",
        ],
        protocol_feature=None,
        non_negative_features=[
            "mss_avg", "mss_max", "mss_min", "mss_std", "flags_max", "cnt_a", "cnt_b",
        ],
        tcp_only_features=[],
        # max/min integral, avg continuous -> the exact IIoT configuration.
        discrete_features=["mss_max", "mss_min", "flags_max", "cnt_a", "cnt_b"],
        hierarchical_constraints=[
            HierarchicalConstraint("mss_max", "mss_avg", "mss_min"),
        ],
        protocol_encoding="integer",
        std_range_constraints=[
            StdRangeConstraint("mss_std", "mss_max", "mss_min"),
        ],
        all_or_nothing_constraints=[AllOrNothingConstraint(("mss_max", "mss_avg", "mss_min"))],
        implication_zero_constraints=[
            ImplicationZeroConstraint("flags_max", ("cnt_a", "cnt_b")),
        ],
    )
    enforcer = ConstraintEnforcer(schema)
    rng = np.random.RandomState(11)
    # Tight, near-integer spreads maximize the round-crosses-mean pathway.
    X = rng.uniform(0.0, 4.0, size=(4000, len(schema.feature_names))).astype(np.float64)
    once = enforcer.enforce(X.copy(), protocol_value=None, protocol_encoding="integer")
    twice = enforcer.enforce(once.copy(), protocol_value=None, protocol_encoding="integer")
    assert np.max(np.abs(twice - once)) <= 1e-9, "step 5b failed: enforce not idempotent"
    disc = schema.discrete_indices
    assert np.max(np.abs(once[:, disc] - np.round(once[:, disc]))) <= 1e-9, \
        "discrete columns left non-integral after enforce"
    # Ordering must still hold after the re-round + mean-clamp.
    assert np.all(once[:, 1] >= once[:, 0] - 1e-9)  # mss_max >= mss_avg
    assert np.all(once[:, 0] >= once[:, 2] - 1e-9)  # mss_avg >= mss_min


def test_validity_checker_agrees_with_cooccurrence_semantics():
    """(d) The read-only predicate flags rows constructed to violate M3 and
    passes satisfying rows; enforced output validates clean."""
    from pa_xai.core.constraints import ConstraintEnforcer
    from pa_xai.core.validity import validity_report
    from pa_xai.core.schemas import (
        DatasetSchema, AllOrNothingConstraint, ImplicationZeroConstraint,
    )

    schema = DatasetSchema(
        name="test",
        feature_names=["trig", "x", "y", "bulk_a", "bulk_b"],
        protocol_feature=None,
        non_negative_features=["trig", "x", "y", "bulk_a", "bulk_b"],
        tcp_only_features=[],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
        all_or_nothing_constraints=[AllOrNothingConstraint(("bulk_a", "bulk_b"))],
        implication_zero_constraints=[ImplicationZeroConstraint("trig", ("x", "y"))],
    )

    # Row 0: satisfies both (all-nonzero bulk, trigger idle).
    # Row 1: violates implication (trig ~0 but y != 0).
    # Row 2: violates all-or-nothing (bulk mixed).
    X = np.array([
        [4.0, 1.0, 2.0, 3.0, 5.0],
        [0.0, 0.0, 9.0, 3.0, 5.0],
        [4.0, 0.0, 0.0, 3.0, 0.0],
    ])
    rep = validity_report(X, schema)
    assert bool(rep.per_row_valid[0]) is True
    assert bool(rep.per_row_valid[1]) is False
    assert bool(rep.per_row_valid[2]) is False
    assert rep.per_constraint_violation_counts["cooccurrence_implication"] == 1
    assert rep.per_constraint_violation_counts["cooccurrence_all_or_nothing"] == 1

    # Enforced output must satisfy the predicate (enforcer<->checker agreement).
    enforced = ConstraintEnforcer(schema).enforce(
        X.copy(), protocol_value=None, protocol_encoding="integer"
    )
    rep2 = validity_report(enforced, schema)
    assert bool(rep2.per_row_valid.all()) is True


# ---------------------------------------------------------------------------
# impossible_indices_for — shared source of truth for protocol-impossible cols
# ---------------------------------------------------------------------------

def _proto_schema():
    from pa_xai.core.schemas import DatasetSchema
    return DatasetSchema(
        name="test",
        feature_names=["proto", "syn", "win", "udp_len", "icmp_code", "conn", "dur"],
        protocol_feature="proto",
        non_negative_features=[],
        tcp_only_features=["syn", "win"],
        udp_only_features=["udp_len"],
        icmp_only_features=["icmp_code"],
        connection_only_features=["conn"],
        discrete_features=[],
        hierarchical_constraints=[],
        protocol_encoding="integer",
    )


def test_impossible_indices_none_protocol_or_value():
    from pa_xai.core.constraints import impossible_indices_for
    s = _proto_schema()
    assert impossible_indices_for(s, None, "integer").tolist() == []
    # schema with no protocol column -> always empty
    from pa_xai.core.schemas import DatasetSchema
    s2 = DatasetSchema(
        name="t", feature_names=["a", "b"], protocol_feature=None,
        non_negative_features=[], tcp_only_features=[], discrete_features=[],
        hierarchical_constraints=[], protocol_encoding="integer",
    )
    assert impossible_indices_for(s2, 17.0, "integer").tolist() == []


def test_impossible_indices_udp_flow():
    from pa_xai.core.constraints import impossible_indices_for
    s = _proto_schema()
    # UDP (17): tcp_only + icmp_only impossible; udp_only possible; conn possible.
    got = impossible_indices_for(s, 17.0, "integer").tolist()
    assert got == sorted([s.tcp_only_indices[0], s.tcp_only_indices[1],
                          s.icmp_only_indices[0]])


def test_impossible_indices_tcp_flow_empty_tcp_only():
    from pa_xai.core.constraints import impossible_indices_for
    s = _proto_schema()
    # TCP (6): tcp_only possible; udp_only + icmp_only impossible; conn possible.
    got = impossible_indices_for(s, 6.0, "integer").tolist()
    assert got == sorted([s.udp_only_indices[0], s.icmp_only_indices[0]])


def test_impossible_indices_icmp_flow_includes_connection_only():
    from pa_xai.core.constraints import impossible_indices_for
    s = _proto_schema()
    # ICMP (1): tcp_only + udp_only impossible; icmp_only possible; conn IMPOSSIBLE.
    got = impossible_indices_for(s, 1.0, "integer").tolist()
    assert got == sorted([s.tcp_only_indices[0], s.tcp_only_indices[1],
                          s.udp_only_indices[0], s.connection_only_indices[0]])


def test_impossible_indices_matches_enforce_zeroing():
    """The helper must mark exactly the columns enforce() zeroes via protocol gating."""
    import numpy as np
    from pa_xai.core.constraints import ConstraintEnforcer, impossible_indices_for
    s = _proto_schema()
    enf = ConstraintEnforcer(s)
    D = len(s.feature_names)
    for proto in (6.0, 17.0, 1.0, 99.0):
        X = np.ones((3, D)) * 7.0  # nonzero everywhere
        X[:, s.protocol_index] = proto
        enf.enforce(X, protocol_value=proto, protocol_encoding="integer")
        imp = impossible_indices_for(s, proto, "integer")
        # every impossible index is zeroed by enforce
        assert np.allclose(X[:, imp], 0.0)
