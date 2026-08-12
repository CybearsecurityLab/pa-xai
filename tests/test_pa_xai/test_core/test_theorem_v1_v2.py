"""Theorem-premise regression guard (PAPER_THEOREMS §0 V1/V2, §5 audit item 3).

These two properties are the ground Theorem 1 (OMAB) and Theorem 2 (exact-zero soundness)
stand on; a future constraint edit that quietly breaks either would silently invalidate the
theorems' premises. This test pins them for every built-in schema so CI catches it.

  V1  ConstraintEnforcer.enforce (the projection P) is IDEMPOTENT: P(P(X)) == P(X) bit-exact,
      including with protocol-gated zeroing active (protocol {TCP=6, UDP=17, ICMP=1}, and None
      for the protocol-less IIoT schema).
  V2  The protocol-gated index sets (tcp_only ∪ udp_only ∪ icmp_only ∪ connection_only) are
      DISJOINT from every other constraint family (co-occurrence / all-or-nothing groups,
      implication antecedents AND consequents, cross-feature deriveds AND operands, hierarchical
      triples, std-range triples, duplicate pairs). This disjointness is exactly why V1 survives
      with gating active — gated coordinates feed no other constraint on a second pass.
"""
import numpy as np
import pytest

from pa_xai import BUILTIN_SCHEMAS
from pa_xai.core.constraints import ConstraintEnforcer

PROTOCOLS = [6.0, 17.0, 1.0]  # TCP, UDP, ICMP (raw label values)
SCHEMA_NAMES = list(BUILTIN_SCHEMAS)


def _random_matrix(schema, n=800, seed=0):
    """Mixed-scale random rows with planted zeros (to trigger co-occurrence / implications)."""
    rng = np.random.default_rng(seed)
    d = len(schema.feature_names)
    scales = rng.choice([1.0, 10.0, 100.0, 1000.0], size=d)
    X = rng.normal(0.0, 1.0, size=(n, d)) * scales
    X[rng.random((n, d)) < 0.15] = 0.0
    return X


def _gated_indices(schema) -> set:
    return (set(schema.tcp_only_indices) | set(schema.udp_only_indices)
            | set(schema.icmp_only_indices) | set(schema.connection_only_indices))


def _other_family_indices(schema) -> set:
    idx: set = set()
    for tri in schema.hierarchical_index_triples:
        idx |= set(tri)
    for tri in schema.std_range_index_triples:
        idx |= set(tri)
    for pair in schema.duplicate_index_pairs:
        idx |= set(pair)
    for grp in schema.all_or_nothing_index_groups:
        idx |= set(grp)
    for ante, cons in schema.implication_zero_index_tuples:      # antecedent AND consequents
        idx.add(int(ante))
        idx |= set(int(c) for c in cons)
    for tup in schema.cross_feature_index_tuples:                # derived AND operands
        idx.add(int(tup[0]))
        idx |= set(int(o) for o in tup[1])
    return idx


@pytest.mark.parametrize("name", SCHEMA_NAMES)
def test_v1_enforce_is_idempotent(name):
    schema = BUILTIN_SCHEMAS[name]
    enc = schema.protocol_encoding
    protos = PROTOCOLS if schema.protocol_index is not None else [None]
    for p in protos:
        X = _random_matrix(schema)
        if schema.protocol_index is not None:
            X[:, schema.protocol_index] = p
        enf = ConstraintEnforcer(schema)
        x1 = X.copy()
        enf.enforce(x1, protocol_value=p, protocol_encoding=enc)
        x2 = x1.copy()
        enf.enforce(x2, protocol_value=p, protocol_encoding=enc)
        assert np.array_equal(x1, x2), (
            f"{name} protocol={p}: P not idempotent, max|P^2X - PX|={np.abs(x1 - x2).max()}"
        )


@pytest.mark.parametrize("name", SCHEMA_NAMES)
def test_v2_gated_sets_disjoint_from_other_families(name):
    schema = BUILTIN_SCHEMAS[name]
    gated = _gated_indices(schema)
    others = _other_family_indices(schema)
    overlap = gated & others
    assert not overlap, (
        f"{name}: protocol-gated indices {sorted(overlap)} also appear in another constraint "
        f"family — V2 broken; Theorem 1/2 premises no longer hold under gating."
    )


if __name__ == "__main__":
    for nm in SCHEMA_NAMES:
        test_v1_enforce_is_idempotent(nm)
        test_v2_gated_sets_disjoint_from_other_families(nm)
    print(f"OK: V1 idempotence + V2 gated-disjointness hold for all {len(SCHEMA_NAMES)} schemas")
