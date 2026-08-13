"""Constraint-satisfaction *predicate* for protocol-aware neighborhoods.

This module answers the reviewer criticism that protocol validity in PA-XAI is
*asserted, not measured*.  ``ConstraintEnforcer.enforce()`` (see
``pa_xai/core/constraints.py``) *repairs* a neighborhood so that it satisfies the
schema's physical invariants.  Here we mirror **each** enforcement step as a
read-only **predicate** that returns, per row, whether the row already satisfies
the constraint — without mutating anything.

Why a dedicated predicate instead of "did enforce() change the vector?":
``enforce()`` recomputes every derived feature *unconditionally* (e.g. it always
overwrites ``Flow Bytes/s`` with ``(fwd+bwd)/duration``).  A perfectly valid row
whose stored ``Flow Bytes/s`` differs from the recomputation by a single float32
ULP — which is normal, because CICFlowMeter and numpy round differently — would
be flagged "changed" and therefore falsely "invalid".  Using the change as the
validity proxy is thus unsound.  Instead we compare with an explicit tolerance.

Tolerances (documented, and configurable):

* **Exact constraints** (non-negativity, bounded ranges, discreteness,
  protocol-gated zeroing, duplicate equality, hierarchical/std ordering) are
  checked with a small absolute slack ``atol`` (default ``1e-6``) to absorb
  benign float noise (e.g. a value of ``-3e-8`` after arithmetic is treated as
  ``0``, and an ordering tie ``mean == max`` is allowed).

* **Derived-arithmetic constraints** (``ratio`` / ``sum_ratio`` / ``square`` /
  ``equal``) are checked with ``np.isclose`` at a **relative** tolerance
  ``rtol`` (default ``1e-3`` = 0.1%).  A generous relative tolerance is required
  here for two reasons: (1) CICFlowMeter stores these features at limited float
  precision that differs from an exact numpy recomputation, and (2) the
  enforcer's div-by-zero convention (denominator ``<= 1e-10`` -> ``0.0``)
  differs from what the source tool emitted for near-zero denominators.  We
  replicate that same div-by-zero convention here so the predicate and the
  enforcer agree on degenerate rows.

The predicate is **space-agnostic**: it validates whatever matrix it is given.
Callers decide whether to pass raw (physical) units or model-space (e.g.
MinMax-scaled) values — see ``experiments/1/exp_validity_rate.py`` for the
rationale on which space is physically meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pa_xai.core import backend as _backend
from pa_xai.core.schemas import (
    DatasetSchema,
    TCP_PROTOCOL_INT,
    UDP_PROTOCOL_INT,
    ICMP_PROTOCOL_INT,
    COOC_ATOL,
    _STRING_ENCODED_PROTOCOL_SENTINEL,
)

# Default tolerances (see module docstring).
DEFAULT_ATOL: float = 1e-6
DEFAULT_RTOL_DERIVED: float = 1e-3
DEFAULT_ATOL_DERIVED: float = 1e-6
# Discreteness: distance of a value from the nearest integer that still counts
# as "integer".  Generous enough to survive a MinMax inverse-transform round
# trip (which introduces float32 error) but far below 0.5.
DEFAULT_DISCRETE_ATOL: float = 1e-3
# Enforcer's div-by-zero convention: |den| <= this -> derived defined as 0.0.
_DIV_EPS: float = 1e-10


# Constraint categories, grouped into feature *tiers*.
# Tier 1 = hard/exact invariants that the enforcer guarantees by construction.
# Tier 2 = derived (ordering / arithmetic) relationships, checked with tolerance.
TIER1_CATEGORIES = (
    "non_negativity",
    "bounded_range",
    "discrete",
    "tcp_only_zeroing",
    "udp_only_zeroing",
    "icmp_only_zeroing",
    "connection_only_zeroing",
    "duplicate_equality",
    "cooccurrence_all_or_nothing",
    "cooccurrence_implication",
)
TIER2_CATEGORIES = (
    "hierarchical_order",
    "std_le_range",
    "cross_feature_arithmetic",
)
ALL_CATEGORIES = TIER1_CATEGORIES + TIER2_CATEGORIES


@dataclass
class ValidityReport:
    """Rich per-matrix validity result.

    Attributes:
        n_rows: Number of rows validated.
        per_row_valid: bool[N], True where the row satisfies *every* applicable
            constraint.
        per_row_violations: int[N], number of (constraint-instance) violations in
            each row (a single row can violate several constraints).
        per_constraint_violation_counts: category -> number of rows violating at
            least one instance of that category.
        per_constraint_instances: category -> number of scalar constraint
            instances of that category in the schema (columns / triples / tuples).
        tier1_valid / tier2_valid: bool[N], validity restricted to tier-1 /
            tier-2 categories respectively.
    """

    n_rows: int
    per_row_valid: np.ndarray
    per_row_violations: np.ndarray
    per_constraint_violation_counts: dict[str, int]
    per_constraint_instances: dict[str, int]
    tier1_valid: np.ndarray
    tier2_valid: np.ndarray
    per_constraint_row_masks: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def valid_rate(self) -> float:
        return float(self.per_row_valid.mean()) if self.n_rows else float("nan")

    @property
    def tier1_rate(self) -> float:
        return float(self.tier1_valid.mean()) if self.n_rows else float("nan")

    @property
    def tier2_rate(self) -> float:
        return float(self.tier2_valid.mean()) if self.n_rows else float("nan")

    def category_rates(self) -> dict[str, float]:
        """category -> fraction of rows that VIOLATE that category."""
        if not self.n_rows:
            return {c: float("nan") for c in self.per_constraint_violation_counts}
        return {
            c: cnt / self.n_rows
            for c, cnt in self.per_constraint_violation_counts.items()
        }


def _row_protocols(
    X: np.ndarray, schema: DatasetSchema, protocol_encoding: str | None
) -> tuple[np.ndarray | None, str]:
    """Return (protocol_value_per_row, resolved_encoding).

    Mirrors the enforcer's per-group protocol handling but vectorised across all
    rows.  ``protocol_value_per_row`` is None when the schema has no protocol
    column.
    """
    if schema.protocol_index is None:
        return None, (protocol_encoding or schema.protocol_encoding)

    proto = X[:, schema.protocol_index]
    encoding = protocol_encoding or schema.protocol_encoding
    if encoding == "auto":
        # Detect per-column: if every observed protocol is in {0,1,2} treat as
        # label-encoded string; otherwise integer (CICFlowMeter numbers).
        rounded = np.round(proto).astype(int)
        uniq = set(np.unique(rounded).tolist())
        encoding = "string" if uniq.issubset(_STRING_ENCODED_PROTOCOL_SENTINEL) else "integer"
    return proto, encoding


def _proto_label_values(encoding: str) -> tuple[int, int, int]:
    """(tcp, udp, icmp) label values for a given encoding, matching schemas.py.

    Integer encoding uses CICFlowMeter numbers (6/17/1).  String (label-encoded)
    encoding maps alphabetically: icmp=0? No — schemas.py documents tcp<udp so
    label-encoding gives tcp=?  We follow ``detect_protocol_encoding`` /
    ``_is_tcp`` in schemas.py: for the string case TCP maps to 0.  UDP/ICMP are
    then 1/2 by the same alphabetical ordering (icmp<tcp<udp would make icmp=0);
    however the fuzzer/enforcer are only *given* explicit label values by the
    caller, and default to the integer constants.  We therefore only rely on the
    integer constants here and, for string encoding, fall back to the documented
    tcp=0 while leaving udp/icmp at their integer sentinels so that gating checks
    that reference udp/icmp simply never fire spuriously for string datasets
    (NSL-KDD has no udp/icmp-only features, so this is moot).
    """
    if encoding == "string":
        # Only TCP gating is meaningful for the string-encoded datasets we ship
        # (NSL-KDD tcp_only=["urgent"]); udp/icmp-only lists are empty there.
        return 0, UDP_PROTOCOL_INT, ICMP_PROTOCOL_INT
    return TCP_PROTOCOL_INT, UDP_PROTOCOL_INT, ICMP_PROTOCOL_INT


def quantization_steps(scaler, *, dtype_bits: int = 24, safety: float = 1.0) -> np.ndarray:
    """Per-feature slack absorbed by a float32 round trip through ``scaler``.

    A raw value is min-max scaled to [0, 1], stored as float32 and inverse
    transformed. float32 carries 24 bits of mantissa, so a scaled value is
    resolved to about ``2**-24`` and the raw value to ``range * 2**-24``. On a
    feature spanning 1e8 that is roughly 6 whole units, which is why an exactly
    enforced vector can fail an exact check after a round trip. The safety
    factor is 1 by default because each check now sums the steps of the features
    it actually compares, which is where the propagation belongs; raising it above
    1 widens the tolerance beyond the storage format and is not a thing to do
    quietly.

    Args:
        scaler: a fitted scaler exposing ``data_min_`` and ``data_max_``.
        dtype_bits: mantissa bits of the storage type (24 for float32).
        safety: multiplier on the single-rounding bound.

    Returns:
        (D,) array of absolute slacks in raw units.
    """
    lo = np.asarray(scaler.data_min_, dtype=np.float64)
    hi = np.asarray(scaler.data_max_, dtype=np.float64)
    return np.abs(hi - lo) * (2.0 ** -dtype_bits) * float(safety)


def validity_report(
    X: np.ndarray,
    schema: DatasetSchema,
    *,
    rtol: float = DEFAULT_RTOL_DERIVED,
    atol: float = DEFAULT_ATOL,
    atol_derived: float = DEFAULT_ATOL_DERIVED,
    discrete_atol: float = DEFAULT_DISCRETE_ATOL,
    protocol_encoding: str | None = None,
    feature_steps: np.ndarray | None = None,
) -> ValidityReport:
    """Validate every row of ``X`` against ``schema``'s constraints.

    Each check mirrors the corresponding step of ``ConstraintEnforcer.enforce``
    but as a non-mutating predicate.  See the module docstring for tolerances.

    Args:
        X: (N, D) matrix whose columns are aligned to ``schema.feature_names``.
        schema: The DatasetSchema whose constraints define validity.
        rtol / atol_derived: relative/absolute tolerance for derived-arithmetic
            (cross-feature) checks via ``np.isclose``.
        atol: absolute slack for exact/ordering checks.
        discrete_atol: max distance from an integer for a discrete feature.
        feature_steps: (D,) per-feature absolute slack in the units of ``X``,
            added to every comparison for that feature. Its purpose is the
            float32 round trip: a vector scaled to [0, 1], stored as float32 and
            inverse-transformed carries an error of about ``range * 2**-24``,
            which for a feature spanning 1e8 is several whole units. Without
            this the checks report a constraint violation where the only defect
            is the encoding, and a method whose generator is exact by
            construction reads as invalid. Use ``quantization_steps``.
        protocol_encoding: override schema.protocol_encoding ("integer"/"string"
            /"auto"); None uses the schema's own value.

    Returns:
        A ValidityReport.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (N, D); got shape {X.shape}")
    if _backend.use_rust() and feature_steps is None:
        return _validity_report_rust(
            X, schema, rtol=rtol, atol=atol, atol_derived=atol_derived,
            discrete_atol=discrete_atol, protocol_encoding=protocol_encoding,
        )
    n, d = X.shape
    s = schema
    if feature_steps is None:
        steps = np.zeros(d, dtype=np.float64)
    else:
        steps = np.asarray(feature_steps, dtype=np.float64).reshape(-1)
        if steps.shape[0] != d:
            raise ValueError(
                f"feature_steps has {steps.shape[0]} entries for {d} columns")
        if np.any(steps < 0) or not np.all(np.isfinite(steps)):
            raise ValueError("feature_steps must be finite and non-negative")

    # violation_mask[category] -> bool[N]  (True = row violates this category)
    vmask: dict[str, np.ndarray] = {c: np.zeros(n, dtype=bool) for c in ALL_CATEGORIES}
    per_row_violations = np.zeros(n, dtype=np.int64)
    instances: dict[str, int] = {c: 0 for c in ALL_CATEGORIES}

    def _accumulate(cat: str, viol: np.ndarray) -> None:
        """viol: bool[N] where True means the constraint FAILS for that row."""
        vmask[cat] |= viol
        per_row_violations[viol] += 1

    # --- 2. Non-negativity ------------------------------------------------
    if s.non_negative_indices:
        idx = s.non_negative_indices
        instances["non_negativity"] = len(idx)
        sub = X[:, idx]
        viol_cols = sub < -(atol + steps[idx])  # (N, k)
        _accumulate_per_col("non_negativity", viol_cols, vmask, per_row_violations)

    # --- 3. Hierarchical ordering (min <= mean <= max) --------------------
    for max_i, mean_i, min_i in s.hierarchical_index_triples:
        instances["hierarchical_order"] += 1
        lo = X[:, min_i]
        mid = X[:, mean_i]
        hi = X[:, max_i]
        # A comparison between two stored features carries BOTH their rounding
        # errors, so the bound is their sum, not the larger of the two.
        t_lo = atol + steps[min_i] + steps[mean_i]
        t_hi = atol + steps[mean_i] + steps[max_i]
        viol = (mid < lo - t_lo) | (hi < mid - t_hi)
        _accumulate("hierarchical_order", viol)

    # --- 4. Std <= range --------------------------------------------------
    for std_i, max_i, min_i in s.std_range_index_triples:
        instances["std_le_range"] += 1
        rng = X[:, max_i] - X[:, min_i]
        std = X[:, std_i]
        t = atol + steps[std_i] + steps[max_i] + steps[min_i]
        viol = (std < -(atol + steps[std_i])) | (std > rng + t)
        _accumulate("std_le_range", viol)

    # --- 5. Cross-feature arithmetic --------------------------------------
    for derived_i, operand_indices, relation, scale in s.cross_feature_index_tuples:
        instances["cross_feature_arithmetic"] += 1
        derived = X[:, derived_i]
        if relation == "equal":
            expected = scale * X[:, operand_indices[0]]
        elif relation == "square":
            expected = scale * X[:, operand_indices[0]] ** 2
        elif relation == "ratio":
            num = X[:, operand_indices[0]]
            den = X[:, operand_indices[1]]
            with np.errstate(divide="ignore", invalid="ignore"):
                expected = np.where(np.abs(den) > _DIV_EPS, scale * num / den, 0.0)
        elif relation == "sum_ratio":
            a = X[:, operand_indices[0]]
            b = X[:, operand_indices[1]]
            den = X[:, operand_indices[2]]
            with np.errstate(divide="ignore", invalid="ignore"):
                expected = np.where(np.abs(den) > _DIV_EPS, scale * (a + b) / den, 0.0)
        else:  # pragma: no cover - schema validation should prevent this
            raise ValueError(f"Unknown cross-feature relation: {relation!r}")
        t_der = atol_derived + steps[derived_i] + sum(
            float(steps[o]) for o in operand_indices)
        ok = np.isclose(derived, expected, rtol=rtol, atol=t_der)
        _accumulate("cross_feature_arithmetic", ~ok)

    # --- 6. Bounded range -------------------------------------------------
    if s.bounded_range_index_bounds:
        instances["bounded_range"] = len(s.bounded_range_index_bounds)
        for feat_i, lower, upper in s.bounded_range_index_bounds:
            col = X[:, feat_i]
            t = atol + steps[feat_i]
            viol = (col < lower - t) | (col > upper + t)
            # A value equal (within atol) to a declared sentinel satisfies the
            # bound even though it lies outside [lower, upper] (e.g. the
            # CICFlowMeter -1 "undefined" Init_Win sentinel).
            sentinels = s.bounded_range_sentinels.get(feat_i)
            if sentinels:
                is_sentinel = np.zeros(col.shape, dtype=bool)
                for sv in sentinels:
                    is_sentinel |= np.abs(col - sv) <= t
                viol &= ~is_sentinel
            _accumulate("bounded_range", viol)

    # --- 7. Discreteness --------------------------------------------------
    if s.discrete_indices:
        idx = s.discrete_indices
        instances["discrete"] = len(idx)
        sub = X[:, idx]
        d_tol = discrete_atol + np.minimum(steps[idx], 0.49)
        viol_cols = np.abs(sub - np.round(sub)) > d_tol
        _accumulate_per_col("discrete", viol_cols, vmask, per_row_violations)

    # --- 8/9/10/10b. Protocol-gated zeroing -------------------------------
    proto, encoding = _row_protocols(X, s, protocol_encoding)
    if proto is not None:
        tcp_val, udp_val, icmp_val = _proto_label_values(encoding)
        proto_int = np.round(proto).astype(int)
        is_tcp = proto_int == int(tcp_val)
        is_udp = proto_int == int(udp_val)
        is_icmp = proto_int == int(icmp_val)

        # tcp-only features must be 0 where NOT tcp
        if s.tcp_only_indices:
            instances["tcp_only_zeroing"] = len(s.tcp_only_indices)
            gate = ~is_tcp
            viol_cols = (np.abs(X[:, s.tcp_only_indices]) > (atol + steps[s.tcp_only_indices])) & gate[:, None]
            _accumulate_per_col("tcp_only_zeroing", viol_cols, vmask, per_row_violations)
        if s.udp_only_indices:
            instances["udp_only_zeroing"] = len(s.udp_only_indices)
            gate = ~is_udp
            viol_cols = (np.abs(X[:, s.udp_only_indices]) > (atol + steps[s.udp_only_indices])) & gate[:, None]
            _accumulate_per_col("udp_only_zeroing", viol_cols, vmask, per_row_violations)
        if s.icmp_only_indices:
            instances["icmp_only_zeroing"] = len(s.icmp_only_indices)
            gate = ~is_icmp
            viol_cols = (np.abs(X[:, s.icmp_only_indices]) > (atol + steps[s.icmp_only_indices])) & gate[:, None]
            _accumulate_per_col("icmp_only_zeroing", viol_cols, vmask, per_row_violations)
        if s.connection_only_indices:
            instances["connection_only_zeroing"] = len(s.connection_only_indices)
            gate = is_icmp  # connection features zeroed WHEN protocol IS icmp
            viol_cols = (np.abs(X[:, s.connection_only_indices]) > (atol + steps[s.connection_only_indices])) & gate[:, None]
            _accumulate_per_col(
                "connection_only_zeroing", viol_cols, vmask, per_row_violations
            )

    # --- 11. Duplicate equality -------------------------------------------
    if s.duplicate_index_pairs:
        instances["duplicate_equality"] = len(s.duplicate_index_pairs)
        for idx_a, idx_b in s.duplicate_index_pairs:
            ok = np.isclose(X[:, idx_b], X[:, idx_a], rtol=rtol, atol=atol_derived)
            _accumulate("duplicate_equality", ~ok)

    # --- 6b. Co-occurrence (M3) -------------------------------------------
    # Mirrors the enforcer's co-occurrence step.  Uses the SHARED ``COOC_ATOL``
    # (not the caller's ``atol``) to decide zero-ness so predicate and enforcer
    # agree by construction on which entries count as zero.
    if s.all_or_nothing_index_groups:
        instances["cooccurrence_all_or_nothing"] = len(s.all_or_nothing_index_groups)
        for group in s.all_or_nothing_index_groups:
            cols = list(group)
            is_zero = np.abs(X[:, cols]) <= COOC_ATOL
            all_zero = is_zero.all(axis=1)
            all_nonzero = (~is_zero).all(axis=1)
            # Violated iff the group is a MIX of zero and non-zero members.
            _accumulate("cooccurrence_all_or_nothing", ~(all_zero | all_nonzero))
    if s.implication_zero_index_tuples:
        instances["cooccurrence_implication"] = len(s.implication_zero_index_tuples)
        for antecedent_i, consequent_indices in s.implication_zero_index_tuples:
            cons = list(consequent_indices)
            trigger = np.abs(X[:, antecedent_i]) <= COOC_ATOL
            cons_nonzero = (np.abs(X[:, cons]) > COOC_ATOL).any(axis=1)
            # Violated iff antecedent is ~0 while some consequent is non-zero.
            _accumulate("cooccurrence_implication", trigger & cons_nonzero)

    # --- Roll up ----------------------------------------------------------
    per_constraint_counts = {c: int(vmask[c].sum()) for c in ALL_CATEGORIES}

    tier1_valid = np.ones(n, dtype=bool)
    for c in TIER1_CATEGORIES:
        tier1_valid &= ~vmask[c]
    tier2_valid = np.ones(n, dtype=bool)
    for c in TIER2_CATEGORIES:
        tier2_valid &= ~vmask[c]
    per_row_valid = tier1_valid & tier2_valid

    return ValidityReport(
        n_rows=n,
        per_row_valid=per_row_valid,
        per_row_violations=per_row_violations,
        per_constraint_violation_counts=per_constraint_counts,
        per_constraint_instances=instances,
        tier1_valid=tier1_valid,
        tier2_valid=tier2_valid,
        per_constraint_row_masks={c: vmask[c] for c in ALL_CATEGORIES},
    )


def _validity_report_rust(
    X: np.ndarray,
    schema: DatasetSchema,
    *,
    rtol: float,
    atol: float,
    atol_derived: float,
    discrete_atol: float,
    protocol_encoding: str | None,
) -> ValidityReport:
    """Compiled validity predicate, assembled into the same report object.

    Only the per-row scan runs in the extension; the report is built here so its
    shape is defined in exactly one place and the two backends cannot drift in
    what they report, only in how fast they compute it.

    ``per_constraint_instances`` is derived from the schema rather than returned
    by the extension: it is a property of the schema, not of the data.
    """
    rs = _backend.rust_module()
    compiled = _backend.compiled_schema(schema)
    Xc = np.ascontiguousarray(X, dtype=np.float64)
    # ``flags`` comes back CATEGORY-major, so each category's mask is a
    # contiguous row.  Row-major would make every mask a strided view and the
    # rollups below would cost more than the scan that produced them.
    per_row_valid, per_row_violations, flags, categories = rs.validity_masks(
        Xc, compiled, rtol, atol, atol_derived, discrete_atol, protocol_encoding
    )
    vmask = {cat: flags[i] for i, cat in enumerate(categories)}
    counts = flags.sum(axis=1)
    n = Xc.shape[0]

    s = schema
    instances = {
        "non_negativity": len(s.non_negative_indices),
        "bounded_range": len(s.bounded_range_index_bounds),
        "discrete": len(s.discrete_indices),
        "tcp_only_zeroing": len(s.tcp_only_indices) if s.protocol_index is not None else 0,
        "udp_only_zeroing": len(s.udp_only_indices) if s.protocol_index is not None else 0,
        "icmp_only_zeroing": len(s.icmp_only_indices) if s.protocol_index is not None else 0,
        "connection_only_zeroing": (
            len(s.connection_only_indices) if s.protocol_index is not None else 0
        ),
        "duplicate_equality": len(s.duplicate_index_pairs),
        "cooccurrence_all_or_nothing": len(s.all_or_nothing_index_groups),
        "cooccurrence_implication": len(s.implication_zero_index_tuples),
        "hierarchical_order": len(s.hierarchical_index_triples),
        "std_le_range": len(s.std_range_index_triples),
        "cross_feature_arithmetic": len(s.cross_feature_index_tuples),
    }

    # One vectorised reduction per tier over the contiguous category block,
    # rather than a Python loop of thirteen strided passes.
    cat_index = {c: i for i, c in enumerate(categories)}
    tier1_rows = [cat_index[c] for c in TIER1_CATEGORIES]
    tier2_rows = [cat_index[c] for c in TIER2_CATEGORIES]
    tier1_valid = ~flags[tier1_rows].any(axis=0)
    tier2_valid = ~flags[tier2_rows].any(axis=0)

    return ValidityReport(
        n_rows=n,
        per_row_valid=per_row_valid,
        per_row_violations=per_row_violations,
        per_constraint_violation_counts={
            c: int(counts[cat_index[c]]) for c in ALL_CATEGORIES
        },
        per_constraint_instances=instances,
        tier1_valid=tier1_valid,
        tier2_valid=tier2_valid,
        per_constraint_row_masks=dict(vmask),
    )


def _accumulate_per_col(
    cat: str,
    viol_cols: np.ndarray,
    vmask: dict[str, np.ndarray],
    per_row_violations: np.ndarray,
) -> None:
    """Fold a per-column (N, k) violation matrix into per-row bookkeeping.

    A row violates the category if ANY of its k columns violate; ``per_row_
    violations`` counts EACH violating column so the violations-per-sample
    distribution reflects how many features are wrong, not just the category.
    """
    row_has = viol_cols.any(axis=1)
    vmask[cat] |= row_has
    per_row_violations += viol_cols.sum(axis=1).astype(np.int64)


def is_valid(
    X: np.ndarray,
    schema: DatasetSchema,
    *,
    rtol: float = DEFAULT_RTOL_DERIVED,
    atol: float = DEFAULT_ATOL,
    protocol_encoding: str | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Predicate form: ``is_valid(X, schema) -> (per_row_valid, counts)``.

    Thin wrapper over :func:`validity_report` returning exactly the pair the
    deliverable specifies:

        per_row_valid: bool[N]
        per_constraint_violation_counts: {category -> #rows violating}

    Use :func:`validity_report` when you also need the violations-per-sample
    distribution or the tier breakdown.
    """
    rep = validity_report(
        X, schema, rtol=rtol, atol=atol, protocol_encoding=protocol_encoding
    )
    return rep.per_row_valid, rep.per_constraint_violation_counts


def _self_test() -> bool:
    """Unit-level sanity: the predicate must AGREE with the enforcer.

    Soundness: for realistic (integer-count) random inputs, the OUTPUT of
    ``ConstraintEnforcer.enforce`` must score 100% valid across every built-in
    schema and protocol.  Also checks that a corrupted row is flagged invalid
    and counted.  Run with ``python -m pa_xai.core.validity``.
    """
    from pa_xai.core.schemas import get_schema
    from pa_xai.core.constraints import ConstraintEnforcer

    rng = np.random.RandomState(0)
    ok = True

    def _check(schema_name, proto_val, encoding):
        nonlocal ok
        s = get_schema(schema_name)
        d = len(s.feature_names)
        X = rng.uniform(-5, 50, size=(1500, d)).astype(np.float64)
        # Real flow data has integer counts; the enforcer computes derived
        # features before rounding their discrete operands, so mirror reality.
        if s.discrete_indices:
            X[:, s.discrete_indices] = np.round(X[:, s.discrete_indices])
        if s.protocol_index is not None:
            X[:, s.protocol_index] = proto_val
        enforcer = ConstraintEnforcer(s)
        Xe = enforcer.enforce(
            X.copy(), protocol_value=float(proto_val), protocol_encoding=encoding
        )
        # Idempotence: enforcing an already-enforced matrix must not move it.
        Xee = enforcer.enforce(
            Xe.copy(), protocol_value=float(proto_val), protocol_encoding=encoding
        )
        idem_delta = float(np.max(np.abs(Xee - Xe))) if Xe.size else 0.0
        idem_ok = idem_delta <= 1e-6
        rep = validity_report(Xe, s, protocol_encoding=encoding)
        good = rep.valid_rate > 0.999 and idem_ok
        ok = ok and good
        assert idem_ok, (
            f"enforce not idempotent for {schema_name} proto={proto_val}: "
            f"max|Δ|={idem_delta:.3e}"
        )
        print(f"[{schema_name:26s} proto={proto_val} {encoding:7s}] "
              f"enforced valid={rep.valid_rate:.4f} "
              f"(tier1={rep.tier1_rate:.4f} tier2={rep.tier2_rate:.4f}) "
              f"idem|Δ|={idem_delta:.1e} {'OK' if good else 'FAIL'}")

    for name in ("CIC-IDS-2017", "CSE-CIC-IDS2018", "UNSW-NB15-CICFlowMeter"):
        for proto in (6, 17, 1):
            _check(name, proto, "integer")
    for proto in (0, 1, 2):
        _check("NSL-KDD", proto, "string")

    # Negative test: corrupting a non-negative feature must flip validity.
    s = get_schema("CIC-IDS-2017")
    d = len(s.feature_names)
    X = rng.uniform(0, 10, size=(50, d)).astype(np.float64)
    if s.discrete_indices:
        X[:, s.discrete_indices] = np.round(X[:, s.discrete_indices])
    X[:, s.protocol_index] = 6
    Xe = ConstraintEnforcer(s).enforce(X.copy(), protocol_value=6.0, protocol_encoding="integer")
    pv, _ = is_valid(Xe, s, protocol_encoding="integer")
    assert pv.mean() > 0.999, f"clean enforced should be valid, got {pv.mean()}"
    Xe[0, s.non_negative_indices[0]] = -1.0
    pv2, counts2 = is_valid(Xe, s, protocol_encoding="integer")
    assert not pv2[0] and counts2["non_negativity"] >= 1, "corruption must be caught"
    print("negative test: corruption flips validity and is counted  OK")
    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test() else 1)
