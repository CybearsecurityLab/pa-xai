"""Vectorized constraint enforcement for protocol-aware neighborhood generation."""

from __future__ import annotations

import numpy as np

from pa_xai.core import backend as _backend
from pa_xai.core.schemas import (
    DatasetSchema,
    TCP_PROTOCOL_INT,
    UDP_PROTOCOL_INT,
    ICMP_PROTOCOL_INT,
    COOC_ATOL,
)


def impossible_indices_for(
    schema: DatasetSchema,
    protocol_value: float | None,
    protocol_encoding: str,
    tcp_label_value: int | float = TCP_PROTOCOL_INT,
    udp_label_value: int | float = UDP_PROTOCOL_INT,
    icmp_label_value: int | float = ICMP_PROTOCOL_INT,
) -> np.ndarray:
    """Indices whose value is protocol-mandated (impossible to vary) for this flow.

    Single source of truth for "which feature indices are protocol-impossible for
    a flow of this protocol", shared by BOTH constraint enforcement and the
    impossible-mass measurement so they can never drift apart.

    Mirrors ``ConstraintEnforcer.enforce`` steps 8, 9, 10 and 10b EXACTLY:

      * step 8   — ``tcp_only_indices`` are mandated (to 0) when the flow is NOT TCP;
      * step 9   — ``udp_only_indices`` are mandated when the flow is NOT UDP;
      * step 10  — ``icmp_only_indices`` are mandated when the flow is NOT ICMP;
      * step 10b — ``connection_only_indices`` are mandated when the flow IS ICMP.

    Like ``enforce``, the protocol comparison is a bare integer equality against the
    supplied label values (``int(round(protocol_value)) == int(label_value)``); the
    ``protocol_encoding`` argument is accepted for signature symmetry with the
    enforcer/fuzzer but the caller is responsible for passing the label values that
    match the encoding (e.g. ``tcp_label_value=0`` for label-encoded columns).

    Args:
        schema: The DatasetSchema (its ``*_only_indices`` are the authority).
        protocol_value: The flow's protocol in RAW units, or None.
        protocol_encoding: 'integer' or 'string' (informational; see above).
        tcp_label_value: Numeric value representing TCP.
        udp_label_value: Numeric value representing UDP.
        icmp_label_value: Numeric value representing ICMP.

    Returns:
        Sorted, de-duplicated 1-D ``np.intp`` array of protocol-impossible column
        indices.  Empty when there is no protocol column or ``protocol_value`` is
        None (e.g. CIC-IIoT-2025, or TCP flows with no tcp_only leftover set).
    """
    if schema.protocol_index is None or protocol_value is None:
        return np.empty(0, dtype=np.intp)

    p = int(round(float(protocol_value)))
    imp: list[int] = []
    if schema.tcp_only_indices and p != int(tcp_label_value):
        imp.extend(schema.tcp_only_indices)
    if schema.udp_only_indices and p != int(udp_label_value):
        imp.extend(schema.udp_only_indices)
    if schema.icmp_only_indices and p != int(icmp_label_value):
        imp.extend(schema.icmp_only_indices)
    if schema.connection_only_indices and p == int(icmp_label_value):
        imp.extend(schema.connection_only_indices)
    return np.array(sorted(set(imp)), dtype=np.intp)


class ConstraintEnforcer:
    """Applies physical network protocol invariants to a neighborhood matrix.

    All operations are vectorized for O(1) complexity relative to constraint count.

    Args:
        schema: The DatasetSchema defining which constraints apply.
    """

    def __init__(self, schema: DatasetSchema) -> None:
        self.schema = schema

    def enforce(
        self,
        neighborhood: np.ndarray,
        protocol_value: float | None,
        protocol_encoding: str,
        tcp_label_value: int | float = TCP_PROTOCOL_INT,
        udp_label_value: int | float = UDP_PROTOCOL_INT,
        icmp_label_value: int | float = ICMP_PROTOCOL_INT,
    ) -> np.ndarray:
        """Apply all constraints in-place and return the neighborhood.

        Constraint order (chosen so that ``enforce`` is IDEMPOTENT — re-enforcing
        an already-enforced matrix does not move it: discrete rounding and bound
        clamping run BEFORE cross-feature derivation, so derived features are
        computed from their FINAL rounded/clamped operands rather than from
        transient un-rounded values):
          1. Fix protocol column to original value
          2. Non-negativity clamping
          3. Discrete rounding
          4. Bounded range clamping (sentinel-preserving)
          5. Hierarchical ordering (min <= mean <= max)
          5b. Re-round discrete columns disturbed by the sort + re-clamp each
              triple's mean into [min, max].  The sort in step 5 can move a
              CONTINUOUS mean value into a DISCRETE max/min slot; step 3's
              rounding already ran, so without this the enforced output carries
              a non-integer value in a discrete column and re-enforcing rounds
              it (breaking idempotence).  Re-rounding is monotone, so it
              preserves min <= max; clamping the mean back into the re-rounded
              [min, max] preserves the ordering the sort established.  A no-op on
              schemas whose max/min are not discrete (all CICFlowMeter families);
              only CIC-IIoT-2025 (discrete stat-group max/min) is affected.
          5c. Co-occurrence (M3): all-or-nothing groups and antecedent-zero
             implications.  Placed HERE — after ordering but BEFORE std<=range
             (step 6) and cross-feature (step 7) — for two idempotence reasons:
             (a) when an all-or-nothing group collapses a stat group's max/min to
             0, step 6 must re-clamp the dependent std against the now-zero range
             in the SAME pass (otherwise a stale std is only fixed on
             re-enforcement); (b) some implication consequents (e.g. Total Length
             of Fwd/Bwd Packets) are cross-feature OPERANDS, so zeroing them first
             lets step 7 recompute the derived rate/subflow features from their
             final operands.  All zeroing is vectorized (no row loops).
          6. Std <= range (std clamped to max - min)
          7. Cross-feature arithmetic (ratio, sum_ratio, square, equal); done in
             float64 to avoid float32 catastrophic cancellation in the derived
             rate/variance features
          8. Protocol-gated TCP feature zeroing
          9. UDP-specific zeroing
          10. ICMP-specific zeroing
          10b. Connection-only zeroing (zeroed when protocol IS ICMP)
          11. Duplicate feature equality

        Args:
            neighborhood: Shape (N, D) matrix of perturbed samples.
            protocol_value: The original instance's protocol value, or None.
            protocol_encoding: 'integer' or 'string'.
            tcp_label_value: The numeric value representing TCP.
            udp_label_value: The numeric value representing UDP.
            icmp_label_value: The numeric value representing ICMP.

        Returns:
            The constrained neighborhood (modified in-place).
        """
        if _backend.use_rust():
            return self._enforce_rust(
                neighborhood, protocol_value, protocol_encoding,
                tcp_label_value, udp_label_value, icmp_label_value,
            )
        return self._enforce_numpy(
            neighborhood, protocol_value, protocol_encoding,
            tcp_label_value, udp_label_value, icmp_label_value,
        )

    def _enforce_rust(
        self,
        neighborhood: np.ndarray,
        protocol_value: float | None,
        protocol_encoding: str,
        tcp_label_value: int | float = TCP_PROTOCOL_INT,
        udp_label_value: int | float = UDP_PROTOCOL_INT,
        icmp_label_value: int | float = ICMP_PROTOCOL_INT,
    ) -> np.ndarray:
        """Compiled enforcement.  Same contract as :meth:`_enforce_numpy`.

        The extension requires a C-contiguous float64 buffer.  A caller that
        passes float32 (the deployed scaled-space LIME path does) gets the result
        written back into its own array, so in-place semantics survive the dtype
        round trip.
        """
        rs = _backend.rust_module()
        compiled = _backend.compiled_schema(self.schema)
        buf = np.ascontiguousarray(neighborhood, dtype=np.float64)
        rs.enforce(
            buf,
            compiled,
            None if protocol_value is None else float(protocol_value),
            float(tcp_label_value),
            float(udp_label_value),
            float(icmp_label_value),
        )
        if buf is not neighborhood:
            neighborhood[...] = buf.astype(neighborhood.dtype, copy=False)
        return neighborhood

    def _enforce_numpy(
        self,
        neighborhood: np.ndarray,
        protocol_value: float | None,
        protocol_encoding: str,
        tcp_label_value: int | float = TCP_PROTOCOL_INT,
        udp_label_value: int | float = UDP_PROTOCOL_INT,
        icmp_label_value: int | float = ICMP_PROTOCOL_INT,
    ) -> np.ndarray:
        """Reference enforcement.  See :meth:`enforce` for the step order."""
        s = self.schema

        # 1. Fix protocol column
        if s.protocol_index is not None and protocol_value is not None:
            neighborhood[:, s.protocol_index] = protocol_value

        # 2. Non-negativity
        if s.non_negative_indices:
            idx = s.non_negative_indices
            neighborhood[:, idx] = np.maximum(0, neighborhood[:, idx])

        # 3. Discrete rounding (BEFORE cross-feature derivation so derived
        #    counts/rates use the final integer operands -> idempotent).
        if s.discrete_indices:
            idx = s.discrete_indices
            neighborhood[:, idx] = np.round(neighborhood[:, idx])

        # 4. Bounded range clamping (sentinel-valued entries are preserved).
        for feat_i, lower, upper in s.bounded_range_index_bounds:
            col = neighborhood[:, feat_i]
            clipped = np.clip(col, lower, upper)
            sentinels = s.bounded_range_sentinels.get(feat_i)
            if sentinels:
                keep = np.zeros(col.shape, dtype=bool)
                for sv in sentinels:
                    keep |= np.abs(col - sv) <= 1e-6
                neighborhood[:, feat_i] = np.where(keep, col, clipped)
            else:
                neighborhood[:, feat_i] = clipped

        # 5. Hierarchical: sort so min <= mean <= max (unbiased)
        for max_i, mean_i, min_i in s.hierarchical_index_triples:
            triple = np.stack([
                neighborhood[:, min_i],
                neighborhood[:, mean_i],
                neighborhood[:, max_i],
            ], axis=1)
            triple.sort(axis=1)
            neighborhood[:, min_i] = triple[:, 0]
            neighborhood[:, mean_i] = triple[:, 1]
            neighborhood[:, max_i] = triple[:, 2]

        # 5b. Repair discrete columns the sort may have disturbed, then re-clamp
        #     each triple's mean into its (now re-rounded) [min, max].  Fixes a
        #     pre-existing non-idempotence: when a stat group's max/min are
        #     DISCRETE but its mean is continuous (CIC-IIoT-2025), step 5 can
        #     place the continuous mean into a discrete slot, leaving a
        #     non-integer in a discrete column that re-enforcement would round
        #     (and, via step 6b, that spurious ~0 could zero an entire cooc
        #     group).  Re-rounding is monotone -> min <= max survives; clamping
        #     the mean into [min, max] preserves the sort's ordering.  Strict
        #     no-op where max/min are not discrete (all CICFlowMeter families).
        if s.discrete_indices and s.hierarchical_index_triples:
            idx = s.discrete_indices
            neighborhood[:, idx] = np.round(neighborhood[:, idx])
            for max_i, mean_i, min_i in s.hierarchical_index_triples:
                lo = neighborhood[:, min_i]
                hi = neighborhood[:, max_i]
                neighborhood[:, mean_i] = np.minimum(np.maximum(neighborhood[:, mean_i], lo), hi)

        # 5c. Co-occurrence (M3): all-or-nothing groups + antecedent-zero
        #     implications.  Vectorized per-constraint; no Python row loops.
        #     ``COOC_ATOL`` is shared verbatim with the validity predicate so the
        #     enforcer and checker agree on which entries count as zero.
        #     Runs BEFORE std<=range (step 6) so that when an all-or-nothing
        #     group collapses a stat group's max/min to 0, the dependent std is
        #     re-clamped to the now-zero range in the SAME pass (otherwise the
        #     stale std would only be fixed on re-enforcement -> non-idempotent).
        #     Still BEFORE cross-feature (step 7): implication consequents feed
        #     cross-feature operands, so derived rates recompute from final zeros.
        for group in s.all_or_nothing_index_groups:
            cols = list(group)
            # If ANY member is ~0 the group is "triggered empty": zero the whole
            # group (idempotent, magnitude-preserving).  All-non-zero groups and
            # already-all-zero groups are left untouched.
            any_zero = (np.abs(neighborhood[:, cols]) <= COOC_ATOL).any(axis=1)
            if any_zero.any():
                neighborhood[np.ix_(any_zero, cols)] = 0.0
        for antecedent_i, consequent_indices in s.implication_zero_index_tuples:
            cons = list(consequent_indices)
            trigger = np.abs(neighborhood[:, antecedent_i]) <= COOC_ATOL
            if trigger.any():
                neighborhood[np.ix_(trigger, cons)] = 0.0

        # 6. Std <= range
        for std_i, max_i, min_i in s.std_range_index_triples:
            range_val = neighborhood[:, max_i] - neighborhood[:, min_i]
            neighborhood[:, std_i] = np.maximum(0, np.minimum(neighborhood[:, std_i], range_val))

        # 7. Cross-feature arithmetic (float64 intermediates for stability).
        for derived_i, operand_indices, relation, scale in s.cross_feature_index_tuples:
            if relation == "equal":
                neighborhood[:, derived_i] = scale * neighborhood[:, operand_indices[0]]
            elif relation == "square":
                op = neighborhood[:, operand_indices[0]].astype(np.float64)
                neighborhood[:, derived_i] = scale * op ** 2
            elif relation == "ratio":
                num = neighborhood[:, operand_indices[0]].astype(np.float64)
                den = neighborhood[:, operand_indices[1]].astype(np.float64)
                with np.errstate(divide="ignore", invalid="ignore"):
                    neighborhood[:, derived_i] = np.where(np.abs(den) > 1e-10, scale * num / den, 0.0)
            elif relation == "sum_ratio":
                a = neighborhood[:, operand_indices[0]].astype(np.float64)
                b = neighborhood[:, operand_indices[1]].astype(np.float64)
                den = neighborhood[:, operand_indices[2]].astype(np.float64)
                with np.errstate(divide="ignore", invalid="ignore"):
                    neighborhood[:, derived_i] = np.where(np.abs(den) > 1e-10, scale * (a + b) / den, 0.0)

        # 8. Protocol-gated TCP feature zeroing
        if s.tcp_only_indices and protocol_value is not None:
            is_tcp = int(round(protocol_value)) == int(tcp_label_value)
            if not is_tcp:
                neighborhood[:, s.tcp_only_indices] = 0.0

        # 9. UDP-specific zeroing
        if s.udp_only_indices and protocol_value is not None:
            is_udp = int(round(protocol_value)) == int(udp_label_value)
            if not is_udp:
                neighborhood[:, s.udp_only_indices] = 0.0

        # 10. ICMP-specific zeroing
        if s.icmp_only_indices and protocol_value is not None:
            is_icmp = int(round(protocol_value)) == int(icmp_label_value)
            if not is_icmp:
                neighborhood[:, s.icmp_only_indices] = 0.0

        # 10b. Connection-only zeroing (zeroed when protocol IS ICMP)
        if s.connection_only_indices and protocol_value is not None:
            is_icmp = int(round(protocol_value)) == int(icmp_label_value)
            if is_icmp:
                neighborhood[:, s.connection_only_indices] = 0.0

        # 11. Duplicate feature equality
        for idx_a, idx_b in s.duplicate_index_pairs:
            neighborhood[:, idx_b] = neighborhood[:, idx_a]

        return neighborhood
