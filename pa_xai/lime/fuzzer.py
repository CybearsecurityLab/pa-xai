"""Conditioned Marginal Sampling fuzzer for LIME neighborhood generation.

Generates domain-valid NIDS neighborhoods:

1. **Protocol**: sampled from training distribution (or held fixed if
   no X_train).  This allows LIME to attribute to protocol changes.
2. **Discrete features**: sampled from training data filtered by the
   sampled protocol value for that row.
3. **Continuous features**: Gaussian perturbation around the input.
4. **Enforcer**: applied per-protocol-group to repair cross-feature
   constraints (hierarchical, arithmetic, bounded ranges, etc.).

Every row the model sees is a physically valid packet.
"""

from __future__ import annotations

import numpy as np

from pa_xai.core import backend as _backend
from pa_xai.core.constraints import ConstraintEnforcer
from pa_xai.core.schemas import (
    DatasetSchema,
    TCP_PROTOCOL_INT,
    UDP_PROTOCOL_INT,
    ICMP_PROTOCOL_INT,
    detect_protocol_encoding,
)


class DomainConstraintFuzzer:
    """Generates constrained neighborhoods for NIDS flow data.

    Uses conditioned marginal sampling: protocol is sampled from
    the training distribution, discrete features are sampled from
    their protocol-filtered training distribution, continuous
    features get Gaussian noise, and the ConstraintEnforcer repairs
    cross-feature violations per protocol group.

    Args:
        schema: DatasetSchema defining feature metadata and constraints.
        X_train: Training data for protocol and discrete feature sampling.
            If None, all discrete features (including protocol) are held
            fixed at the input value.
        tcp_label_value: For string-encoded protocol columns, the integer
            label representing TCP.
    """

    def __init__(
        self,
        schema: DatasetSchema,
        X_train: np.ndarray | None = None,
        tcp_label_value: int | float | None = None,
        udp_label_value: int | float | None = None,
        icmp_label_value: int | float | None = None,
        scaler=None,
    ) -> None:
        self.schema = schema
        self.enforcer = ConstraintEnforcer(schema)
        # PA-LIME v2 neighborhood arm: "fuzzer" (default, deployed resampling
        # cloud) or "projection" (projection-only cloud — protocol/discrete
        # columns pinned, continuous perturbations projected onto the flow's
        # protocol-valid manifold).  ``generate`` dispatches on this attribute so
        # the selection survives loky pickling of the fuzzer.
        self.neighborhood_mode = "fuzzer"
        self.tcp_label_value = tcp_label_value
        self.udp_label_value = udp_label_value
        self.icmp_label_value = icmp_label_value

        # Optional MinMax scaler.  When provided, neighborhoods are GENERATED in
        # the scaler's (model) space but constraints are ENFORCED in raw
        # (physical) units — protocol invariants (max>=mean>=min, integer counts,
        # Flow Bytes/s = 1e6*(fwd+bwd)/dur, the -1 Init_Win sentinel, bounded
        # ports/windows) are defined on raw values and MinMax scaling does not
        # commute with them.  Enforcing on scaled data with the raw-unit schema
        # was the "space bug" that zeroed all TCP-only features.
        self.scaler = scaler
        if scaler is not None:
            self._data_min = scaler.data_min_.astype(np.float64)
            data_range = (scaler.data_max_ - scaler.data_min_).astype(np.float64)
            self._data_range = data_range
            safe = data_range.copy()
            safe[safe < 1e-12] = 1.0
            self._data_range_safe = safe

        # Explicit seed for the compiled sampler.  None means "draw from NumPy's
        # global stream", which keeps run-level seeding meaningful for callers
        # that never set one.  Assigning a seed restarts the sequence.
        self._seed: int | None = None
        self._seed_calls = 0

        # Precompute distributions from training data
        self._protocol_values: np.ndarray | None = None
        self._discrete_distributions: dict[int, dict[int, np.ndarray]] = {}
        if X_train is not None:
            self._build_distributions(X_train)

    def _build_distributions(self, X_train: np.ndarray) -> None:
        """Build empirical distributions from training data.

        - Protocol distribution: all protocol values in X_train (for sampling).
        - Per-protocol discrete distributions: for each protocol, the
          observed values of each discrete feature.
        """
        s = self.schema
        # Any compiled pools were built from the OLD distributions; drop them
        # before rebuilding.  Must be before every early return below.
        _backend.invalidate(self)

        # Protocol distribution
        if s.protocol_index is not None:
            self._protocol_values = X_train[:, s.protocol_index].copy()
            protocols = np.unique(self._protocol_values)
        else:
            protocols = np.array([None])

        # Per-protocol discrete feature distributions
        if not s.discrete_indices:
            return

        for proto in protocols:
            proto_key = int(proto) if proto is not None else -1
            if proto is not None and s.protocol_index is not None:
                mask = X_train[:, s.protocol_index] == proto
                subset = X_train[mask]
            else:
                subset = X_train

            if len(subset) == 0:
                continue

            feat_dists: dict[int, np.ndarray] = {}
            for idx in s.discrete_indices:
                if idx == s.protocol_index:
                    continue
                feat_dists[idx] = subset[:, idx].copy()
            self._discrete_distributions[proto_key] = feat_dists

    @property
    def seed(self) -> int | None:
        """Seed for the compiled sampler, or None to use NumPy's global stream.

        Successive ``generate`` calls draw successive neighborhoods rather than
        repeating one: a fixed seed reproduces the SEQUENCE, not a single cloud.
        Reassigning the seed (even to the same value) restarts that sequence, so
        a test or a run can replay from a known point.
        """
        return self._seed

    @seed.setter
    def seed(self, value: int | None) -> None:
        self._seed = None if value is None else int(value)
        self._seed_calls = 0

    def _resolve_encoding(self, x_row: np.ndarray):
        """Resolve protocol encoding and label values."""
        encoding = self.schema.protocol_encoding
        tcp_val = TCP_PROTOCOL_INT
        udp_val = UDP_PROTOCOL_INT
        icmp_val = ICMP_PROTOCOL_INT

        if self.schema.protocol_index is not None:
            if encoding == "auto":
                encoding = detect_protocol_encoding(
                    x_row, self.schema.protocol_feature, self.schema.feature_names
                )
            if encoding == "string":
                tcp_val = self.tcp_label_value if self.tcp_label_value is not None else TCP_PROTOCOL_INT
                udp_val = self.udp_label_value if self.udp_label_value is not None else UDP_PROTOCOL_INT
                icmp_val = self.icmp_label_value if self.icmp_label_value is not None else ICMP_PROTOCOL_INT

        return encoding, tcp_val, udp_val, icmp_val

    def generate(
        self,
        x_row: np.ndarray,
        num_samples: int,
        sigma: float | np.ndarray,
    ) -> np.ndarray:
        """Generate a constrained neighborhood around a single instance.

        Generation strategy:
          1. Sample protocol from training distribution (categorical).
          2. For each row, sample discrete features from that row's
             protocol-filtered training distribution.
          3. Gaussian noise on continuous features.
          4. Group by protocol, run enforcer per group.
          5. Row 0 is the original input (enforcer-cleaned).

        Args:
            x_row: 1D array of shape (D,).
            num_samples: Number of synthetic samples.
            sigma: Scalar or per-feature array of shape (D,).

        Returns:
            2D array of shape (num_samples, D) with row 0 being x_row
            after constraint enforcement.
        """
        if self.neighborhood_mode == "projection":
            return self.generate_projection(x_row, num_samples, sigma)
        if _backend.use_rust():
            return self._generate_rust(x_row, num_samples, sigma, pin_discrete=False)

        s = self.schema
        x_row = np.asarray(x_row)
        d = len(x_row)

        # Preserve the caller's dtype.  The deployed scaled-space pipeline passes
        # float32 (values in ~[0,1]) so host<->device transfer stays cheap and the
        # GPU model casts to float32 anyway.  Raw-space callers (validity control,
        # attacks) pass float64 so that large-magnitude physical features
        # (microsecond IAT/Idle up to ~1e8) survive constraint enforcement without
        # float32 cancellation — the source of non-idempotent re-enforcement.
        dtype = x_row.dtype if np.issubdtype(x_row.dtype, np.floating) else np.float64
        neighborhood = np.tile(x_row, (num_samples, 1)).astype(dtype)

        # Identify continuous columns (everything not discrete, not protocol)
        discrete_set = set(s.discrete_indices)
        if s.protocol_index is not None:
            discrete_set.add(s.protocol_index)
        cont_indices = [i for i in range(d) if i not in discrete_set]

        # --- Continuous features: Gaussian perturbation ---
        if cont_indices:
            if np.isscalar(sigma):
                noise = np.random.normal(0, sigma, (num_samples, len(cont_indices)))
            else:
                sigma_arr = np.asarray(sigma)
                noise = np.random.normal(0, sigma_arr[cont_indices], (num_samples, len(cont_indices)))
            neighborhood[1:, cont_indices] += noise[1:]

        # --- Protocol: sample from training distribution ---
        if s.protocol_index is not None and self._protocol_values is not None:
            sampled_protocols = np.random.choice(
                self._protocol_values, size=num_samples - 1,
            )
            neighborhood[1:, s.protocol_index] = sampled_protocols

        # --- Discrete features: vectorized per-protocol-group sampling ---
        if self._discrete_distributions:
            if s.protocol_index is not None:
                proto_keys = neighborhood[1:, s.protocol_index].astype(int)
                for proto_key, dist in self._discrete_distributions.items():
                    mask = proto_keys == proto_key
                    count = mask.sum()
                    if count == 0:
                        continue
                    for idx, values in dist.items():
                        neighborhood[1:][mask, idx] = np.random.choice(
                            values, size=count,
                        )
            else:
                # No protocol column — use the fallback key (-1)
                dist = self._discrete_distributions.get(-1, {})
                count = num_samples - 1
                for idx, values in dist.items():
                    neighborhood[1:, idx] = np.random.choice(values, size=count)

        # --- Pin row 0 to original ---
        neighborhood[0, :] = x_row

        # --- Enforce constraints per protocol group ---
        encoding, tcp_val, udp_val, icmp_val = self._resolve_encoding(x_row)

        if self.scaler is not None:
            # Generated in scaled space -> enforce in RAW units -> back to scaled.
            raw = neighborhood.astype(np.float64) * self._data_range + self._data_min
            self._enforce_grouped(raw, encoding, tcp_val, udp_val, icmp_val)
            scaled = (raw - self._data_min) / self._data_range_safe
            neighborhood = scaled.astype(neighborhood.dtype)
        else:
            self._enforce_grouped(neighborhood, encoding, tcp_val, udp_val, icmp_val)

        return neighborhood

    def generate_projection(
        self,
        x_row: np.ndarray,
        num_samples: int,
        sigma: float | np.ndarray,
    ) -> np.ndarray:
        """Generate a PROJECTION-ONLY neighborhood around a single instance.

        Arms B/D of the PA-LIME v2 2x2 (§3.4). Unlike ``generate`` (the deployed
        fuzzer), this does NOT resample the protocol column or the discrete
        features: every row keeps the explained flow's protocol (and its discrete
        values), so the whole cloud lives in a SINGLE protocol group. Only the
        continuous features get Gaussian perturbation; the ConstraintEnforcer then
        projects each perturbed row back onto that protocol's valid manifold.

        The result is a "projection-only" cloud on the protocol-valid manifold M_P
        rather than a mixed-protocol resampling cloud. Row 0 is the enforced
        original instance. Impossible mass stays exactly 0 for the valid-subspace
        surrogate (the pinned columns are still I_P for this flow).

        Args:
            x_row: 1D array of shape (D,).
            num_samples: Number of synthetic samples.
            sigma: Scalar or per-feature array of shape (D,).

        Returns:
            2D array of shape (num_samples, D) with row 0 being x_row after
            constraint enforcement.
        """
        if _backend.use_rust():
            return self._generate_rust(x_row, num_samples, sigma, pin_discrete=True)

        s = self.schema
        x_row = np.asarray(x_row)
        d = len(x_row)

        dtype = x_row.dtype if np.issubdtype(x_row.dtype, np.floating) else np.float64
        neighborhood = np.tile(x_row, (num_samples, 1)).astype(dtype)

        # Continuous columns only: everything not discrete and not protocol.
        discrete_set = set(s.discrete_indices)
        if s.protocol_index is not None:
            discrete_set.add(s.protocol_index)
        cont_indices = [i for i in range(d) if i not in discrete_set]

        # --- Continuous features: Gaussian perturbation (rows 1..N) ---
        if cont_indices:
            if np.isscalar(sigma):
                noise = np.random.normal(0, sigma, (num_samples, len(cont_indices)))
            else:
                sigma_arr = np.asarray(sigma)
                noise = np.random.normal(0, sigma_arr[cont_indices], (num_samples, len(cont_indices)))
            neighborhood[1:, cont_indices] += noise[1:]

        # Protocol + discrete columns are NOT resampled: they remain pinned at
        # x_row (this is the whole point of the projection-only arm).

        # --- Pin row 0 to original ---
        neighborhood[0, :] = x_row

        # --- Project onto the protocol-valid manifold via the enforcer ---
        encoding, tcp_val, udp_val, icmp_val = self._resolve_encoding(x_row)

        if self.scaler is not None:
            # Generated in scaled space -> enforce in RAW units -> back to scaled.
            raw = neighborhood.astype(np.float64) * self._data_range + self._data_min
            self._enforce_grouped(raw, encoding, tcp_val, udp_val, icmp_val)
            scaled = (raw - self._data_min) / self._data_range_safe
            neighborhood = scaled.astype(neighborhood.dtype)
        else:
            self._enforce_grouped(neighborhood, encoding, tcp_val, udp_val, icmp_val)

        return neighborhood

    def _rust_sampling_tables(self):
        """The compiled sampling pools, built once and cached on the fuzzer.

        The pools are the whole training protocol column plus every discrete
        feature's observed values, which runs to millions of values.  Handing
        them across the FFI boundary per anchor copies all of it every time and
        costs far more than the sampling it feeds; building them once here is
        what makes the compiled sampler worth having.

        Invalidated whenever the distributions are rebuilt, so a fuzzer that is
        re-fitted cannot keep sampling from stale pools.
        """
        def build():
            rs = _backend.rust_module()
            # NumPy arrays cross the boundary directly.  A ``tolist()`` round trip
            # allocates millions of boxed Python floats for pyo3 to immediately
            # unbox again, measured at 511 ms per fuzzer on a 500k-row split.
            dists = [
                (int(proto),
                 [(int(i), np.ascontiguousarray(v, dtype=np.float64))
                  for i, v in feats.items()])
                for proto, feats in self._discrete_distributions.items()
            ]
            protos = np.ascontiguousarray(
                self._protocol_values
                if self._protocol_values is not None
                else np.empty(0),
                dtype=np.float64,
            )
            return rs.SamplingTables(protos, dists)

        return _backend.sampling_tables(self, build)

    def _generate_rust(
        self,
        x_row: np.ndarray,
        num_samples: int,
        sigma: float | np.ndarray,
        *,
        pin_discrete: bool,
    ) -> np.ndarray:
        """Compiled neighborhood generation (sampling and enforcement fused).

        The compiled sampler draws from an explicit seed rather than NumPy's
        global state, so a neighborhood is reproducible from its recorded seed
        alone.  When ``self.seed`` is unset the seed is drawn from the NumPy
        global stream, which keeps run-level seeding meaningful for callers that
        seed NumPy and never set one.  The stream itself differs from NumPy's, so
        generated neighborhoods match the reference distributionally, not
        bit-for-bit.
        """
        rs = _backend.rust_module()
        compiled = _backend.compiled_schema(self.schema)
        s = self.schema
        x = np.ascontiguousarray(np.asarray(x_row), dtype=np.float64).ravel()
        d = x.shape[0]

        if np.isscalar(sigma):
            sigma_vec = np.full(d, float(sigma), dtype=np.float64)
        else:
            sigma_vec = np.ascontiguousarray(np.asarray(sigma), dtype=np.float64).ravel()

        encoding, tcp_val, udp_val, icmp_val = self._resolve_encoding(np.asarray(x_row))

        tables = self._rust_sampling_tables()

        seed = self._seed
        if seed is None:
            # No seed set: draw from the NumPy global stream, so a caller who
            # seeds NumPy still gets a reproducible run without knowing this
            # backend exists.
            call_seed = int(np.random.randint(0, 2**63 - 1))
        else:
            # A fixed seed must not hand every anchor the SAME noise pattern, so
            # mix in a per-call counter. The sequence of neighborhoods is then
            # reproducible from the seed, while successive calls differ.
            self._seed_calls += 1
            call_seed = (int(seed) * 0x9E3779B97F4A7C15 + self._seed_calls) % (2**63 - 1)

        data_min = getattr(self, "_data_min", None) if self.scaler is not None else None
        data_range = getattr(self, "_data_range", None) if self.scaler is not None else None

        out = rs.generate_neighborhood(
            x,
            int(num_samples),
            sigma_vec,
            compiled,
            tables,
            int(call_seed),
            data_min,
            data_range,
            float(tcp_val),
            float(udp_val),
            float(icmp_val),
            pin_discrete,
        )
        dtype = (
            np.asarray(x_row).dtype
            if np.issubdtype(np.asarray(x_row).dtype, np.floating)
            else np.float64
        )
        # Row 0 is the anchor after enforcement, matching the reference contract.
        return out.astype(dtype, copy=False)

    def _enforce_grouped(
        self, nb: np.ndarray, encoding: str, tcp_val, udp_val, icmp_val,
    ) -> None:
        """Enforce constraints in-place on ``nb`` (raw units), per protocol group."""
        s = self.schema
        if s.protocol_index is not None:
            unique_protos = np.unique(nb[:, s.protocol_index])
            for proto in unique_protos:
                mask = nb[:, s.protocol_index] == proto
                group = nb[mask]
                self.enforcer.enforce(
                    group,
                    protocol_value=float(proto),
                    protocol_encoding=encoding,
                    tcp_label_value=tcp_val,
                    udp_label_value=udp_val,
                    icmp_label_value=icmp_val,
                )
                nb[mask] = group
        else:
            self.enforcer.enforce(
                nb,
                protocol_value=None,
                protocol_encoding=encoding,
                tcp_label_value=tcp_val,
                udp_label_value=udp_val,
                icmp_label_value=icmp_val,
            )
