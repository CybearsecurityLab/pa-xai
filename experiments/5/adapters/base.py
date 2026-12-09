"""Adapter contract + method-agnostic query tap for the cross-method validity benchmark.

Every explanation pipeline (PA-XAI / std-LIME / std-SHAP / CHILLI / TRUSTEE / DeepAID)
is wrapped in a :class:`MethodAdapter` that returns a uniform :class:`AdapterOutput`.
The scorer (``experiments/5/scoring.py``) reads ONLY those fields, so a new method is
added by writing one adapter — never by touching the scorer.

The :class:`QueryTap` wraps a model's ``predict`` function and reservoir-samples every
matrix a method actually evaluates the model on.  Validity is then scored on what the
method DID, not on what its docs claim (spec §1.4).  Gradient / reference-search methods
that do not "query" with perturbed rows instead push their integration-path / trajectory
points through :meth:`QueryTap.log_path_points`.

See docs/BENCHMARK_HARNESS_SPEC.md §1.2 and §1.4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


# Attribution semantics tags — the scorer keys the metric-applicability matrix (§2.7)
# off this value, deciding which metrics are magnitude-valid vs rank-only.
ATTR_SEMANTICS = ("additive", "difference", "path-count")
# Exact-zero (impossible-attribution) guarantee classes.
GUARANTEE_CLASSES = ("proof", "empirical", "none")


@dataclass
class AdapterOutput:
    """Uniform per-method output the scorer consumes (spec §1.2).

    Attributes:
        attributions: (n, d) float32 aligned to ``bundle.feature_names``, or None ONLY
            if the method has no per-feature quantity at all.
        attr_semantics: "additive" (Shapley/LIME/IG-like) | "difference" (DeepAID) |
            "path-count" (TRUSTEE).  Drives magnitude-valid vs rank-only scoring.
        references: (n, d) or (1, d) RAW-unit reference/baseline points, or None.
        per_sample_ms: wall latency per explained instance (§2.8 protocol).
        locality: "per-flow" | "global-surrogate".
        model_access: "black-box" | "gradient".
        guarantee: "proof" | "empirical" | "none" — exact-zero guarantee class.
        provenance: "public-code" | "our-impl" | "in-repo".
        extras: method-native artifacts (fidelity, K, iters, distill_s, …) for disclosure.
        query_semantics: how QueryTap points were produced — "perturbation" |
            "trajectory" (gradient/search path) | "distill" (surrogate training queries) |
            "none" (no neighborhood, e.g. Deep/TreeSHAP).  Chooses the query-validity cell
            label; "none" prints ``n/a (no perturbation neighborhood)``.
    """

    attributions: np.ndarray | None
    attr_semantics: str
    references: np.ndarray | None
    per_sample_ms: float
    locality: str
    model_access: str
    guarantee: str
    provenance: str
    extras: dict = field(default_factory=dict)
    query_semantics: str = "perturbation"
    scored_row_mask: np.ndarray | None = None
    """Optional boolean mask over the ``n`` explained rows selecting the rows that carry a
    REAL explanation (spec §2.6 / B2).  When set, the scorer restricts every attribution- and
    reference-based metric to these rows — used by DeepAID so only AE-interpreted anomalies
    (not self-referenced pass-through rows) enter reference-validity / impossible-mass / top-10.
    ``None`` means every row is scored (the default for methods that explain all rows)."""

    def __post_init__(self) -> None:
        if self.attr_semantics not in ATTR_SEMANTICS:
            raise ValueError(
                f"attr_semantics must be one of {ATTR_SEMANTICS}, got {self.attr_semantics!r}"
            )
        if self.guarantee not in GUARANTEE_CLASSES:
            raise ValueError(
                f"guarantee must be one of {GUARANTEE_CLASSES}, got {self.guarantee!r}"
            )
        if self.attributions is not None:
            self.attributions = np.asarray(self.attributions, dtype=np.float32)
            if self.attributions.ndim != 2:
                raise ValueError(
                    f"attributions must be 2-D (n, d); got {self.attributions.shape}"
                )
        if self.references is not None:
            self.references = np.asarray(self.references, dtype=np.float64)
            if self.references.ndim != 2:
                raise ValueError(
                    f"references must be 2-D (n or 1, d); got {self.references.shape}"
                )
        if self.scored_row_mask is not None:
            self.scored_row_mask = np.asarray(self.scored_row_mask, dtype=bool)
            if self.scored_row_mask.ndim != 1:
                raise ValueError(
                    f"scored_row_mask must be 1-D (n,); got {self.scored_row_mask.shape}"
                )


class MethodAdapter(Protocol):
    """One adapter per (dataset, model) call (spec §1.2)."""

    name: str
    family: str                        # "perturbation"|"gradient"|"reference-search"|"surrogate"
    supported_models: frozenset        # subset of {"DNN","RF","XGB"} (+ "AE" for DeepAID)

    def explain(self, model, bundle, indices, seed, query_tap) -> AdapterOutput:
        ...


class _Reservoir:
    """Uniform sample of an unbounded row stream (vectorized Algorithm R).

    Row i (globally 1-indexed) is accepted with probability capacity/i and, if
    accepted, overwrites a uniformly chosen slot, so the retained sample is
    uniform over everything seen without holding it all.
    """

    def __init__(self, capacity: int, rng) -> None:
        self.capacity = int(capacity)
        self.rng = rng
        self._buf: np.ndarray | None = None
        self._filled = 0
        self._seen = 0

    def ingest(self, X) -> None:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X.size == 0:
            return
        m, d = X.shape
        if self._buf is None:
            self._buf = np.empty((self.capacity, d), dtype=np.float64)
        if self._filled < self.capacity:
            take = min(self.capacity - self._filled, m)
            self._buf[self._filled : self._filled + take] = X[:take]
            self._filled += take
            self._seen += take
            X = X[take:]
            m = len(X)
            if m == 0:
                return
        idx_global = self._seen + np.arange(1, m + 1)
        accept = self.rng.random(m) < (self.capacity / idx_global)
        acc = np.where(accept)[0]
        if acc.size:
            slots = self.rng.integers(0, self.capacity, size=acc.size)
            self._buf[slots] = X[acc]
        self._seen += m

    def matrix(self) -> np.ndarray:
        if self._buf is None or self._filled == 0:
            return np.zeros((0, 0))
        return self._buf[: self._filled].copy()


class QueryTap:
    """Wraps ``predict_fn``; reservoir-samples every row the method feeds the model.

    Validity is scored on what the method DID.  For gradient / reference-search methods
    that do not query with perturbed rows, call :meth:`log_path_points` with the
    integration-path / optimizer-trajectory points instead (spec §1.4).

    The reservoir is a vectorized Algorithm-R sample over rows in MODEL space; the scorer
    inverse-transforms it to RAW units before ``validity_report`` (validity is physical,
    never scaled-space — exp1 precedent).
    """

    def __init__(self, predict_fn, scaler=None, capacity: int = 200_000, seed: int = 0):
        self.predict_fn = predict_fn
        self.scaler = scaler
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(seed)
        # Two reservoirs, because rows arrive in two representations. Model-space
        # rows are what the model was called with and must be inverse-transformed
        # before scoring; raw rows (a gradient method's path points) are already
        # in raw units and must NOT be round-tripped, since the validity check
        # has exact-equality families that a min-max round-trip can flip.
        self._model = _Reservoir(self.capacity, self.rng)
        self._raw = _Reservoir(self.capacity, self.rng)
        self.n_calls = 0
        self.n_rows_seen = 0

    def __call__(self, X):
        self.n_calls += 1
        arr = np.atleast_2d(np.asarray(X))
        self.n_rows_seen += len(arr)
        self._model.ingest(arr)
        return self.predict_fn(X)

    def log_path_points(self, X) -> None:
        """Record trajectory points given in MODEL space."""
        arr = np.atleast_2d(np.asarray(X))
        self.n_rows_seen += len(arr)
        self._model.ingest(arr)

    def log_raw_points(self, X) -> None:
        """Record points already in RAW units.

        A gradient method has no perturbation neighborhood to observe; the points
        at which it evaluates the model are its integration-path points, and they
        are produced in raw units. Kept separate so they reach the checker
        unmodified.
        """
        arr = np.atleast_2d(np.asarray(X))
        self.n_rows_seen += len(arr)
        self._raw.ingest(arr)

    def sampled_matrix(self) -> np.ndarray:
        """Reservoir of queried rows in MODEL space (n<=capacity, d)."""
        return self._model.matrix()

    def sampled_matrix_raw(self) -> np.ndarray:
        """Every captured evaluation point in RAW units, for ``validity_report``."""
        parts = []
        m = self._model.matrix()
        if m.size:
            parts.append(self.scaler.inverse_transform(m) if self.scaler is not None else m)
        r = self._raw.matrix()
        if r.size:
            parts.append(r)
        if not parts:
            return np.zeros((0, 0))
        return parts[0] if len(parts) == 1 else np.vstack(parts)
