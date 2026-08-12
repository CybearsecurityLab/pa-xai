"""Feature-occlusion attribution (standard) and its protocol-aware variant.

Occlusion is a perturbation-based attribution: each feature (or feature
group) is replaced by a baseline value and the change in the model's output
for the predicted class is recorded as that feature's importance:

    attribution[i, j] = f(x_i)[c_i] - f(x_i with feature j occluded)[c_i]

where ``c_i`` is the predicted class of instance ``x_i``.

The **protocol-aware** variant (``ProtocolAwareOcclusion``) projects every
occluded vector back onto the protocol-valid manifold using the shared
``ConstraintEnforcer`` before it is scored.  This means occlusion is measured
over *reachable, protocol-consistent* network states rather than arbitrary
(and often impossible) vectors — directly exercising the PA-XAI thesis for a
perturbation-based method.  A consequence is that occluding a feature the
protocol invariants derive from another (e.g. a duplicate/derived column, or
the protocol column itself) is partially or fully undone by the projection,
so its attribution reflects the constrained reality of the traffic.
"""

from __future__ import annotations

import numpy as np

from pa_xai.core.constraints import ConstraintEnforcer
from pa_xai.core.result import ExplanationResult
from pa_xai.core.schemas import DatasetSchema


def _baseline_vector(baseline, d: int) -> np.ndarray:
    if baseline is None:
        return np.zeros(d, dtype=np.float32)
    base = np.asarray(baseline, dtype=np.float32).reshape(-1)
    if base.shape[0] != d:
        raise ValueError(f"baseline has {base.shape[0]} entries, expected {d}")
    return base


class OcclusionExplainer:
    """Standard (protocol-agnostic) feature-occlusion attribution.

    Args:
        predict_fn: Callable ``(N, D) -> (N, C)`` returning class scores /
            probabilities.
        baseline: Per-feature replacement value, shape ``(D,)``. ``None`` uses
            an all-zero baseline (matches the zero reference of the standard
            IG/DeepLIFT configuration).
    """

    def __init__(self, predict_fn, baseline: np.ndarray | None = None) -> None:
        self.predict_fn = predict_fn
        self.baseline = baseline

    def explain_batch(self, X: np.ndarray) -> np.ndarray:
        """Return occlusion attributions of shape ``(N, D)``."""
        X = np.asarray(X, dtype=np.float32)
        n, d = X.shape
        base = _baseline_vector(self.baseline, d)

        base_preds = np.asarray(self.predict_fn(X))
        targets = np.argmax(base_preds, axis=1)
        rows = np.arange(n)
        f_x = base_preds[rows, targets]

        attributions = np.zeros((n, d), dtype=np.float32)
        for j in range(d):
            X_occ = X.copy()
            X_occ[:, j] = base[j]
            occ_preds = np.asarray(self.predict_fn(X_occ))
            attributions[:, j] = f_x - occ_preds[rows, targets]
        return attributions


class ProtocolAwareOcclusion:
    """Protocol-aware feature occlusion.

    Identical to :class:`OcclusionExplainer` except every occluded vector is
    projected through the shared :class:`ConstraintEnforcer` (imported from
    ``pa_xai.core.constraints``) so occlusion is scored only over
    protocol-valid states.

    Because the projector needs the instance's own protocol value (protocol
    gating is per-flow), attribution is computed one instance at a time: the
    ``D`` single-feature-occluded copies of an instance are enforced together
    with that instance's protocol value, then scored in a single batched
    ``predict_fn`` call.
    """

    def __init__(
        self,
        schema: DatasetSchema,
        predict_fn,
        baseline: np.ndarray | None = None,
        scaler=None,
    ) -> None:
        self.schema = schema
        self.enforcer = ConstraintEnforcer(schema)
        self.predict_fn = predict_fn
        self.baseline = baseline
        # Optional MinMax scaler.  When set, occluded vectors are projected onto
        # the protocol-valid manifold in RAW (physical) units — enforcing on the
        # scaled inputs with the raw-unit schema is the "space bug" that clamps
        # every feature to the wrong bounds and zeroes all TCP-only columns.
        self.scaler = scaler
        if scaler is not None:
            self._data_min = scaler.data_min_.astype(np.float64)
            data_range = (scaler.data_max_ - scaler.data_min_).astype(np.float64)
            self._data_range = data_range
            safe = data_range.copy()
            safe[safe < 1e-12] = 1.0
            self._data_range_safe = safe

    def _enforce_scaled(self, X_occ: np.ndarray, proto_val_scaled) -> np.ndarray:
        """Enforce constraints on a scaled block by round-tripping through raw units."""
        encoding = self.schema.protocol_encoding
        if self.scaler is None:
            proto = float(proto_val_scaled) if proto_val_scaled is not None else None
            self.enforcer.enforce(X_occ, protocol_value=proto, protocol_encoding=encoding)
            return X_occ
        raw = X_occ.astype(np.float64) * self._data_range + self._data_min
        proto = None
        if self.schema.protocol_index is not None and proto_val_scaled is not None:
            proto = float(raw[0, self.schema.protocol_index])
        self.enforcer.enforce(raw, protocol_value=proto, protocol_encoding=encoding)
        scaled = (raw - self._data_min) / self._data_range_safe
        return scaled.astype(X_occ.dtype)

    def explain_batch(self, X: np.ndarray) -> np.ndarray:
        """Return protocol-aware occlusion attributions of shape ``(N, D)``."""
        X = np.asarray(X, dtype=np.float32)
        n, d = X.shape
        base = _baseline_vector(self.baseline, d)
        proto_idx = self.schema.protocol_index

        base_preds = np.asarray(self.predict_fn(X))
        targets = np.argmax(base_preds, axis=1)
        f_x = base_preds[np.arange(n), targets]

        attributions = np.zeros((n, d), dtype=np.float32)
        feat_rows = np.arange(d)
        for i in range(n):
            x = X[i]
            # (D, D): row j is x with feature j occluded.
            X_occ = np.repeat(x[None, :], d, axis=0)
            X_occ[feat_rows, feat_rows] = base
            proto_val = float(x[proto_idx]) if proto_idx is not None else None
            X_occ = self._enforce_scaled(X_occ, proto_val)
            occ_preds = np.asarray(self.predict_fn(X_occ))
            attributions[i] = f_x[i] - occ_preds[feat_rows, targets[i]]
        return attributions

    def explain_instance(self, x_row: np.ndarray) -> ExplanationResult:
        """Single-instance convenience wrapper returning an ExplanationResult."""
        attrs = self.explain_batch(np.asarray(x_row, dtype=np.float32)[None, :])[0]
        base_preds = np.asarray(self.predict_fn(np.asarray(x_row)[None, :]))
        target = int(np.argmax(base_preds[0]))
        return ExplanationResult(
            feature_names=list(self.schema.feature_names),
            attributions=attrs,
            method="pa_occlusion",
            predicted_class=target,
            num_samples=None,
        )
