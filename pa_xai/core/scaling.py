"""Raw-space helpers for models trained on scaled features.

The constraint enforcer reasons in raw feature units (integer rounding, packet
rates, protocol numbers).  When a model was trained on scaled inputs (for
example ``MinMaxScaler``), explainers must fuzz and enforce in raw space and
hand the model scaled values.  ``RawSpace`` wraps any affine sklearn scaler
(``transform`` / ``inverse_transform``) for that purpose.
"""

from __future__ import annotations

import numpy as np


class RawSpace:
    """Convert between the model's (scaled) space and raw feature units.

    With ``scaler=None`` every conversion is the identity.
    """

    def __init__(self, scaler=None) -> None:
        self.scaler = scaler
        self._unit: np.ndarray | None = None

    @property
    def active(self) -> bool:
        return self.scaler is not None

    def to_raw(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.scaler is None:
            return X
        return self.scaler.inverse_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

    def to_scaled(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.scaler is None:
            return X
        return self.scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

    def raw_per_scaled_unit(self, n_features: int) -> np.ndarray:
        """Raw-unit size of one scaled unit, per feature (affine scalers)."""
        if self.scaler is None:
            return np.ones(n_features)
        if self._unit is None:
            hi = self.scaler.inverse_transform(np.ones((1, n_features)))
            lo = self.scaler.inverse_transform(np.zeros((1, n_features)))
            self._unit = np.abs((hi - lo)[0])
        return self._unit
