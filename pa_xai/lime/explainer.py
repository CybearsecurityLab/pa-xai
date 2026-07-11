"""Protocol-Aware LIME explainer for NIDS model auditing."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from pa_xai.lime.fuzzer import DomainConstraintFuzzer
from pa_xai.core.result import ExplanationResult
from pa_xai.core.schemas import DatasetSchema


def _predict_chunked(predict_fn, X: np.ndarray, chunk: int | None) -> np.ndarray:
    """Call predict_fn over X in row-chunks and concatenate.

    Bounds peak memory (e.g. GPU) when X is a large concatenation of many
    instances' neighborhoods — DNNWrapper.predict_proba uploads the whole
    input at once, so we cap the rows per forward pass.
    """
    if chunk is None or len(X) <= chunk:
        return predict_fn(X)
    parts = [predict_fn(X[i:i + chunk]) for i in range(0, len(X), chunk)]
    return np.concatenate(parts, axis=0)


class ProtocolAwareLIME:
    """Protocol-Aware Local Interpretable Model-Agnostic Explanations.

    Uses conditioned marginal sampling: discrete features are sampled
    from their protocol-filtered training distribution, continuous
    features get Gaussian noise.  If X_train is not provided, discrete
    features are held fixed.

    Args:
        schema: DatasetSchema with feature metadata and protocol constraints.
        X_train: Training data for discrete feature sampling.
        tcp_label_value: For string-encoded protocol columns, the label-encoded
            integer representing TCP.
        ridge_alpha: Regularization strength for the Ridge surrogate.
    """

    def __init__(
        self,
        schema: DatasetSchema,
        X_train: np.ndarray | None = None,
        tcp_label_value: int | float | None = None,
        ridge_alpha: float = 1.0,
    ) -> None:
        self.schema = schema
        self.fuzzer = DomainConstraintFuzzer(
            schema, X_train=X_train, tcp_label_value=tcp_label_value,
        )
        self.ridge_alpha = ridge_alpha

    def explain_instance(
        self,
        x_row: np.ndarray,
        predict_fn,
        num_samples: int = 5000,
        sigma: float | np.ndarray = 0.1,
        kernel_width: float | None = None,
        class_to_explain: int | None = None,
    ) -> ExplanationResult:
        """Generate a local explanation for a single instance.

        Args:
            x_row: 1D array of shape (D,).
            predict_fn: Callable (N, D) -> (N,) or (N, C).
            num_samples: Number of neighborhood samples.
            sigma: Perturbation scale. Scalar or per-feature array.
            kernel_width: Exponential kernel width. Default: 0.75 * sqrt(D).
            class_to_explain: For multi-class, which column to explain.

        Returns:
            ExplanationResult with attributions, fidelity, feature names.
        """
        # 1. Generate constrained neighborhood
        neighborhood = self.fuzzer.generate(x_row, num_samples, sigma)

        # 2. Get black-box predictions
        raw_preds = predict_fn(neighborhood)

        # 3-4. Fit the weighted local surrogate.
        return self._fit_surrogate(
            neighborhood, raw_preds, num_samples, kernel_width, class_to_explain,
        )

    def _fit_surrogate(
        self,
        neighborhood: np.ndarray,
        raw_preds: np.ndarray,
        num_samples: int,
        kernel_width: float | None,
        class_to_explain: int | None,
    ) -> ExplanationResult:
        """Fit the weighted Ridge surrogate on a neighborhood + its predictions.

        Shared by explain_instance (per-sample predict) and explain_batch
        (one batched predict split across instances).
        """
        d = neighborhood.shape[1]

        # Handle multi-class
        predicted_class = None
        if raw_preds.ndim == 2:
            if class_to_explain is None:
                class_to_explain = int(np.argmax(raw_preds[0]))
            predicted_class = class_to_explain
            y_neighborhood = raw_preds[:, class_to_explain]
        else:
            y_neighborhood = raw_preds

        # Proximity weights (euclidean distance to the query, i.e. row 0).
        # Direct norm avoids sklearn's per-call array validation + generic dispatch.
        query = neighborhood[0:1]
        distances = np.linalg.norm(neighborhood - query, axis=1)

        if kernel_width is None:
            kernel_width = 0.75 * np.sqrt(d)

        weights = np.exp(-(distances ** 2) / (2 * kernel_width ** 2))

        surrogate = Ridge(alpha=self.ridge_alpha)
        surrogate.fit(neighborhood, y_neighborhood, sample_weight=weights)

        r_squared = surrogate.score(
            neighborhood, y_neighborhood, sample_weight=weights
        )
        local_prediction = float(surrogate.predict(query)[0])

        return ExplanationResult(
            feature_names=list(self.schema.feature_names),
            attributions=surrogate.coef_,
            method="pa_lime",
            predicted_class=predicted_class,
            num_samples=num_samples,
            r_squared=float(r_squared),
            intercept=float(surrogate.intercept_),
            local_prediction=local_prediction,
        )

    def explain_batch(
        self,
        X_rows: np.ndarray,
        predict_fn,
        num_samples: int = 2000,
        sigma: float | np.ndarray = 0.1,
        kernel_width: float | None = None,
        class_to_explain: int | None = None,
        predict_batch_size: int | None = 32768,
        n_jobs: int | None = None,
    ) -> list[ExplanationResult]:
        """Explain K instances with a SINGLE batched predict_fn call.

        Per-instance PA-LIME is dominated by ``predict_fn`` on the
        ``num_samples``-row neighborhood; issued one instance at a time it pays
        the model-invocation overhead (GPU launch + host<->device transfer for
        NNs, or joblib/predict dispatch for trees) K times.  This method
        generates every instance's constrained neighborhood, concatenates them
        into one ``(K * num_samples, D)`` matrix, and predicts once (chunked to
        bound memory), then fits the K local surrogates independently.

        Neighborhood generation and surrogate fitting are CPU-bound and released
        from the GIL by numpy/sklearn, so they optionally run across ``n_jobs``
        threads; the batched predict is the GPU-bound part.  Returns one
        ExplanationResult per input row, in input order.
        """
        X_rows = np.asarray(X_rows)
        k = len(X_rows)

        def _gen(i):
            return self.fuzzer.generate(X_rows[i], num_samples, sigma)

        def _fit(i, neigh, raw_all):
            raw = raw_all[i * num_samples:(i + 1) * num_samples]
            return self._fit_surrogate(
                neigh, raw, num_samples, kernel_width, class_to_explain,
            )

        if n_jobs and n_jobs > 1 and k > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=n_jobs) as ex:
                neighborhoods = list(ex.map(_gen, range(k)))
                stacked = np.concatenate(neighborhoods, axis=0)
                raw_all = _predict_chunked(predict_fn, stacked, predict_batch_size)
                return list(ex.map(
                    lambda i: _fit(i, neighborhoods[i], raw_all), range(k),
                ))

        neighborhoods = [_gen(i) for i in range(k)]
        stacked = np.concatenate(neighborhoods, axis=0)
        raw_all = _predict_chunked(predict_fn, stacked, predict_batch_size)
        return [_fit(i, neighborhoods[i], raw_all) for i in range(k)]

    def explain_pcap(
        self,
        pcap_path: str,
        predict_fn,
        feature_fn,
        feature_names: list[str],
        mode: str = "packet",
        num_samples: int = 5000,
        sigma: float = 0.1,
        kernel_width: float | None = None,
        class_to_explain: int | None = None,
        max_retries: int = 10,
    ) -> ExplanationResult:
        """Generate a local explanation from a PCAP file.

        Args:
            pcap_path: Path to the PCAP file.
            predict_fn: Callable over list[ParsedPacket|ParsedFlow] -> np.ndarray.
            feature_fn: Callable: ParsedPacket|ParsedFlow -> np.ndarray (1D).
            feature_names: Names for features returned by feature_fn.
            mode: "packet" or "flow".
        """
        from pa_xai.pcap.pipeline import PcapPipeline

        pipeline = PcapPipeline(max_retries=max_retries)
        neighborhood_samples = pipeline.generate_neighborhood(pcap_path, num_samples, sigma, mode=mode)

        features = np.array([feature_fn(s) for s in neighborhood_samples])
        d = features.shape[1]

        raw_preds = predict_fn(neighborhood_samples)

        predicted_class = None
        if raw_preds.ndim == 2:
            if class_to_explain is None:
                class_to_explain = int(np.argmax(raw_preds[0]))
            predicted_class = class_to_explain
            y_neighborhood = raw_preds[:, class_to_explain]
        else:
            y_neighborhood = raw_preds

        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        query_scaled = features_scaled[0:1]

        distances = pairwise_distances(features_scaled, query_scaled, metric="euclidean").flatten()

        if kernel_width is None:
            kernel_width = 0.75 * np.sqrt(d)

        weights = np.exp(-(distances ** 2) / (kernel_width ** 2))

        surrogate = Ridge(alpha=self.ridge_alpha)
        surrogate.fit(features_scaled, y_neighborhood, sample_weight=weights)

        r_squared = surrogate.score(features_scaled, y_neighborhood, sample_weight=weights)
        local_prediction = float(surrogate.predict(query_scaled)[0])

        return ExplanationResult(
            feature_names=list(feature_names),
            attributions=surrogate.coef_,
            method="pa_lime_pcap",
            predicted_class=predicted_class,
            num_samples=num_samples,
            r_squared=float(r_squared),
            intercept=float(surrogate.intercept_),
            local_prediction=local_prediction,
        )
