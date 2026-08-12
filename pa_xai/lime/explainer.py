"""Protocol-Aware LIME explainer for NIDS model auditing."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from pa_xai.lime.fuzzer import DomainConstraintFuzzer
from pa_xai.core.constraints import impossible_indices_for
from pa_xai.core.result import ExplanationResult
from pa_xai.core.schemas import DatasetSchema

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level loky workers + initializer (picklable by reference)
#
# These live in the installed ``pa_xai`` package so loky workers can always
# import them.  They must stay module-level (never nested/closures) so they are
# pickled by qualified name, not by value.
#
# The worker initializer now lives in ``pa_xai.core.parallel`` so BOTH PA-LIME
# and PA-SHAP pass the SAME function object into ``get_reusable_executor`` —
# loky compares the initializer by identity, so any divergence would shut down
# the shared singleton mid-flight (see docs/PA_LIME_LOKY_RACE_FIX_PLAN.md).
# ---------------------------------------------------------------------------

from pa_xai.core.parallel import _pa_loky_worker_init as _pa_lime_worker_init  # noqa: F401  (back-compat name)


def _gen_shard(fuzzer, X_shard, num_samples, sigma):
    """Generate constrained neighborhoods for a shard of instances.

    Runs in a loky worker; ``fuzzer`` (a ``DomainConstraintFuzzer``) is pickled
    once per shard.  Returns a list of ``(num_samples, D)`` neighborhood arrays,
    one per row in ``X_shard`` (input order preserved).
    """
    return [fuzzer.generate(X_shard[j], num_samples, sigma) for j in range(len(X_shard))]


def _fit_shard(explainer, neighborhoods, preds_list, num_samples,
               kernel_width, class_to_explain, width_basis="d"):
    """Fit surrogates for a shard of instances.

    Runs in a loky worker; ``explainer`` (a ``ProtocolAwareLIME``) is pickled
    once per shard.  ``preds_list[j]`` is the ``(num_samples, C)`` prediction
    slice for shard row ``j``.  Returns a list of ``ExplanationResult``.
    """
    return [
        explainer._fit_surrogate(
            neighborhoods[j], preds_list[j], num_samples,
            kernel_width, class_to_explain, width_basis,
        )
        for j in range(len(neighborhoods))
    ]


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
        scaler: Optional fitted MinMax scaler.  When the neighborhood is
            generated in the model's scaled space, pass the scaler so the fuzzer
            enforces protocol constraints in RAW (physical) units (inverse ->
            enforce -> re-transform) rather than on scaled values.
    """

    def __init__(
        self,
        schema: DatasetSchema,
        X_train: np.ndarray | None = None,
        tcp_label_value: int | float | None = None,
        ridge_alpha: float = 1.0,
        scaler=None,
    ) -> None:
        self.schema = schema
        self.fuzzer = DomainConstraintFuzzer(
            schema, X_train=X_train, tcp_label_value=tcp_label_value, scaler=scaler,
        )
        self.ridge_alpha = ridge_alpha

    def _impossible_indices(self, neighborhood: np.ndarray) -> np.ndarray:
        """Protocol-impossible feature indices for the explained instance.

        Row 0 of ``neighborhood`` is the enforced original instance
        (``fuzzer.generate`` pins row 0 to the input, then enforces).  We resolve
        its RAW-unit protocol via the fuzzer's stored scaler params and encoding,
        then delegate to the shared ``impossible_indices_for`` helper — the SAME
        authority the enforcer used to zero those columns, so the returned set
        matches the enforced-constant coordinates of the instance's protocol group
        exactly.

        Returns an empty array when there is no protocol column (e.g. CIC-IIoT-2025
        or NSL-KDD's one-hot-dropped protocol) or the flow is TCP — the fast path.
        """
        s = self.schema
        if s.protocol_index is None:
            return np.empty(0, dtype=np.intp)

        fz = self.fuzzer
        raw_row = neighborhood[0]
        # Neighborhoods are generated in the scaler's (model) space when a scaler
        # is set; round-trip row 0 to RAW units before resolving/comparing the
        # protocol, mirroring the fuzzer's own enforce() round-trip.
        if fz.scaler is not None:
            raw_row = raw_row.astype(np.float64) * fz._data_range + fz._data_min

        encoding, tcp_val, udp_val, icmp_val = fz._resolve_encoding(raw_row)
        raw_proto = float(raw_row[s.protocol_index])
        return impossible_indices_for(
            s, raw_proto, encoding, tcp_val, udp_val, icmp_val,
        )

    def _generate_neighborhood(
        self, x_row: np.ndarray, num_samples: int, sigma, neighborhood: str,
    ) -> np.ndarray:
        """Generate a neighborhood for the requested PA-LIME v2 arm.

        ``"fuzzer"`` (default) is the deployed resampling cloud
        (``fuzzer.generate``); ``"projection"`` is the projection-only cloud
        (``fuzzer.generate_projection``) which pins the protocol/discrete columns
        and only projects continuous perturbations back onto the flow's
        protocol-valid manifold. Setting ``neighborhood_mode`` on the fuzzer also
        makes the selection survive loky pickling (workers call
        ``fuzzer.generate``, which dispatches on the attribute).
        """
        self.fuzzer.neighborhood_mode = neighborhood
        return self.fuzzer.generate(x_row, num_samples, sigma)

    def explain_instance(
        self,
        x_row: np.ndarray,
        predict_fn,
        num_samples: int = 5000,
        sigma: float | np.ndarray = 0.1,
        kernel_width: float | None = None,
        class_to_explain: int | None = None,
        width_basis: str = "d",
        neighborhood: str = "fuzzer",
    ) -> ExplanationResult:
        """Generate a local explanation for a single instance.

        Args:
            x_row: 1D array of shape (D,).
            predict_fn: Callable (N, D) -> (N,) or (N, C).
            num_samples: Number of neighborhood samples.
            sigma: Perturbation scale. Scalar or per-feature array.
            kernel_width: Exponential kernel width. When None, derived from
                ``width_basis`` (see below). An explicit value always wins.
            class_to_explain: For multi-class, which column to explain.
            width_basis: Basis for the default kernel width when
                ``kernel_width is None``. ``"d"`` (default, deployed) uses
                ``0.75*sqrt(D)``; ``"d_eff"`` uses ``0.75*sqrt(D - |I_P|)`` where
                ``|I_P|`` is the number of protocol-impossible (pinned) columns
                for this flow (PA-LIME v2 §3.4). Ignored when ``kernel_width`` is
                given explicitly.
            neighborhood: ``"fuzzer"`` (default, deployed — resampling cloud) or
                ``"projection"`` (project-onto-manifold cloud, protocol/discrete
                columns pinned). Selects arms of the PA-LIME v2 2x2.

        Returns:
            ExplanationResult with attributions, fidelity, feature names.
        """
        # 1. Generate constrained neighborhood
        nb = self._generate_neighborhood(x_row, num_samples, sigma, neighborhood)

        # 2. Get black-box predictions
        raw_preds = predict_fn(nb)

        # 3-4. Fit the weighted local surrogate.
        return self._fit_surrogate(
            nb, raw_preds, num_samples, kernel_width, class_to_explain,
            width_basis,
        )

    def _fit_surrogate(
        self,
        neighborhood: np.ndarray,
        raw_preds: np.ndarray,
        num_samples: int,
        kernel_width: float | None,
        class_to_explain: int | None,
        width_basis: str = "d",
    ) -> ExplanationResult:
        """Fit the weighted Ridge surrogate on a neighborhood + its predictions.

        Shared by explain_instance (per-sample predict) and explain_batch
        (one batched predict split across instances).

        ``width_basis`` selects the default kernel width when ``kernel_width`` is
        None: ``"d"`` -> ``0.75*sqrt(D)`` (deployed); ``"d_eff"`` ->
        ``0.75*sqrt(D - |I_P|)``, the effective-dimension kernel of PA-LIME v2
        (§3.4). An explicit ``kernel_width`` always wins.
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

        # Protocol-impossible (pinned) columns for this flow.  Computed once here
        # so it serves BOTH the effective-dimension kernel width (below) and the
        # valid-subspace fit (further down).  It is a pure function of the
        # neighborhood, so hoisting it above the kernel-width block leaves the
        # deployed ``width_basis="d"`` path bit-identical.
        imp_idx = self._impossible_indices(neighborhood)

        if kernel_width is None:
            if width_basis == "d_eff":
                # PA-LIME v2 (§3.4): calibrate to the number of protocol-valid /
                # non-pinned dimensions d_eff = d - |I_P| (guard d_eff >= 1).
                d_eff = d - int(imp_idx.size)
                if d_eff < 1:
                    d_eff = 1
                kernel_width = 0.75 * np.sqrt(d_eff)
            else:
                kernel_width = 0.75 * np.sqrt(d)

        weights = np.exp(-(distances ** 2) / (2 * kernel_width ** 2))

        # Protocol-valid-subspace surrogate.  The fuzzer resamples the protocol
        # column, so the mixed-protocol neighborhood contains (e.g.) TCP rows with
        # varying flags even when the explained flow is UDP.  Fitting the Ridge on
        # the full matrix lets those flag columns correlate with the output and
        # earn nonzero coefficients — the 7-17% residual on protocol-impossible
        # features.  Dropping the impossible columns BEFORE the fit removes their
        # degrees of freedom entirely; scattering zeros back gives a STRUCTURAL
        # exact 0 on those coordinates (not post-hoc masking of a full fit).  The
        # protocol column itself stays in the design matrix, so LIME's ability to
        # attribute to protocol changes is preserved.  ``imp_idx`` was computed
        # above (shared with the effective-dimension kernel width).
        surrogate = Ridge(alpha=self.ridge_alpha)

        if imp_idx.size == 0:
            # Fast path (TCP flows, IIoT, no-protocol schemas): byte-identical to
            # the original full-matrix fit.
            surrogate.fit(neighborhood, y_neighborhood, sample_weight=weights)
            r_squared = surrogate.score(
                neighborhood, y_neighborhood, sample_weight=weights
            )
            local_prediction = float(surrogate.predict(query)[0])
            attributions = surrogate.coef_
        else:
            keep = np.setdiff1d(np.arange(d), imp_idx)
            nb_keep = neighborhood[:, keep]
            surrogate.fit(nb_keep, y_neighborhood, sample_weight=weights)
            r_squared = surrogate.score(
                nb_keep, y_neighborhood, sample_weight=weights
            )
            local_prediction = float(surrogate.predict(query[:, keep])[0])
            attributions = np.zeros(d, dtype=surrogate.coef_.dtype)
            attributions[keep] = surrogate.coef_

        return ExplanationResult(
            feature_names=list(self.schema.feature_names),
            attributions=attributions,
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
        width_basis: str = "d",
        neighborhood: str = "fuzzer",
    ) -> list[ExplanationResult]:
        """Explain K instances with a SINGLE batched predict_fn call.

        ``width_basis`` (``"d"``/``"d_eff"``) and ``neighborhood``
        (``"fuzzer"``/``"projection"``) select the PA-LIME v2 2x2 arm; see
        ``explain_instance``. Defaults reproduce deployed PA-LIME (arm A).

        Per-instance PA-LIME is dominated by ``predict_fn`` on the
        ``num_samples``-row neighborhood; issued one instance at a time it pays
        the model-invocation overhead (GPU launch + host<->device transfer for
        NNs, or joblib/predict dispatch for trees) K times.  This method
        generates every instance's constrained neighborhood, concatenates them
        into one ``(K * num_samples, D)`` matrix, and predicts once (chunked to
        bound memory), then fits the K local surrogates independently.

        Neighborhood generation and surrogate fitting are CPU-bound Python hot
        loops (per-protocol masking + Ridge fit), so they run across ``n_jobs``
        loky WORKER PROCESSES (true parallelism — the GIL would otherwise
        collapse threads to ~1 effective core).  The single batched predict runs
        in THIS process (``predict_fn`` is never pickled, so a GPU-backed model
        stays on-device).  On a pickling/worker failure it falls back to the
        threading path.  Returns one ExplanationResult per input row, in input
        order.
        """
        X_rows = np.asarray(X_rows)
        k = len(X_rows)

        # Select the neighborhood arm on the fuzzer; both the loky (pickled) and
        # in-process paths dispatch on this attribute inside fuzzer.generate.
        self.fuzzer.neighborhood_mode = neighborhood

        def _gen(i):
            return self.fuzzer.generate(X_rows[i], num_samples, sigma)

        def _fit(i, neigh, raw_all):
            raw = raw_all[i * num_samples:(i + 1) * num_samples]
            return self._fit_surrogate(
                neigh, raw, num_samples, kernel_width, class_to_explain,
                width_basis,
            )

        if n_jobs and n_jobs > 1 and k > 1:
            import pickle
            from joblib.externals.loky.process_executor import (
                BrokenProcessPool,
                TerminatedWorkerError,
            )
            try:
                return self._explain_batch_loky(
                    X_rows, predict_fn, num_samples, sigma, kernel_width,
                    class_to_explain, predict_batch_size, n_jobs, width_basis,
                )
            except (pickle.PicklingError, BrokenProcessPool,
                    TerminatedWorkerError, ImportError, TypeError) as exc:
                logger.warning(
                    "PA-LIME loky path failed (%s: %s); falling back to threading.",
                    type(exc).__name__, exc,
                )
                # fall through to the threading path below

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

    def _explain_batch_loky(
        self,
        X_rows: np.ndarray,
        predict_fn,
        num_samples: int,
        sigma,
        kernel_width: float | None,
        class_to_explain: int | None,
        predict_batch_size: int | None,
        n_jobs: int,
        width_basis: str = "d",
    ) -> list[ExplanationResult]:
        """Two-phase batched PA-LIME on loky worker processes.

        Phase 1 (parallel): shard the K instances across workers, each generating
        its shard's constrained neighborhoods (fuzzer pickled once per shard).
        Phase 2 (parent): a SINGLE chunked ``predict_fn`` call over the stacked
        neighborhoods — never pickled, so a GPU model stays on-device.
        Phase 3 (parallel): shard surrogate fits back across workers.

        The executor is the process-wide shared pool from
        ``pa_xai.core.parallel``; ``n_jobs`` only controls shard count.
        """
        from pa_xai.core.parallel import get_pa_executor

        k = len(X_rows)
        n_shards = min(n_jobs, k)   # shard granularity only; pool width is fixed
        ex = get_pa_executor()      # shared, never-reconfigured process-wide pool

        shards = [s for s in np.array_split(np.arange(k), n_shards) if len(s)]

        # Phase 1: parallel neighborhood generation (CPU-bound -> processes).
        gen_futs = [
            ex.submit(_gen_shard, self.fuzzer, X_rows[s], num_samples, sigma)
            for s in shards
        ]
        shard_neigh = [f.result() for f in gen_futs]           # list per shard
        neighborhoods = [nb for shard in shard_neigh for nb in shard]  # input order

        # Phase 2: SINGLE batched predict in the PARENT (predict_fn never pickled).
        stacked = np.concatenate(neighborhoods, axis=0)
        raw_all = _predict_chunked(predict_fn, stacked, predict_batch_size)

        # Phase 3: parallel surrogate fits (CPU-bound -> processes).  Slice the
        # per-instance prediction views in the PARENT so workers never receive the
        # full (K*num_samples, C) array.
        fit_futs = []
        for s, shard_nb in zip(shards, shard_neigh):
            preds_list = [
                raw_all[i * num_samples:(i + 1) * num_samples] for i in s
            ]
            fit_futs.append(ex.submit(
                _fit_shard, self, shard_nb, preds_list,
                num_samples, kernel_width, class_to_explain, width_basis,
            ))
        return [r for f in fit_futs for r in f.result()]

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
