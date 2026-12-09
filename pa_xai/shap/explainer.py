"""Protocol-Aware SHAP explainer for NIDS (multi-backend)."""

from __future__ import annotations

import copy
import json
import logging
import pickle
import warnings

import numpy as np
from joblib.externals.loky.process_executor import (
    BrokenProcessPool,
    TerminatedWorkerError,
)
import torch
import torch.nn as nn

from pa_xai.core.constraints import ConstraintEnforcer, impossible_indices_for
from pa_xai.core.result import ExplanationResult
from pa_xai.core.schemas import (
    DatasetSchema,
    TCP_PROTOCOL_INT,
    UDP_PROTOCOL_INT,
    ICMP_PROTOCOL_INT,
    detect_protocol_encoding,
)

logger = logging.getLogger(__name__)


def _pa_shap_tree_shard(model, background, X_shard):
    """loky worker: rebuild a TreeExplainer locally and explain a shard of rows.

    The guarantee (exact-0 on protocol-impossible features) lives entirely in
    ``background`` (per-protocol enforced, built in the parent) and in the
    already-projected ``X_shard`` — the worker only runs the DETERMINISTIC
    interventional SHAP computation, so the sharded result is bit-identical to
    the serial path.  The TreeExplainer wraps C/C++ state and is NOT pickled;
    it is rebuilt here (construction is milliseconds).  ``.values`` is returned
    (a plain ndarray/list) so nothing shap-specific crosses back.
    """
    import shap
    # A fresh worker has NOT applied the parent's SHAP-XGB base_score patch;
    # re-apply it (idempotent) or TreeExplainer fails on XGBoost's vector
    # base_score string ("could not convert string to float: '[...]'").
    if hasattr(model, "get_booster"):
        ProtocolAwareSHAP._patch_shap_xgb_loader()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        explainer = shap.TreeExplainer(
            model, data=background, feature_perturbation="interventional",
        )
        sv = explainer.shap_values(X_shard, check_additivity=False)
    if hasattr(sv, "values"):
        sv = sv.values
    return sv


def _subsample_background(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_background: int,
    benign_label: int = 0,
) -> np.ndarray:
    """Subsample benign training data for SHAP background.

    Filters to benign samples so SHAP values answer "what makes this
    flow different from normal traffic?"  The subsample spans all
    protocols at sampling time; PA-ness is applied downstream, where the
    master background is PROJECTED per-protocol at explanation time (each
    protocol-impossible feature is held at its protocol-mandated value),
    so a mismatched flow gets exactly zero attribution on those features.
    Explanations are therefore conditional on the flow's protocol.
    """
    candidates = X_train[y_train == benign_label]
    if len(candidates) == 0:
        raise ValueError("No benign samples found in training data.")
    if len(candidates) <= n_background:
        return candidates.copy()
    rng = np.random.RandomState(42)
    idx = rng.choice(len(candidates), size=n_background, replace=False)
    return candidates[idx]


def _summarize_background_medoids(
    background: np.ndarray,
    k: int | None,
    seed: int = 42,
) -> np.ndarray:
    """Reduce a background set to ``k`` protocol-valid medoids.

    Interventional SHAP cost scales linearly with the number of background
    rows, so a smaller background is proportionally faster.  We summarise via
    *medoids* — the real benign sample nearest to each KMeans centroid —
    rather than the centroids themselves: averaging benign rows would fabricate
    physically invalid states (e.g. fractional TCP flags), the exact artefact
    PA-XAI exists to avoid.  Every returned row is therefore a real,
    constraint-valid benign packet, and the background stays "protocol-aware".
    """
    if k is None or k >= len(background):
        return background
    from sklearn.cluster import KMeans
    from scipy.spatial.distance import cdist

    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    km.fit(background)
    # Snap each centroid to its nearest real benign sample (medoid).
    medoid_idx = np.unique(np.argmin(cdist(km.cluster_centers_, background), axis=1))
    return background[medoid_idx].copy()


def _has_rnn_modules(model: nn.Module) -> bool:
    return any(isinstance(m, (nn.LSTM, nn.GRU, nn.RNN)) for m in model.modules())


def _extract_class_attributions(shap_values, target: int, n_features: int) -> np.ndarray:
    # Handle shap.Explanation objects (newer SHAP API)
    if hasattr(shap_values, 'values'):
        shap_values = shap_values.values

    if isinstance(shap_values, list):
        return np.asarray(shap_values[target]).flatten()[:n_features]
    elif isinstance(shap_values, np.ndarray):
        if shap_values.ndim == 3:
            return shap_values[0, :, target]
        elif shap_values.ndim == 2:
            return shap_values.flatten()[:n_features]
        else:
            return shap_values.flatten()[:n_features]
    else:
        return np.asarray(shap_values).flatten()[:n_features]


class _ConstrainedKernelExplainer:
    def __init__(self, predict_fn, background, schema, enforcer,
                 protocol_value, protocol_encoding, tcp_label_value):
        import shap
        self._schema = schema
        self._enforcer = enforcer
        self._protocol_value = protocol_value
        self._protocol_encoding = protocol_encoding
        self._tcp_label_value = tcp_label_value

        original_predict = predict_fn
        def constrained_predict(X):
            X_clamped = X.copy()
            if len(X_clamped.shape) == 1:
                X_clamped = X_clamped.reshape(1, -1)
            self._enforcer.enforce(
                X_clamped, self._protocol_value,
                self._protocol_encoding, self._tcp_label_value,
            )
            return original_predict(X_clamped)

        self._explainer = shap.KernelExplainer(constrained_predict, background)

    def shap_values(self, X, **kwargs):
        return self._explainer.shap_values(X, **kwargs)

    @property
    def expected_value(self):
        return self._explainer.expected_value


class ProtocolAwareSHAP:
    """SHAP explainer for NIDS (multi-backend: kernel, deep, tree).

    Background is a benign-only subsample of the training data across all
    protocols (so SHAP answers "what makes this flow different from normal
    traffic?").  For the guarantee, the master background is PROJECTED
    per-protocol at explanation time: every protocol-impossible feature (e.g.
    a TCP-only handshake feature on a UDP flow) is held at its protocol-
    mandated value in BOTH the enforced per-protocol background and the
    explained instance.  In interventional TreeSHAP / DeepSHAP / expected
    gradients a feature equal across instance and every reference receives
    exactly zero attribution, so protocol-impossible features get 0 mass at
    native backend speed (no KernelSHAP fallback, no per-sample deepcopy).

    Consequence: explanations become conditional on the flow's protocol (the
    protocol column is constant within a protocol group), matching the
    protocol-matched IG/DeepLIFT baselines.  Datasets without a protocol
    column (CIC-IIoT-2025, key ``None``) keep the original single-background
    behaviour bit-for-bit.
    """

    def __init__(
        self,
        schema: DatasetSchema,
        model,
        X_train: np.ndarray,
        y_train: np.ndarray,
        benign_label: int = 0,
        backend: str = "kernel",
        n_background: int = 100,
        tcp_label_value: int = TCP_PROTOCOL_INT,
        udp_label_value: int = UDP_PROTOCOL_INT,
        icmp_label_value: int = ICMP_PROTOCOL_INT,
        scaler=None,
        background_summary_k: int | None = None,
    ) -> None:
        if backend not in ("kernel", "deep", "tree"):
            raise ValueError(f"backend must be 'kernel', 'deep', or 'tree', got {backend!r}")
        self.schema = schema
        self.model = model
        self.backend = backend
        self.tcp_label_value = tcp_label_value
        self.udp_label_value = udp_label_value
        self.icmp_label_value = icmp_label_value
        self.enforcer = ConstraintEnforcer(schema)

        # Optional MinMax scaler.  When set, the (model-space) background is
        # round-tripped to RAW units for protocol enforcement, then re-scaled —
        # identical bookkeeping to DomainConstraintFuzzer.__init__ (fuzzer.py).
        self.scaler = scaler
        if scaler is not None:
            self._data_min = scaler.data_min_.astype(np.float64)
            data_range = (scaler.data_max_ - scaler.data_min_).astype(np.float64)
            self._data_range = data_range
            safe = data_range.copy()
            safe[safe < 1e-12] = 1.0
            self._data_range_safe = safe

        self._background = _subsample_background(X_train, y_train, n_background, benign_label)
        # Summarise to k protocol-valid medoids: interventional SHAP cost is
        # linear in background rows, so this is a direct latency lever.
        self._background = _summarize_background_medoids(self._background, background_summary_k)

        # Per-protocol caches — everything keyed by the flow's RAW protocol value
        # (int) or ``None`` when the schema has no protocol column.  All setup is
        # O(#protocols): built once on first use, reused across every sample.
        self._enforced_backgrounds: dict = {}   # key -> scaled enforced background
        self._tree_explainers: dict = {}        # key -> shap.TreeExplainer
        self._deep_explainers: dict = {}        # key -> (Deep/Gradient explainer, bg tensor)
        self._mandated_scaled: dict = {}         # key -> (imp_idx ndarray, scaled mandated vals)
        self._encoding_cache: str | None = None
        # The single deep model clone (deepcopy paid once, not per protocol/sample).
        self._deep_base_model: object | None = None
        self._deep_use_gradient: bool = False
        self._kernel_explainers: dict = {}
        # Patch SHAP's XGBTreeModelLoader to handle vector base_score
        if backend == "tree" and hasattr(model, 'get_booster'):
            self._patch_shap_xgb_loader()

    @staticmethod
    def _patch_shap_xgb_loader():
        """Monkey-patch SHAP's XGBTreeModelLoader to handle vector base_score.

        XGBoost 2.x+ stores base_score as a per-class vector string.
        SHAP's TreeExplainer reads UBJ and calls float(base_score), which
        fails.  We patch the loader to normalise the vector to a scalar.
        """
        import io as _io
        import logging
        import scipy.special
        from shap.explainers._tree import (
            XGBTreeModelLoader,
            _check_xgboost_version,
            decode_ubjson_buffer,
        )

        if getattr(XGBTreeModelLoader, '_base_score_patched', False):
            return

        log = logging.getLogger(__name__)

        def _patched_init(self, xgb_model):
            import xgboost as xgb

            _check_xgboost_version(xgb.__version__)
            model = xgb_model

            raw = xgb_model.save_raw(raw_format="ubj")
            with _io.BytesIO(raw) as fd:
                jmodel = decode_ubjson_buffer(fd)

            learner = jmodel["learner"]
            learner_model_param = learner["learner_model_param"]
            objective = learner["objective"]

            # --- FIX: normalise vector base_score to scalar ---
            bs = learner_model_param.get("base_score", "0.5")
            if isinstance(bs, str) and bs.startswith("["):
                scalar = bs.strip("[]").split(",")[0].strip()
                learner_model_param["base_score"] = scalar
                log.debug("Patched SHAP XGB base_score '%s' → '%s'", bs, scalar)
            # --- END FIX ---

            booster = learner["gradient_booster"]
            n_classes = max(int(learner_model_param["num_class"]), 1)
            n_targets = max(int(learner_model_param["num_target"]), 1)
            n_targets = max(n_targets, n_classes)

            if "gbtree" in booster and "model" not in booster:
                booster = booster["gbtree"]
            if booster["model"].get("iteration_indptr", None) is not None:
                iteration_indptr = np.asarray(booster["model"]["iteration_indptr"], dtype=np.int32)
                diff = np.diff(iteration_indptr)
            else:
                n_parallel_trees = int(booster["model"]["gbtree_model_param"]["num_parallel_tree"])
                diff = np.repeat(n_targets * n_parallel_trees, model.num_boosted_rounds())
            if np.any(diff != diff[0]):
                raise ValueError("vector-leaf is not yet supported.:", diff)

            self.n_trees_per_iter = int(diff[0])
            self.n_targets = n_targets
            self.base_score = float(learner_model_param["base_score"])
            assert self.n_trees_per_iter > 0

            self.name_obj = objective["name"]
            self.name_gbm = booster["name"]
            base_score = float(learner_model_param["base_score"])
            if self.name_obj in ("binary:logistic", "reg:logistic"):
                self.base_score = scipy.special.logit(base_score)
            elif self.name_obj in (
                "reg:gamma", "reg:tweedie", "count:poisson",
                "survival:cox", "survival:aft",
            ):
                self.base_score = np.log(self.base_score)
            else:
                self.base_score = base_score

            self.num_feature = int(learner_model_param["num_feature"])
            self.num_class = int(learner_model_param["num_class"])

            trees = booster["model"]["trees"]
            self.num_trees = len(trees)

            self.node_parents = []
            self.node_cleft = []
            self.node_cright = []
            self.node_sindex = []
            self.children_default = []
            self.sum_hess = []
            self.values = []
            self.thresholds = []
            self.threshold_types = []
            self.features = []
            self.split_types = []
            self.categories = []

            feature_types = model.feature_types
            if feature_types is not None:
                cat_feature_indices = np.where(np.asarray(feature_types) == "c")[0]
                self.cat_feature_indices = cat_feature_indices if len(cat_feature_indices) > 0 else None
            else:
                self.cat_feature_indices = None

            def to_integers(data):
                assert isinstance(data, list)
                return np.asanyarray(data, dtype=np.uint8)

            for i in range(self.num_trees):
                tree = trees[i]
                self.node_parents.append(np.asarray(tree["parents"]))
                self.node_cleft.append(np.asarray(tree["left_children"], dtype=np.int32))
                self.node_cright.append(np.asarray(tree["right_children"], dtype=np.int32))
                self.node_sindex.append(np.asarray(tree["split_indices"], dtype=np.uint32))

                base_weight = np.asarray(tree["base_weights"], dtype=np.float32)
                if base_weight.size != self.node_cleft[-1].size:
                    raise ValueError("vector-leaf is not yet supported.")

                default_left = to_integers(tree["default_left"])
                default_child = np.where(default_left == 1, self.node_cleft[-1], self.node_cright[-1]).astype(np.int64)
                self.children_default.append(default_child)
                self.sum_hess.append(np.asarray(tree["sum_hessian"], dtype=np.float64))

                is_leaf = self.node_cleft[-1] == -1
                split_cond = np.asarray(tree["split_conditions"], dtype=np.float32)
                leaf_weight = np.where(is_leaf, split_cond, 0.0)
                thresholds = np.where(is_leaf, 0.0, split_cond)
                thresholds = np.where(is_leaf, 0.0, np.nextafter(thresholds, -np.float32(np.inf)))
                threshold_types = np.zeros_like(thresholds, dtype=np.int32)

                self.values.append(leaf_weight.reshape(leaf_weight.size, 1))
                self.thresholds.append(thresholds)
                self.threshold_types.append(threshold_types)

                split_idx = np.asarray(tree["split_indices"], dtype=np.int64)
                self.features.append(split_idx)

                split_types = to_integers(tree["split_type"])
                self.split_types.append(split_types)
                cat_segments = tree["categories_segments"]
                cat_sizes = tree["categories_sizes"]
                cat_nodes = tree["categories_nodes"]
                assert len(cat_segments) == len(cat_sizes) == len(cat_nodes)
                cats = tree["categories"]

                tree_categories = self.parse_categories(cat_nodes, cat_segments, cat_sizes, cats, self.node_cleft[-1])
                self.categories.append(tree_categories)

        XGBTreeModelLoader._base_score_patched = True
        XGBTreeModelLoader.__init__ = _patched_init

    def _resolve_protocol_params(self, x_row):
        encoding = self.schema.protocol_encoding
        protocol_value = None
        tcp_val = self.tcp_label_value
        if self.schema.protocol_index is not None:
            pidx = self.schema.protocol_index
            # Convert the SCALED protocol value to RAW units before
            # detecting/comparing — reading the scaled value directly was a
            # latent bug for the kernel/single-instance paths in the scaled
            # pipeline (a scaled protocol of e.g. 6/max never equals 6).
            raw_row = x_row
            if self.scaler is not None:
                raw_row = x_row.astype(np.float64) * self._data_range + self._data_min
            protocol_value = raw_row[pidx]
            if encoding == "auto":
                encoding = detect_protocol_encoding(
                    raw_row, self.schema.protocol_feature, self.schema.feature_names
                )
        return protocol_value, encoding, tcp_val

    # ------------------------------------------------------------------
    # Per-protocol enforcement helpers (the guarantee)
    # ------------------------------------------------------------------

    def _encoding(self) -> str:
        """Resolve the protocol encoding once (detect on a raw background row)."""
        if self._encoding_cache is not None:
            return self._encoding_cache
        enc = self.schema.protocol_encoding
        if enc == "auto" and self.schema.protocol_index is not None:
            row = self._background[0]
            if self.scaler is not None:
                row = row.astype(np.float64) * self._data_range + self._data_min
            enc = detect_protocol_encoding(
                row, self.schema.protocol_feature, self.schema.feature_names,
            )
        self._encoding_cache = enc
        return enc

    def _raw_protocol(self, X: np.ndarray) -> np.ndarray:
        """RAW-unit protocol column (rounded int) for every row of ``X``."""
        pidx = self.schema.protocol_index
        col = X[:, pidx]
        if self.scaler is not None:
            col = col.astype(np.float64) * self._data_range[pidx] + self._data_min[pidx]
        return np.round(col).astype(np.int64)

    def _instance_key(self, x_row: np.ndarray):
        """Per-protocol cache key for a single instance (``None`` if no protocol)."""
        if self.schema.protocol_index is None:
            return None
        return int(self._raw_protocol(x_row.reshape(1, -1))[0])

    def _mandated_for(self, key):
        """Cached ``(impossible_indices, scaled mandated values)`` for a protocol.

        The mandated RAW value on every protocol-impossible feature is 0 (enforce
        steps 8-10b), so its scaled representation uses the SAME MinMax formula as
        the enforced background — instance and background then match bit-exactly on
        those coordinates and the ``(x_i - r_i)`` factor is a hard 0.
        """
        cached = self._mandated_scaled.get(key)
        if cached is not None:
            return cached
        if key is None or self.schema.protocol_index is None:
            res = (np.empty(0, dtype=np.intp), None)
        else:
            imp_idx = impossible_indices_for(
                self.schema, float(key), self._encoding(),
                self.tcp_label_value, self.udp_label_value, self.icmp_label_value,
            )
            if len(imp_idx) == 0:
                mandated = np.empty(0, dtype=self._background.dtype)
            elif self.scaler is not None:
                mandated = (
                    (0.0 - self._data_min[imp_idx]) / self._data_range_safe[imp_idx]
                ).astype(self._background.dtype)
            else:
                mandated = np.zeros(len(imp_idx), dtype=self._background.dtype)
            res = (imp_idx, mandated)
        self._mandated_scaled[key] = res
        return res

    def used_backgrounds(self) -> np.ndarray | None:
        """The per-protocol enforced backgrounds consumed so far, in model space.

        Exposed because a harness scoring reference validity must see the rows
        the estimator actually integrated against, not a re-derivation of them.
        Returns None before any explanation has been produced.
        """
        if not self._enforced_backgrounds:
            return None
        return np.vstack(list(self._enforced_backgrounds.values()))

    def _enforced_background(self, key) -> np.ndarray:
        """Build-once, cached per-protocol enforced background (the crux).

        A UDP flow's background is projected into the UDP-valid region: TCP-only
        features (etc.) are held at their protocol-mandated value.  One vectorised
        ``enforce`` pass over the (<=~100)xD medoid background per protocol, cached.
        Key ``None`` (no protocol column) returns the master background unchanged —
        preserving the pre-change single-background behaviour bit-for-bit.
        """
        cached = self._enforced_backgrounds.get(key)
        if cached is not None:
            return cached
        if key is None:
            self._enforced_backgrounds[key] = self._background
            self._mandated_for(key)
            return self._background

        bg = self._background.copy()
        if self.scaler is not None:
            raw = bg.astype(np.float64) * self._data_range + self._data_min
        else:
            raw = bg.astype(np.float64)
        # Full enforce: project every medoid into the instance-protocol region so
        # each background row is a VALID member of that region (flags zeroed AND
        # derived rates recomputed coherently).  Idempotent + vectorised -> one
        # O(n_background x D) pass, done once and cached.
        self.enforcer.enforce(
            raw, protocol_value=float(key), protocol_encoding=self._encoding(),
            tcp_label_value=self.tcp_label_value,
            udp_label_value=self.udp_label_value,
            icmp_label_value=self.icmp_label_value,
        )
        if self.scaler is not None:
            scaled = (raw - self._data_min) / self._data_range_safe
        else:
            scaled = raw
        enforced = scaled.astype(self._background.dtype)
        # Pin the impossible coordinates to the mandated scaled value so the
        # background matches the projected instance BIT-exactly there (airtight
        # regardless of any downstream enforce step touching those columns).
        imp_idx, mandated = self._mandated_for(key)
        if len(imp_idx):
            enforced[:, imp_idx] = mandated
        self._enforced_backgrounds[key] = enforced
        return enforced

    def _project_instances(self, X: np.ndarray, key) -> np.ndarray:
        """TARGETED instance projection: zero ONLY the protocol-impossible indices.

        NOT a full ``enforce`` — full repair (rounding/clamping/cross-feature
        recompute) could alter legitimate attack features and flip predictions,
        corrupting the explanation target.  The guarantee only needs equality on
        the impossible indices, and real non-TCP flows already carry the mandated
        values there, so this is a numerical no-op on real evaluation data
        (asserted by verify_pa_100.py) and a defensive guarantee otherwise.
        """
        imp_idx, mandated = self._mandated_for(key)
        if len(imp_idx) == 0:
            return X
        X = X.copy()
        X[:, imp_idx] = mandated
        return X

    @staticmethod
    def _extract_batch(shap_values, preds: np.ndarray, n: int) -> np.ndarray:
        """Vectorised per-sample predicted-class extraction (list / 3-D handling)."""
        if hasattr(shap_values, "values"):
            shap_values = shap_values.values
        if isinstance(shap_values, list):
            stacked = np.stack(shap_values, axis=0)  # (classes, N, D)
            return stacked[preds, np.arange(n)]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            return shap_values[np.arange(n), :, preds]
        else:
            return np.asarray(shap_values)

    def _predict_classes_tree(self, X: np.ndarray) -> np.ndarray:
        """Single class-prediction pass for the tree backend (cupy/DMatrix aware)."""
        if hasattr(self.model, "get_booster"):
            import xgboost as xgb
            try:
                import cupy as cp
                dm = xgb.DMatrix(cp.asarray(X))
            except (ImportError, RuntimeError):
                # no GPU (CPU compute node) or cupy CUDA init failure — CPU path
                dm = xgb.DMatrix(X)
            raw = self.model.get_booster().predict(dm)
            if raw.ndim == 1:
                return (raw > 0.5).astype(np.intp)
            return np.argmax(raw, axis=1).astype(np.intp)
        return self.model.predict(X)

    def _predict_target(self, x_row):
        if self.backend == "tree":
            X = x_row.reshape(1, -1)
            if hasattr(self.model, 'get_booster'):
                try:
                    import cupy as cp
                    X = cp.asarray(X)
                except (ImportError, RuntimeError):
                    pass  # no GPU (e.g. CPU compute node) — predict on CPU array
            return int(self.model.predict(X)[0])
        elif self.backend == "kernel":
            preds = self.model(x_row.reshape(1, -1))
            return int(np.argmax(preds[0]))
        else:
            with torch.no_grad():
                t = torch.tensor(x_row, dtype=torch.float32).unsqueeze(0)
                device = next(self.model.parameters()).device
                logits = self.model(t.to(device))
                return int(torch.argmax(logits, dim=1).item())

    def _explain_kernel(self, x_row, target, nsamples):
        protocol_value, encoding, tcp_val = self._resolve_protocol_params(x_row)
        # KernelExplainer.__init__ forward-passes the whole background to compute
        # fnull; only the protocol params vary per sample, so cache one explainer
        # per distinct (protocol, encoding) pair instead of rebuilding each call.
        key = (
            float(protocol_value) if protocol_value is not None else None,
            encoding,
            tcp_val,
        )
        explainer = self._kernel_explainers.get(key)
        if explainer is None:
            explainer = _ConstrainedKernelExplainer(
                self.model, self._background, self.schema, self.enforcer,
                protocol_value, encoding, tcp_val,
            )
            self._kernel_explainers[key] = explainer
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            shap_values = explainer.shap_values(x_row.reshape(1, -1), nsamples=nsamples)
        n_features = len(x_row)
        attributions = _extract_class_attributions(shap_values, target, n_features)
        ev = explainer.expected_value
        expected_value = float(ev[target]) if isinstance(ev, (list, np.ndarray)) else float(ev)
        return attributions, expected_value

    def _get_deep_model(self):
        """Build (once) and cache the single deep model clone + RNN detection.

        The ``copy.deepcopy(model)`` is paid exactly once per explainer lifetime
        (it keeps SHAP's forward hooks off the caller's model, which concurrent
        IG/DeepLIFT threads may use).  Shared by every per-protocol explainer.
        """
        if self._deep_base_model is not None:
            return self._deep_base_model, self._deep_use_gradient
        device = next(self.model.parameters()).device
        model_clone = copy.deepcopy(self.model).to(device)
        base_model = (
            model_clone.module
            if isinstance(model_clone, torch.nn.DataParallel)
            else model_clone
        )
        base_model.eval()
        self._deep_base_model = base_model
        self._deep_use_gradient = _has_rnn_modules(base_model)
        return base_model, self._deep_use_gradient

    def _get_deep_explainer(self, key):
        """Get/build the per-protocol Deep/Gradient explainer (+ its bg tensor).

        Init cost per protocol = one forward pass of the (<=~100)-row enforced
        background — O(#protocols) total, no per-sample cost.
        """
        cached = self._deep_explainers.get(key)
        if cached is not None:
            return cached
        import shap

        base_model, use_gradient = self._get_deep_model()
        device = next(base_model.parameters()).device
        bg_tensor = torch.tensor(
            self._enforced_background(key), dtype=torch.float32,
        ).to(device)
        # Disable cuDNN for RNN models — fused kernels don't support backward in eval mode
        prev_cudnn = torch.backends.cudnn.enabled
        if use_gradient:
            torch.backends.cudnn.enabled = False
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                if use_gradient:
                    explainer = shap.GradientExplainer(base_model, bg_tensor)
                else:
                    explainer = shap.DeepExplainer(base_model, bg_tensor)
        finally:
            if use_gradient:
                torch.backends.cudnn.enabled = prev_cudnn

        self._deep_explainers[key] = (explainer, bg_tensor)
        return explainer, bg_tensor

    def _explain_deep(self, x_row, target):
        base_model, use_gradient = self._get_deep_model()
        device = next(base_model.parameters()).device
        key = self._instance_key(x_row)
        explainer, bg_tensor = self._get_deep_explainer(key)
        x_proj = self._project_instances(x_row.reshape(1, -1), key)
        prev_cudnn = torch.backends.cudnn.enabled
        if use_gradient:
            torch.backends.cudnn.enabled = False
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                x_tensor = torch.tensor(x_proj, dtype=torch.float32).to(device)
                if use_gradient:
                    shap_values = explainer.shap_values(x_tensor)
                else:
                    shap_values = explainer.shap_values(x_tensor, check_additivity=False)
        finally:
            if use_gradient:
                torch.backends.cudnn.enabled = prev_cudnn
        n_features = len(x_row)
        attributions = _extract_class_attributions(shap_values, target, n_features)
        if use_gradient:
            # GradientExplainer does not set expected_value — compute manually
            with torch.no_grad():
                ev = base_model(bg_tensor).mean(0).cpu().numpy()
        else:
            ev = explainer.expected_value
        expected_value = float(ev[target]) if isinstance(ev, (list, np.ndarray)) else float(ev)
        return attributions, expected_value

    def _get_tree_explainer(self, key):
        """Get or create the per-protocol cached TreeExplainer.

        One ``shap.TreeExplainer`` per protocol over that protocol's enforced
        background — construction is milliseconds, done once, cached.
        """
        import shap
        explainer = self._tree_explainers.get(key)
        if explainer is None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                explainer = shap.TreeExplainer(
                    self.model, data=self._enforced_background(key),
                    feature_perturbation="interventional",
                )
            self._tree_explainers[key] = explainer
        return explainer

    def _explain_tree(self, x_row, target):
        key = self._instance_key(x_row)
        explainer = self._get_tree_explainer(key)
        x_proj = self._project_instances(x_row.reshape(1, -1), key)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            shap_values = explainer.shap_values(x_proj, check_additivity=False)
        n_features = len(x_row)
        attributions = _extract_class_attributions(shap_values, target, n_features)
        ev = explainer.expected_value
        expected_value = float(ev[target]) if isinstance(ev, (list, np.ndarray)) else float(ev)
        return attributions, expected_value

    def explain_instance(
        self,
        x_row: np.ndarray,
        target: int | None = None,
        nsamples: int | str = "auto",
    ) -> ExplanationResult:
        if target is None:
            target = self._predict_target(x_row)

        if self.backend == "kernel":
            attributions, expected_value = self._explain_kernel(x_row, target, nsamples)
        elif self.backend == "deep":
            attributions, expected_value = self._explain_deep(x_row, target)
        elif self.backend == "tree":
            attributions, expected_value = self._explain_tree(x_row, target)

        return ExplanationResult(
            feature_names=list(self.schema.feature_names),
            attributions=attributions,
            method="pa_shap",
            predicted_class=target,
            num_samples=nsamples if isinstance(nsamples, int) else None,
            expected_value=expected_value,
        )

    # ------------------------------------------------------------------
    # Batch methods — process all samples in a single vectorised call
    # ------------------------------------------------------------------

    def _protocol_groups(self, X_explain: np.ndarray):
        """Yield ``(key, row_indices)`` protocol groups for a batch.

        Single ``None`` group when the schema has no protocol column (IIoT) —
        preserving the original single-call path bit-for-bit.
        """
        n = len(X_explain)
        if self.schema.protocol_index is None:
            return [(None, np.arange(n))]
        raw_p = self._raw_protocol(X_explain)
        return [(int(k), np.where(raw_p == int(k))[0]) for k in np.unique(raw_p)]

    def explain_batch_deep(
        self,
        X_explain: np.ndarray,
    ) -> np.ndarray:
        """Batch Deep/GradientExplainer, grouped per protocol.

        Each protocol group is projected (impossible features pinned to the
        mandated value) and explained against that protocol's enforced
        background, so protocol-impossible features get exactly 0.  Total
        shap_values work is unchanged (same #instances x #background rows); the
        class-prediction forward is a single pass on the full projected batch.

        Returns attributions array of shape (N, D) with each row containing the
        SHAP values for the predicted class of that sample.
        """
        base_model, use_gradient = self._get_deep_model()
        device = next(base_model.parameters()).device

        n = len(X_explain)
        groups = self._protocol_groups(X_explain)
        # Assemble the projected full batch (one prediction pass over it).
        if self.schema.protocol_index is None:
            X_proj = X_explain
        else:
            X_proj = np.empty_like(X_explain)
            for key, rows in groups:
                X_proj[rows] = self._project_instances(X_explain[rows], key)

        prev_cudnn = torch.backends.cudnn.enabled
        if use_gradient:
            torch.backends.cudnn.enabled = False
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                # Single class-prediction forward on the full projected batch.
                full_tensor = torch.tensor(X_proj, dtype=torch.float32).to(device)
                with torch.no_grad():
                    preds = torch.argmax(base_model(full_tensor), dim=1).cpu().numpy()

                out: np.ndarray | None = None
                for key, rows in groups:
                    explainer, _bg = self._get_deep_explainer(key)
                    x_tensor = torch.tensor(
                        X_proj[rows], dtype=torch.float32,
                    ).to(device)
                    if use_gradient:
                        sv = explainer.shap_values(x_tensor)
                    else:
                        sv = explainer.shap_values(x_tensor, check_additivity=False)
                    attn = self._extract_batch(sv, preds[rows], len(rows))
                    if out is None:
                        out = np.zeros((n, attn.shape[1]), dtype=attn.dtype)
                    out[rows] = attn
        finally:
            if use_gradient:
                torch.backends.cudnn.enabled = prev_cudnn

        return out

    def explain_batch_tree(
        self,
        X_explain: np.ndarray,
        *,
        n_jobs: int | None = None,
    ) -> np.ndarray:
        """Batch TreeExplainer, grouped per protocol.

        Each protocol group is projected and explained against that protocol's
        enforced interventional background (exact 0 on impossible features).
        The class-prediction pass is issued once on the full projected batch
        (single cupy/DMatrix forward for XGB).

        Interventional SHAP is CPU-bound (~seconds/sample for XGB) and released
        from the GIL only in its C extension; when ``n_jobs > 1`` each protocol
        group's rows are sharded across loky WORKER PROCESSES, each rebuilding a
        local TreeExplainer from the pickled booster + that group's enforced
        background (both picklable; the TreeExplainer itself wraps C/C++ state
        and is never pickled).  The result is deterministic, so it is
        bit-identical to the serial path.  Falls back to serial on any pickling
        or worker failure.

        Returns attributions array of shape (N, D) with each row containing the
        SHAP values for the predicted class of that sample.
        """
        n = len(X_explain)
        groups = self._protocol_groups(X_explain)
        if self.schema.protocol_index is None:
            X_proj = X_explain
        else:
            X_proj = np.empty_like(X_explain)
            for key, rows in groups:
                X_proj[rows] = self._project_instances(X_explain[rows], key)

        # Single class-prediction pass on the full projected batch (GPU-aware).
        preds = self._predict_classes_tree(X_proj)

        if n_jobs and n_jobs > 1 and n > 1:
            try:
                return self._explain_batch_tree_loky(
                    X_proj, groups, preds, n, n_jobs,
                )
            except (pickle.PicklingError, BrokenProcessPool,
                    TerminatedWorkerError, ImportError) as exc:
                logger.warning(
                    "PA-SHAP tree loky path failed (%s: %s); falling back to serial.",
                    type(exc).__name__, exc,
                )
                # fall through to the serial path below

        out: np.ndarray | None = None
        for key, rows in groups:
            explainer = self._get_tree_explainer(key)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                sv = explainer.shap_values(X_proj[rows], check_additivity=False)
            attn = self._extract_batch(sv, preds[rows], len(rows))
            if out is None:
                out = np.zeros((n, attn.shape[1]), dtype=attn.dtype)
            out[rows] = attn

        return out

    def _explain_batch_tree_loky(self, X_proj, groups, preds, n, n_jobs):
        """Shard each protocol group's rows across loky workers.

        The enforced background per protocol is built ONCE in the parent (the
        guarantee-bearing artifact) and shipped to workers, which rebuild their
        own TreeExplainer and run the deterministic interventional SHAP over
        their row shard.  ``_extract_batch`` (predicted-class selection) runs in
        the parent so ``preds`` never crosses the boundary.

        The executor is the process-wide shared pool from
        ``pa_xai.core.parallel``; ``n_jobs`` only controls shard count.
        """
        from pa_xai.core.parallel import get_pa_executor

        ex = get_pa_executor()

        # Submit one task per (group, shard); track where each result belongs.
        futs = []       # (rows_slice, future)
        for key, rows in groups:
            bg = self._enforced_background(key)
            rows = np.asarray(rows)
            n_shards = min(n_jobs, len(rows))
            shards = [s for s in np.array_split(rows, n_shards) if len(s)]
            for s in shards:
                futs.append((s, ex.submit(_pa_shap_tree_shard, self.model, bg, X_proj[s])))

        out: np.ndarray | None = None
        for s, fut in futs:
            sv = fut.result()
            attn = self._extract_batch(sv, preds[s], len(s))
            if out is None:
                out = np.zeros((n, attn.shape[1]), dtype=attn.dtype)
            out[s] = attn
        return out

    def explain_pcap(
        self,
        pcap_path: str,
        predict_fn,
        feature_fn,
        feature_names: list[str],
        mode: str = "packet",
        target: int | None = None,
        nsamples: int | str = "auto",
    ) -> ExplanationResult:
        """Generate a SHAP explanation from a PCAP file."""
        from pa_xai.pcap.pipeline import PcapPipeline

        pipeline = PcapPipeline()
        if mode == "packet":
            packets = pipeline.parser.parse_packets(pcap_path)
            if not packets:
                raise ValueError("No packets found in PCAP")
            x_row = feature_fn(packets[0])
        else:
            flows = pipeline.parser.parse_flows(pcap_path)
            if not flows:
                raise ValueError("No flows found in PCAP")
            x_row = feature_fn(flows[0])

        return self.explain_instance(x_row, target=target, nsamples=nsamples)
