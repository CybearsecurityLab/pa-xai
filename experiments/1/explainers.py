"""XAI explanation methods: SHAP, LIME, Integrated Gradients, DeepLIFT."""

import io
import json
import logging
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pickle import PicklingError

import numpy as np
import torch
from tqdm import tqdm

# Load THIS package's own `config` by explicit file path under a unique module
# name so it never collides with another experiment's config.py that shadows
# sys.path (exp2/config lacks ExplainerConfig, etc.). `models` is NOT shadow-
# fragile: only exp1/models and exp4/models exist, and exp4/models deliberately
# re-exports SoftmaxModel, so `from models import SoftmaxModel` resolves under
# either dir order.
import importlib.util as _ilu
import os as _os
def _load_sibling(_name, _fname):
    _spec = _ilu.spec_from_file_location(
        _name, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), _fname))
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    return _mod
ExplainerConfig = _load_sibling("_exp1_config_expl", "config.py").ExplainerConfig
from models import SoftmaxModel

logger = logging.getLogger(__name__)


def _has_rnn_modules(model: torch.nn.Module) -> bool:
    """Check if model contains LSTM, GRU, or RNN layers."""
    return any(
        isinstance(m, (torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN))
        for m in model.modules()
    )


@contextmanager
def _disable_cudnn_for_rnn(model):
    """Disable cuDNN if model contains RNN layers.

    cuDNN's fused RNN kernels do not support backward in eval mode,
    which breaks gradient-based explainers (SHAP, IG, DeepLIFT).
    """
    has_rnn = _has_rnn_modules(model)
    if has_rnn:
        prev = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
    try:
        yield
    finally:
        if has_rnn:
            torch.backends.cudnn.enabled = prev


def _fix_xgb_base_score(model):
    """Fix XGBoost 2.x/3.x base_score vector for SHAP compatibility.

    XGBoost 2.x+ stores base_score as a per-class vector string
    (e.g. '[0E0,0E0,0E0]') for multi:softprob.  SHAP's XGBTreeModelLoader
    reads the model via save_raw("ubj") and calls float(base_score), which
    fails on vector strings.

    We monkey-patch XGBTreeModelLoader.__init__ to fix the base_score in
    the parsed UBJ dict before any float() conversion.
    """
    _patch_shap_xgb_loader()
    return model


def _patch_shap_xgb_loader():
    """Monkey-patch SHAP's XGBTreeModelLoader to handle vector base_score.

    Replaces __init__ with a version that normalises learner_model_param
    ["base_score"] from a vector string to its first scalar element right
    after the UBJ blob is decoded — before any float() call.
    """
    import io as _io
    import scipy.special
    from shap.explainers._tree import (
        SingleTree,
        XGBTreeModelLoader,
        _check_xgboost_version,
        decode_ubjson_buffer,
    )

    if getattr(XGBTreeModelLoader, '_base_score_patched', False):
        return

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
            logger.debug("Patched SHAP XGB base_score '%s' → '%s'", bs, scalar)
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


@dataclass
class ExplanationResult:
    attributions: np.ndarray  # (n_samples, n_features)
    method_name: str
    model_name: str
    time_per_sample_ms: float
    total_time_s: float
    summary_plot_time_s: float = 0.0
    # The reference rows the method actually consumed, in MODEL space, or None
    # for methods that have no reference. Carried because a downstream harness
    # cannot otherwise score reference validity, and a protocol-matched
    # reference is exactly the construction worth scoring.
    references: np.ndarray | None = None


def explain_shap_dnn(
    model: torch.nn.Module,
    X_explain: np.ndarray,
    X_background: np.ndarray,
    device: torch.device,
    config: ExplainerConfig,
) -> ExplanationResult:
    """Generate SHAP explanations for DNN.

    Uses DeepExplainer for standard DNNs (Linear, Conv, etc.) and
    GradientExplainer for models containing RNN layers (LSTM, GRU)
    which DeepExplainer cannot decompose.
    """
    import shap

    # Unwrap DataParallel
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    base_model.eval().float()

    # NOTE: Do NOT wrap with SoftmaxModel for SHAP DeepExplainer.
    # SHAP requires the additivity axiom (sum of SHAP values = model output - baseline),
    # which softmax's non-linear normalization breaks.

    bg_tensor = torch.tensor(X_background[: config.shap_background_samples], dtype=torch.float32).to(device)
    use_gradient = _has_rnn_modules(base_model)

    if use_gradient:
        logger.info(f"  SHAP (GradientExplainer) on {len(X_explain)} samples")
    else:
        logger.info(f"  SHAP (DeepExplainer) on {len(X_explain)} samples")

    with _disable_cudnn_for_rnn(base_model):
        if use_gradient:
            explainer = shap.GradientExplainer(base_model, bg_tensor)
        else:
            explainer = shap.DeepExplainer(base_model, bg_tensor)

        start = time.time()
        explain_tensor = torch.tensor(X_explain, dtype=torch.float32).to(device)
        if use_gradient:
            shap_values = explainer.shap_values(explain_tensor)
        else:
            shap_values = explainer.shap_values(explain_tensor, check_additivity=False)
        elapsed = time.time() - start

    # Get predicted classes
    base_model.eval()
    with torch.no_grad():
        preds = torch.argmax(base_model(explain_tensor), dim=1).cpu().numpy()

    # Extract attributions for the predicted class per sample (vectorized)
    _n = len(X_explain)
    if isinstance(shap_values, list):
        stacked = np.stack(shap_values, axis=0)  # (classes, samples, features)
        attributions = stacked[preds, np.arange(_n)]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        # (samples, features, classes)
        attributions = shap_values[np.arange(_n), :, preds]
    else:
        attributions = np.asarray(shap_values)

    return ExplanationResult(
        attributions=attributions,
        method_name="SHAP",
        model_name="DNN",
        time_per_sample_ms=(elapsed / len(X_explain)) * 1000,
        total_time_s=elapsed,
    )


def explain_shap_rf(
    model,
    X_explain: np.ndarray,
    config: ExplainerConfig,
) -> ExplanationResult:
    """Generate SHAP explanations for RF using TreeExplainer."""
    import shap

    logger.info(f"  SHAP (TreeExplainer) on {len(X_explain)} samples")
    explainer = shap.TreeExplainer(model)

    start = time.time()
    shap_values = explainer.shap_values(X_explain)
    elapsed = time.time() - start

    # Use explicit GPU DMatrix for XGBoost to avoid inplace_predict device fallback
    if hasattr(model, "get_booster"):
        import xgboost as xgb
        try:
            import cupy as cp
            dm = xgb.DMatrix(cp.asarray(X_explain))
        except ImportError:
            dm = xgb.DMatrix(X_explain)  # cupy not installed — CPU DMatrix
        except cp.cuda.runtime.CUDARuntimeError:
            dm = xgb.DMatrix(X_explain)  # no GPU / driver mismatch — CPU DMatrix
        raw = model.get_booster().predict(dm)
        if raw.ndim == 1:
            preds = (raw > 0.5).astype(np.intp)
        else:
            preds = np.argmax(raw, axis=1).astype(np.intp)
    else:
        preds = model.predict(X_explain)

    # Extract attributions for the predicted class per sample (vectorized)
    _n = len(X_explain)
    if isinstance(shap_values, list):
        stacked = np.stack(shap_values, axis=0)  # (classes, samples, features)
        attributions = stacked[preds, np.arange(_n)]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        # (samples, features, classes)
        attributions = shap_values[np.arange(_n), :, preds]
    else:
        attributions = np.asarray(shap_values)

    return ExplanationResult(
        attributions=attributions,
        method_name="SHAP",
        model_name="RF",
        time_per_sample_ms=(elapsed / len(X_explain)) * 1000,
        total_time_s=elapsed,
    )


def _lime_explain_single(args):
    """Explain a single sample with LIME (top-level function for pickling)."""
    from lime.lime_tabular import LimeTabularExplainer

    sample, pred, X_train, feature_names, num_classes, n_features, lime_num_features, lime_num_samples, predict_fn = args

    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=[str(i) for i in range(num_classes)],
        mode="classification",
        discretize_continuous=True,
    )
    exp = explainer.explain_instance(
        sample,
        predict_fn,
        num_features=lime_num_features,
        num_samples=lime_num_samples,
        labels=(int(pred),),
    )
    row = np.zeros(n_features)
    pred_label = int(pred)
    if pred_label in exp.as_map():
        feature_weights = dict(exp.as_map()[pred_label])
    else:
        feature_weights = dict(exp.as_map()[exp.available_labels()[0]])
    for feat_idx, weight in feature_weights.items():
        row[feat_idx] = weight
    return row


def explain_lime(
    predict_fn,
    X_explain: np.ndarray,
    X_train: np.ndarray,
    feature_names: list[str],
    num_classes: int,
    model_name: str,
    config: ExplainerConfig,
) -> ExplanationResult:
    """Generate LIME explanations (model-agnostic), parallelized across CPUs."""
    import os

    from sklearn.utils.parallel import Parallel, delayed
    from lime.lime_tabular import LimeTabularExplainer

    logger.info(f"  LIME on {len(X_explain)} samples for {model_name}")

    n_features = X_explain.shape[1]

    # Get predicted classes so LIME explains the predicted label
    preds = np.argmax(predict_fn(X_explain), axis=1)

    # Auto-tune num_samples if enabled
    lime_num_samples = config.lime_num_samples
    if getattr(config, "lime_auto_tune", False):
        from lime_tuner import find_stable_num_samples
        probe_n = getattr(config, "lime_tune_probe_samples", 10)
        probe_indices = np.random.RandomState(42).choice(
            len(X_explain), size=min(probe_n, len(X_explain)), replace=False,
        )
        tuned = find_stable_num_samples(
            predict_fn=predict_fn,
            X_train=X_train,
            X_probe=X_explain[probe_indices],
            feature_names=feature_names,
            num_classes=num_classes,
            candidate_counts=getattr(config, "lime_tune_candidates", None),
            n_repeats=getattr(config, "lime_tune_n_repeats", 5),
            stability_threshold=getattr(config, "lime_tune_stability_threshold", 0.85),
            lime_num_features=config.lime_num_features,
        )
        logger.info(f"  LIME auto-tuned num_samples: {config.lime_num_samples} → {tuned}")
        lime_num_samples = tuned

    total_cpus = os.cpu_count() or 1
    frac = getattr(config, "cpu_fraction", 0.9)
    n_jobs = max(1, int(total_cpus * frac))
    # LIME uses X_train ONLY to compute per-feature statistics (means/stds/quantiles)
    # for its perturbation neighbourhood. A huge training set (e.g. CSE-CIC-IDS2018's
    # 12.4M SMOTE'd rows) both bloats every pickled loky worker and trips the
    # memory-safety cap below, collapsing LIME to 4 workers (~2h for one dataset).
    # A 100k-row seeded subsample is statistically indistinguishable for these
    # first/second-moment + quantile estimates, so subsample before sizing the pool.
    # (Same fix as experiments/commons/explainers.py; exp2 imports THIS module.)
    if X_train.shape[0] > 200_000:
        _rng = np.random.default_rng(0)
        _idx = _rng.choice(X_train.shape[0], 100_000, replace=False)
        X_train = X_train[_idx]
        logger.info(f"  LIME: subsampled X_train to {X_train.shape[0]} rows for surrogate statistics")
    n_train = X_train.shape[0]
    if n_train > 5_000_000:
        n_jobs = min(n_jobs, 4)
    logger.info(f"  LIME parallelizing with {n_jobs}/{total_cpus} CPUs")

    # Instantiate once — avoids recomputing X_train statistics per sample
    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=[str(c) for c in range(num_classes)],
        mode="classification",
        discretize_continuous=True,
    )

    # Seeding is PER INSTANCE, and it has to be, for a reason specific to running
    # this under loky.  Left unseeded, the explainer takes numpy's global
    # RandomState; loky pickles the closure into each worker and pickling COPIES
    # that state, so every worker replays the identical perturbation stream.  The
    # population is then explained with ONE draw rather than n, which shows up as
    # per-flow scores that are an exact function of the predicted class with zero
    # within-class variance, and makes a run's result a lottery ticket rather than
    # an estimate.  Deriving a stream per instance from (run_seed, i) makes the
    # output independent of backend, worker count and task scheduling.
    #
    # All three attributes must be rebound: pickling preserves their shared
    # identity, so rebinding one leaves the others pointing at the old state.
    run_seed = int(getattr(config, "lime_seed", 0) or 0)

    # Capture only PRIMITIVES in the closure below — never the `config` dataclass.
    # loky pickles the closure into each worker, and a dataclass instance fails to
    # un-pickle there ("Can't get attribute 'ExplainerConfig.__eq__'") because its
    # auto-generated methods can't be resolved in the worker's module namespace.
    lime_num_features = config.lime_num_features

    def _explain_one(i):
        rs = np.random.RandomState(
            np.random.SeedSequence([run_seed, int(i)]).generate_state(4)
        )
        explainer.random_state = rs
        if getattr(explainer, "discretizer", None) is not None:
            explainer.discretizer.random_state = rs
        if getattr(explainer, "base", None) is not None:
            explainer.base.random_state = rs
        exp = explainer.explain_instance(
            X_explain[i],
            predict_fn,
            num_features=lime_num_features,
            num_samples=lime_num_samples,
            labels=(int(preds[i]),),
        )
        row = np.zeros(n_features)
        pred_label = int(preds[i])
        if pred_label in exp.as_map():
            feature_weights = dict(exp.as_map()[pred_label])
        else:
            feature_weights = dict(exp.as_map()[exp.available_labels()[0]])
        for feat_idx, weight in feature_weights.items():
            row[feat_idx] = weight
        return row

    # LIME parallelism uses the loky (process) backend for TRUE parallelism —
    # LIME's per-sample Ridge-surrogate fit is CPU-bound Python, so the threading
    # backend would be GIL-bound and starve the box. loky workers must un-pickle
    # the captured model wrapper, which re-imports `models`/`config`; under exp2/
    # exp4 those dirs shadow experiments/1's `config.py` and the worker raises
    # ImportError ("A task has failed to un-serialize"). We run a per-worker
    # initializer (_lime_loky_worker_init) that fixes each worker's sys.path and
    # evicts stale collided modules, and force a fresh executor (reuse=False) so no
    # worker created under a caller's wrong path is reused.
    # loky (process) backend for TRUE CPU parallelism — LIME's per-sample Ridge
    # fit is CPU-bound Python, so threading would be GIL-bound and starve the box.
    # Worker un-pickling is now robust: exp1's shadow-fragile `config` imports are
    # loaded by explicit file path (module top), so no sys.path juggling is needed.
    from sklearn.utils.parallel import Parallel, delayed
    start = time.time()
    try:
        # NOTE: joblib loky here evicts the shared PA executor (pa_xai/core/parallel.py);
        # never run this concurrently with PA explainers.
        results = Parallel(n_jobs=n_jobs, backend="loky", verbose=1)(
            delayed(_explain_one)(i) for i in range(len(X_explain))
        )
    except AttributeError as exc:
        # The project holds a reusable loky pool for the protocol-aware
        # explainers; joblib hands that same pool back when asked for a
        # memmapping executor, and it carries none of the attributes joblib then
        # expects. Retiring the shared pool and retrying keeps the work in
        # processes, which is what makes the per-instance seeding safe.
        logger.warning("LIME loky pool clashed (%s); retiring it and retrying.", exc)
        try:
            from joblib.externals.loky import get_reusable_executor
            get_reusable_executor(reuse=True).shutdown(wait=True)
            results = Parallel(n_jobs=n_jobs, backend="loky", verbose=1)(
                delayed(_explain_one)(i) for i in range(len(X_explain))
            )
        except (PicklingError, AttributeError, TypeError, ImportError, RuntimeError) as exc2:
            logger.warning(
                "LIME loky still unavailable (%s: %s); falling back to SERIAL execution.",
                type(exc2).__name__, exc2)
            results = [_explain_one(i) for i in range(len(X_explain))]
    except (PicklingError, TypeError, ImportError, RuntimeError) as exc:
        # Fallback for loky worker pickling failures (observed on L40 in some
        # setups), so LIME still returns data instead of silently dropping the
        # method (which had been hiding the PA-LIME contamination).
        #
        # The fallback is SERIAL, not threaded. `_explain_one` rebinds
        # random_state on the SHARED explainer, which is safe across processes
        # because each holds its own copy, and a race across threads: concurrent
        # instances would overwrite one another's stream and silently destroy the
        # per-instance determinism this seeding exists to guarantee. Slower and
        # correct beats faster and unreproducible.
        logger.warning(
            "LIME loky backend failed (%s: %s); falling back to SERIAL execution. "
            "This is slower but keeps per-instance seeding exact.",
            type(exc).__name__, exc,
        )
        results = [_explain_one(i) for i in range(len(X_explain))]
    attributions = np.array(results)
    elapsed = time.time() - start

    return ExplanationResult(
        attributions=attributions,
        method_name="LIME",
        model_name=model_name,
        time_per_sample_ms=(elapsed / len(X_explain)) * 1000,
        total_time_s=elapsed,
    )


def explain_chilli(
    predict_fn,
    X_explain: np.ndarray,
    X_train: np.ndarray,
    feature_names: list[str],
    num_classes: int,
    model_name: str,
    config: ExplainerConfig,
) -> ExplanationResult:
    """Generate CHILLI explanations (Anwar et al., arXiv:2407.07521).

    Drop-in for ``explain_lime``: data-context-aware perturbations (interpolation
    toward proximity-sampled REAL training points) + the Eq. 2 contextual kernel.
    Deliberately schema-blind — no protocol constraints are passed (the honesty
    bar; see docs/CHILLI_IMPL_SPEC.md).
    """
    from pa_xai.lime.chilli import CHILLIExplainer, select_chilli_sigma

    logger.info(f"  CHILLI on {len(X_explain)} samples for {model_name}")

    # Same data budget as the LIME arm: seeded 100k subsample of huge training
    # pools (CHILLIExplainer would also cap internally; do it here so the log is
    # explicit and parity with the other arms is visible).
    if X_train.shape[0] > 200_000:
        _rng = np.random.default_rng(0)
        _idx = _rng.choice(X_train.shape[0], 100_000, replace=False)
        X_train = X_train[_idx]
        logger.info(
            f"  CHILLI: subsampled X_train to {X_train.shape[0]} rows for the proximity pool"
        )

    # sigma selection (per-(dataset, model)): sweep for best mean weighted proxy R^2.
    num_samples = config.chilli_num_samples
    if getattr(config, "chilli_sigma_auto", True):
        probe_n = getattr(config, "lime_tune_probe_samples", 10)
        probe_idx = np.random.RandomState(42).choice(
            len(X_explain), size=min(probe_n, len(X_explain)), replace=False,
        )
        grid = tuple(getattr(config, "chilli_sigma_grid", (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)))
        sigma, probe_r2s = select_chilli_sigma(
            X_train, X_explain[probe_idx], predict_fn,
            grid=grid, num_samples=num_samples, seed=42,
        )
        logger.info(
            f"  CHILLI sigma selected: {sigma} (grid={list(grid)}, probe R2s={probe_r2s})"
        )
    else:
        sigma = config.chilli_sigma
        logger.info(f"  CHILLI sigma (fixed): {sigma}")

    # Built ONCE (proximity pool + ranges precomputed once).
    explainer = CHILLIExplainer(X_train, sigma=sigma)

    batch_n = getattr(config, "lime_batch_instances", 128)
    predict_bs = getattr(config, "lime_predict_batch_size", 32768)

    # C2: two-phase loky explain_batch (proximity + fits parallel; rng draws stay
    # serial in the parent so output is bit-identical). Shard count from the wave's
    # PA_LOKY_MAX_WORKERS, else a 0.9*cpu default; n_jobs<=1 keeps the serial path.
    _env_workers = _os.environ.get("PA_LOKY_MAX_WORKERS")
    if _env_workers:
        chilli_n_jobs = max(1, int(_env_workers))
    else:
        chilli_n_jobs = max(1, int((_os.cpu_count() or 1) * 0.9))

    start = time.time()
    rows = []
    for b0 in range(0, len(X_explain), batch_n):
        chunk = X_explain[b0:b0 + batch_n]
        results = explainer.explain_batch(
            chunk, predict_fn, num_samples=num_samples,
            class_to_explain=None, predict_batch_size=predict_bs,
            feature_names=list(feature_names), n_jobs=chilli_n_jobs,
        )
        rows.extend(np.asarray(r.attributions) for r in results)
    attributions = np.array(rows)
    elapsed = time.time() - start

    return ExplanationResult(
        attributions=attributions,
        method_name="CHILLI",
        model_name=model_name,
        time_per_sample_ms=(elapsed / len(X_explain)) * 1000,
        total_time_s=elapsed,
    )


def explain_ig(
    model: torch.nn.Module,
    X_explain: np.ndarray,
    device: torch.device,
    config: ExplainerConfig,
) -> ExplanationResult:
    """Generate Integrated Gradients explanations for DNN."""
    from captum.attr import IntegratedGradients

    logger.info(f"  Integrated Gradients on {len(X_explain)} samples")
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    base_model.eval()

    # Wrap with softmax so attributions are on probability space
    softmax_model = SoftmaxModel(base_model)
    softmax_model.eval()
    ig = IntegratedGradients(softmax_model)
    baseline = torch.zeros(1, X_explain.shape[1], dtype=torch.float32).to(device)

    # Get predicted classes for target
    with torch.no_grad():
        input_tensor = torch.tensor(X_explain, dtype=torch.float32).to(device)
        preds = torch.argmax(base_model(input_tensor), dim=1)

    start = time.time()
    all_attrs = []
    batch_size = config.ig_internal_batch_size
    with _disable_cudnn_for_rnn(base_model):
        for i in range(0, len(X_explain), batch_size):
            batch = input_tensor[i : i + batch_size].requires_grad_(True)
            batch_preds = preds[i : i + batch_size]
            attrs = ig.attribute(
                batch,
                baselines=baseline.expand(len(batch), -1),
                target=batch_preds,
                n_steps=config.ig_n_steps,
                internal_batch_size=batch_size,
            )
            all_attrs.append(attrs.detach().cpu().numpy())
    elapsed = time.time() - start

    attributions = np.concatenate(all_attrs, axis=0)

    return ExplanationResult(
        attributions=attributions,
        method_name="IG",
        model_name="DNN",
        time_per_sample_ms=(elapsed / len(X_explain)) * 1000,
        total_time_s=elapsed,
    )


def explain_deeplift(
    model: torch.nn.Module,
    X_explain: np.ndarray,
    device: torch.device,
    config: ExplainerConfig,
) -> ExplanationResult:
    """Generate DeepLIFT explanations for DNN."""
    from captum.attr import DeepLift

    logger.info(f"  DeepLIFT on {len(X_explain)} samples")
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    base_model.eval()

    # Wrap with softmax so attributions are on probability space
    softmax_model = SoftmaxModel(base_model)
    softmax_model.eval()
    dl = DeepLift(softmax_model)
    baseline = torch.zeros(1, X_explain.shape[1], dtype=torch.float32).to(device)

    # Get predicted classes
    with torch.no_grad():
        input_tensor = torch.tensor(X_explain, dtype=torch.float32).to(device)
        preds = torch.argmax(base_model(input_tensor), dim=1)

    start = time.time()
    all_attrs = []
    batch_size = config.ig_internal_batch_size
    with warnings.catch_warnings(), _disable_cudnn_for_rnn(base_model):
        warnings.filterwarnings("ignore", message="Setting forward, backward hooks")
        for i in range(0, len(X_explain), batch_size):
            batch = input_tensor[i : i + batch_size].requires_grad_(True)
            batch_preds = preds[i : i + batch_size]
            attrs = dl.attribute(
                batch,
                baselines=baseline.expand(len(batch), -1),
                target=batch_preds,
            )
            all_attrs.append(attrs.detach().cpu().numpy())
    elapsed = time.time() - start

    attributions = np.concatenate(all_attrs, axis=0)

    return ExplanationResult(
        attributions=attributions,
        method_name="DeepLIFT",
        model_name="DNN",
        time_per_sample_ms=(elapsed / len(X_explain)) * 1000,
        total_time_s=elapsed,
    )


def explain_occlusion(
    predict_fn,
    X_explain: np.ndarray,
    model_name: str,
    config: ExplainerConfig,
    baseline: np.ndarray | None = None,
) -> ExplanationResult:
    """Standard feature-occlusion attribution (model-agnostic).

    Replaces each feature with a baseline value (default 0) and records the
    drop in the predicted-class score as that feature's importance.
    """
    from pa_xai.occlusion import OcclusionExplainer

    logger.info(f"  Occlusion on {len(X_explain)} samples for {model_name}")
    explainer = OcclusionExplainer(predict_fn, baseline=baseline)

    start = time.time()
    attributions = explainer.explain_batch(X_explain)
    elapsed = time.time() - start

    return ExplanationResult(
        attributions=attributions,
        method_name="Occlusion",
        model_name=model_name,
        time_per_sample_ms=(elapsed / len(X_explain)) * 1000,
        total_time_s=elapsed,
    )


def explain_gradient_input(
    model: torch.nn.Module,
    X_explain: np.ndarray,
    device: torch.device,
    config: ExplainerConfig,
    model_name: str = "DNN",
) -> ExplanationResult:
    """Standard Gradient x Input attribution for a differentiable model."""
    from pa_xai.gradient_input import GradientInputExplainer

    logger.info(f"  Gradient x Input on {len(X_explain)} samples for {model_name}")
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    explainer = GradientInputExplainer(
        base_model, use_softmax=True, batch_size=config.ig_internal_batch_size,
    )

    start = time.time()
    attributions = explainer.explain_batch(X_explain)
    elapsed = time.time() - start

    return ExplanationResult(
        attributions=attributions,
        method_name="GradInput",
        model_name=model_name,
        time_per_sample_ms=(elapsed / len(X_explain)) * 1000,
        total_time_s=elapsed,
    )


def generate_all_explanations(
    dnn_model: torch.nn.Module,
    rf_model,
    dnn_wrapper,
    rf_wrapper,
    dataset,
    device: torch.device,
    config: ExplainerConfig,
    xgb_model=None,
    xgb_wrapper=None,
) -> list[ExplanationResult]:
    """Generate explanations from all applicable XAI methods for both models."""
    n = min(config.num_explain_samples, len(dataset.X_test))
    rng = np.random.RandomState(42)
    indices = rng.choice(len(dataset.X_test), size=n, replace=False)
    X_explain = dataset.X_test[indices]

    # Background data for SHAP
    bg_indices = rng.choice(len(dataset.X_train), size=config.shap_background_samples, replace=False)
    X_background = dataset.X_train[bg_indices]

    results = []

    # === DNN explanations ===
    if dnn_model is not None and dnn_wrapper is not None:
        logger.info("--- DNN Explanations ---")
        try:
            results.append(explain_shap_dnn(dnn_model, X_explain, X_background, device, config))
        except Exception as e:
            logger.error(f"SHAP DNN failed: {e}")

        try:
            results.append(
                explain_lime(
                    dnn_wrapper.predict_proba, X_explain, dataset.X_train,
                    dataset.feature_names, dataset.num_classes, "DNN", config,
                )
            )
        except Exception as e:
            logger.error(f"LIME DNN failed: {e}")

        try:
            results.append(
                explain_chilli(
                    dnn_wrapper.predict_proba, X_explain, dataset.X_train,
                    dataset.feature_names, dataset.num_classes, "DNN", config,
                )
            )
        except (ValueError, RuntimeError, MemoryError) as e:
            logger.warning(f"  CHILLI failed for DNN: {e}")

        try:
            results.append(explain_ig(dnn_model, X_explain, device, config))
        except Exception as e:
            logger.error(f"IG failed: {e}")

        try:
            results.append(explain_deeplift(dnn_model, X_explain, device, config))
        except Exception as e:
            logger.error(f"DeepLIFT failed: {e}")

        try:
            results.append(explain_gradient_input(dnn_model, X_explain, device, config, "DNN"))
        except Exception as e:
            logger.error(f"GradInput DNN failed: {e}")

        try:
            results.append(explain_occlusion(dnn_wrapper.predict_proba, X_explain, "DNN", config))
        except Exception as e:
            logger.error(f"Occlusion DNN failed: {e}")

    # === RF explanations ===
    if rf_model is not None and rf_wrapper is not None:
        logger.info("--- RF Explanations ---")
        try:
            results.append(explain_shap_rf(rf_model, X_explain, config))
        except Exception as e:
            logger.error(f"SHAP RF failed: {e}")

        try:
            results.append(
                explain_lime(
                    rf_wrapper.predict_proba, X_explain, dataset.X_train,
                    dataset.feature_names, dataset.num_classes, "RF", config,
                )
            )
        except Exception as e:
            logger.error(f"LIME RF failed: {e}")

        try:
            results.append(
                explain_chilli(
                    rf_wrapper.predict_proba, X_explain, dataset.X_train,
                    dataset.feature_names, dataset.num_classes, "RF", config,
                )
            )
        except (ValueError, RuntimeError, MemoryError) as e:
            logger.warning(f"  CHILLI failed for RF: {e}")

        try:
            results.append(explain_occlusion(rf_wrapper.predict_proba, X_explain, "RF", config))
        except Exception as e:
            logger.error(f"Occlusion RF failed: {e}")

    # === XGBoost explanations ===
    if xgb_model is not None and xgb_wrapper is not None:
        logger.info("--- XGBoost Explanations ---")
        try:
            _fix_xgb_base_score(xgb_model)
            results.append(explain_shap_rf(xgb_model, X_explain, config))
            # Rename model_name to XGB
            results[-1].model_name = "XGB"
        except Exception as e:
            logger.error(f"SHAP XGB failed: {e}")

        try:
            results.append(
                explain_lime(
                    xgb_wrapper.predict_proba, X_explain, dataset.X_train,
                    dataset.feature_names, dataset.num_classes, "XGB", config,
                )
            )
        except Exception as e:
            logger.error(f"LIME XGB failed: {e}")

        try:
            results.append(
                explain_chilli(
                    xgb_wrapper.predict_proba, X_explain, dataset.X_train,
                    dataset.feature_names, dataset.num_classes, "XGB", config,
                )
            )
        except (ValueError, RuntimeError, MemoryError) as e:
            logger.warning(f"  CHILLI failed for XGB: {e}")

        try:
            results.append(explain_occlusion(xgb_wrapper.predict_proba, X_explain, "XGB", config))
        except Exception as e:
            logger.error(f"Occlusion XGB failed: {e}")

    logger.info(f"Generated {len(results)} explanation sets")
    return results, indices


def generate_and_time_summary_plots(
    results: list[ExplanationResult],
    X_explain: np.ndarray,
    feature_names: list[str],
    output_dir,
) -> None:
    """Generate SHAP-style global summary plots and record the generation time.

    For each explanation result, creates a beeswarm/summary plot over the full
    batch of explanation samples and stores the elapsed wall-clock time in
    ``result.summary_plot_time_s``.
    """
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    plot_dir = Path(output_dir) / "summary_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for result in results:
        logger.info(
            f"  Generating global summary plot for "
            f"{result.model_name}/{result.method_name}"
        )
        start = time.time()

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            result.attributions,
            X_explain,
            feature_names=feature_names,
            show=False,
            plot_type="dot",
        )
        fname = f"{result.model_name}_{result.method_name}_summary.png"
        plt.savefig(plot_dir / fname, dpi=150, bbox_inches="tight")
        plt.close("all")

        elapsed = time.time() - start
        result.summary_plot_time_s = elapsed
        logger.info(
            f"    Summary plot saved ({elapsed:.2f}s): {fname}"
        )
