"""Protocol-Aware XAI explanation methods using pa_xai.

Drop-in replacements for explainers.py functions that enforce
network protocol domain constraints during explanation generation.
"""

import copy
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.parallel import Parallel, delayed

from explainers import ExplanationResult

logger = logging.getLogger(__name__)


def _allocated_cpus() -> int:
    """CPUs actually allocated to this job, not the whole host.

    os.cpu_count() reports all physical cores (e.g. 48 on a typical multi-core node),
    so deriving worker counts from it over-subscribes a smaller PBS allocation
    (ncpus=36). Prefer PBS's $NCPUS, then the cpuset affinity mask.
    """
    ncpus = os.environ.get("NCPUS") or os.environ.get("PBS_NCPUS")
    if ncpus and ncpus.isdigit():
        return max(1, int(ncpus))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return os.cpu_count() or 1


# How many LIME instances to process before writing a checkpoint to disk.
# If the run crashes, at most this many instances of work are lost.
CHECKPOINT_BATCH_SIZE = 500


def _load_checkpoint(ckpt_path: Path | None, n: int, n_features: int):
    """Load checkpoint into a pre-allocated array.

    Returns (attributions, done_mask, remaining_indices).
    attributions is shape (n, n_features) pre-allocated; done_mask tracks which
    rows are filled.
    """
    attributions = np.empty((n, n_features), dtype=np.float32)
    done = np.zeros(n, dtype=bool)

    if ckpt_path is not None and ckpt_path.exists():
        ckpt = np.load(ckpt_path)
        indices = ckpt["indices"].astype(np.intp)
        attributions[indices] = ckpt["attributions"]
        done[indices] = True
        logger.info(f"  Resumed {int(done.sum())}/{n} from checkpoint")

    remaining = np.where(~done)[0].tolist()
    return attributions, done, remaining


def _save_checkpoint(ckpt_path: Path | None, attributions: np.ndarray, done: np.ndarray):
    """Save checkpoint using the pre-allocated array (no re-stacking)."""
    if ckpt_path is None:
        return
    indices = np.where(done)[0].astype(np.int64)
    np.savez(ckpt_path, indices=indices, attributions=attributions[indices])


# ---------------------------------------------------------------------------
# Dataset name -> pa_xai schema mapping
# ---------------------------------------------------------------------------

DATASET_SCHEMA_MAP = {
    "nsl-kdd": "NSL-KDD",
    "cic-ids-2017": "CIC-IDS-2017",
    "unsw-nb15": "UNSW-NB15-CICFlowMeter",
    "cse-cic-ids2018": "CSE-CIC-IDS2018",
    "cic-iiot-2025": "CIC-IIoT-2025",
}


def _get_schema(dataset_name: str):
    from pa_xai import get_schema
    return get_schema(DATASET_SCHEMA_MAP[dataset_name])


def _aligned_schema(dataset_name: str, feature_names=None):
    """Schema aligned BY NAME to the data's actual column order.

    Falls back to the raw built-in schema when feature_names is None.  Name
    alignment maps constraints onto reordered / one-hot-expanded columns (e.g.
    NSL-KDD) instead of trusting positional index, and drops constraints whose
    features are absent from the data.
    """
    schema = _get_schema(dataset_name)
    if feature_names is None:
        return schema
    from pa_xai.core.alignment import align_schema
    return align_schema(schema, feature_names)


def _clone_model_to_device(model: torch.nn.Module, target_device: torch.device):
    """Deep-copy a model to a different GPU. Returns the clone in eval mode."""
    base = model.module if isinstance(model, torch.nn.DataParallel) else model
    cloned = copy.deepcopy(base)
    cloned.to(target_device)
    cloned.eval()
    return cloned


@contextmanager
def _disable_cudnn_for_rnn(model):
    """Disable cuDNN if model contains RNN layers (fused kernels don't support backward in eval)."""
    has_rnn = any(isinstance(m, (nn.LSTM, nn.GRU, nn.RNN)) for m in model.modules())
    if has_rnn:
        prev = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
    try:
        yield
    finally:
        if has_rnn:
            torch.backends.cudnn.enabled = prev


# ---------------------------------------------------------------------------
# Protocol-Aware SHAP (DNN -- DeepExplainer backend)
# ---------------------------------------------------------------------------

def pa_explain_shap_dnn(
    model: torch.nn.Module,
    X_explain: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    dataset_name: str,
    device: torch.device,
    config,
    checkpoint_dir=None,
    feature_names=None,
    scaler=None,
) -> ExplanationResult:
    """Protocol-Aware SHAP for DNN using batched DeepExplainer."""
    from pa_xai import ProtocolAwareSHAP
    from pa_xai.core.alignment import tcp_label_value_for
    from pa_xai.core.schemas import TCP_PROTOCOL_INT

    schema = _aligned_schema(dataset_name, feature_names)
    n = len(X_explain)
    logger.info(f"  PA-SHAP (DeepExplainer) on {n} samples [batched]")

    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    base_model.eval()

    # scaler lets the explainer round-trip to RAW units for per-protocol
    # enforcement; tcp_label_value=0 for string-encoded protocols (else default 6).
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    explainer = ProtocolAwareSHAP(
        schema, base_model, X_train, y_train,
        backend="deep", n_background=config.shap_background_samples,
        tcp_label_value=tcp_label_value,
        scaler=scaler,
        background_summary_k=getattr(config, "shap_background_summary_k", None),
    )

    start = time.time()
    with _disable_cudnn_for_rnn(base_model):
        attributions = explainer.explain_batch_deep(X_explain)
    elapsed = time.time() - start

    return ExplanationResult(
        attributions=attributions,
        method_name="SHAP",
        model_name="DNN",
        time_per_sample_ms=(elapsed / n) * 1000,
        total_time_s=elapsed,
        references=explainer.used_backgrounds(),
    )


# ---------------------------------------------------------------------------
# Protocol-Aware SHAP (RF/XGB -- TreeExplainer backend)
# ---------------------------------------------------------------------------

def pa_explain_shap_tree(
    model,
    X_explain: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    dataset_name: str,
    config,
    model_name: str = "RF",
    n_jobs: int | None = None,
    feature_names=None,
    scaler=None,
) -> ExplanationResult:
    """Protocol-Aware SHAP for tree models using batched TreeExplainer."""
    from pa_xai import ProtocolAwareSHAP
    from pa_xai.core.alignment import tcp_label_value_for
    from pa_xai.core.schemas import TCP_PROTOCOL_INT

    n = len(X_explain)
    schema = _aligned_schema(dataset_name, feature_names)
    logger.info(f"  PA-SHAP (TreeExplainer) on {n} samples for {model_name} [batched]")

    # scaler lets the explainer round-trip to RAW units for per-protocol
    # enforcement; tcp_label_value=0 for string-encoded protocols (else default 6).
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    explainer = ProtocolAwareSHAP(
        schema, model, X_train, y_train,
        backend="tree", n_background=config.shap_background_samples,
        tcp_label_value=tcp_label_value,
        scaler=scaler,
        background_summary_k=getattr(config, "shap_background_summary_k", None),
    )

    if n_jobs is None:
        total_cpus = _allocated_cpus()
        frac = getattr(config, "cpu_fraction", 0.9)
        n_jobs = max(1, int(total_cpus * frac))

    start = time.time()
    attributions = explainer.explain_batch_tree(X_explain, n_jobs=n_jobs)
    elapsed = time.time() - start

    return ExplanationResult(
        attributions=attributions,
        method_name="SHAP",
        model_name=model_name,
        time_per_sample_ms=(elapsed / n) * 1000,
        total_time_s=elapsed,
        references=explainer.used_backgrounds(),
    )


# ---------------------------------------------------------------------------
# Protocol-Aware LIME
# ---------------------------------------------------------------------------

def pa_explain_lime(
    predict_fn,
    X_explain: np.ndarray,
    X_train: np.ndarray,
    dataset_name: str,
    model_name: str,
    config,
    checkpoint_dir=None,
    n_jobs: int | None = None,
    feature_names=None,
    scaler=None,
) -> ExplanationResult:
    """Protocol-Aware LIME with checkpointing.

    Parallelism:
      loky process workers for neighborhood generation + surrogate fits (all
      models — the batched predict stays in the parent process, so a GPU-backed
      predict_fn is never pickled); threading fallback on pickling failure.

    Checkpointing:
      Every CHECKPOINT_BATCH_SIZE instances the accumulated attributions are
      flushed to *checkpoint_dir*.  On restart the completed work is reloaded
      so only the remaining instances are computed.
    """
    from pa_xai import ProtocolAwareLIME
    from pa_xai.core.alignment import tcp_label_value_for

    schema = _aligned_schema(dataset_name, feature_names)
    n = len(X_explain)
    logger.info(f"  PA-LIME on {n} samples for {model_name}")

    # The fuzzer copies X_train-derived arrays (protocol column + per-protocol
    # discrete value pools) into every loky shard pickle.  For CSE-CIC-IDS2018
    # (12.4M SMOTE'd rows) that is 100+ MB per task.  The fuzzer uses X_train only
    # for empirical sampling distributions, so a seeded 100k subsample is
    # statistically indistinguishable — mirror explainers.py::explain_lime.
    if X_train.shape[0] > 200_000:
        _rng = np.random.default_rng(0)
        X_train = X_train[_rng.choice(X_train.shape[0], 100_000, replace=False)]
        logger.info(f"  PA-LIME: subsampled X_train to {X_train.shape[0]} rows for fuzzer distributions")

    # X_train / X_explain are MinMax-scaled (model space); pass the scaler so the
    # fuzzer enforces protocol constraints in RAW units.  tcp_label_value=0 for
    # string-encoded protocols (NSL-KDD).
    explainer = ProtocolAwareLIME(
        schema, X_train=X_train,
        tcp_label_value=tcp_label_value_for(schema),
        scaler=scaler,
    )

    lime_num_samples = config.lime_num_samples
    if getattr(config, "lime_auto_tune", False):
        from lime_tuner import find_stable_num_samples
        probe_n = getattr(config, "lime_tune_probe_samples", 10)
        probe_indices = np.random.RandomState(42).choice(
            n, size=min(probe_n, n), replace=False,
        )
        tuned = find_stable_num_samples(
            predict_fn=predict_fn,
            X_train=X_train,
            X_probe=X_explain[probe_indices],
            feature_names=[f"f{i}" for i in range(X_train.shape[1])],
            num_classes=predict_fn(X_train[:1]).shape[1],
            candidate_counts=getattr(config, "lime_tune_candidates", None),
            n_repeats=getattr(config, "lime_tune_n_repeats", 5),
            stability_threshold=getattr(config, "lime_tune_stability_threshold", 0.85),
        )
        logger.info(f"  PA-LIME auto-tuned num_samples: {config.lime_num_samples} → {tuned}")
        lime_num_samples = tuned

    if n_jobs is None:
        total_cpus = _allocated_cpus()
        frac = getattr(config, "cpu_fraction", 0.9)
        n_jobs = max(1, int(total_cpus * frac))

    # Batched prediction: explain lime_batch_instances instances per batched
    # predict_fn call, amortising the per-call model-invocation overhead that
    # dominates per-instance LIME. Neighborhood generation + surrogate fitting
    # run across n_jobs CPU threads inside explain_batch.
    lime_batch_instances = getattr(config, "lime_batch_instances", 128)
    predict_batch_size = getattr(config, "lime_predict_batch_size", 32768)
    logger.info(
        f"  PA-LIME {model_name}: batched predict "
        f"({lime_batch_instances} instances/call, up to {n_jobs} shards "
        f"into shared loky pool)"
    )

    # ── Resume from checkpoint if one exists ──
    n_features = X_explain.shape[1]
    ckpt_path: Path | None = None
    if checkpoint_dir is not None:
        ckpt_path = Path(checkpoint_dir) / f"lime_{dataset_name}_{model_name.lower()}.npz"
    attributions, done, remaining = _load_checkpoint(ckpt_path, n, n_features)

    if not remaining:
        logger.info(f"  All {n} samples already checkpointed — skipping")
        if ckpt_path is not None:
            ckpt_path.unlink(missing_ok=True)
        return ExplanationResult(
            attributions=attributions, method_name="LIME", model_name=model_name,
            time_per_sample_ms=0.0, total_time_s=0.0,
        )

    logger.info(f"  {len(remaining)}/{n} samples remaining")

    start = time.time()

    # Process remaining instances in prediction-batches; flush a checkpoint
    # every CHECKPOINT_BATCH_SIZE completed instances.
    since_ckpt = 0
    for sub_off in range(0, len(remaining), lime_batch_instances):
        sub = remaining[sub_off : sub_off + lime_batch_instances]
        sub_results = explainer.explain_batch(
            X_explain[sub], predict_fn,
            num_samples=lime_num_samples,
            predict_batch_size=predict_batch_size,
            n_jobs=n_jobs,
        )
        for j, idx in enumerate(sub):
            attributions[idx] = sub_results[j].attributions
            done[idx] = True

        since_ckpt += len(sub)
        if since_ckpt >= CHECKPOINT_BATCH_SIZE:
            _save_checkpoint(ckpt_path, attributions, done)
            logger.info(f"  Checkpoint saved: {int(done.sum())}/{n} complete")
            since_ckpt = 0

    if since_ckpt > 0:
        _save_checkpoint(ckpt_path, attributions, done)
        logger.info(f"  Checkpoint saved: {int(done.sum())}/{n} complete")

    elapsed = time.time() - start

    # Clean up checkpoint after successful completion
    if ckpt_path is not None and ckpt_path.exists():
        ckpt_path.unlink()
        logger.info("  Checkpoint cleaned up after successful completion")

    return ExplanationResult(
        attributions=attributions,
        method_name="LIME",
        model_name=model_name,
        time_per_sample_ms=(elapsed / n) * 1000,
        total_time_s=elapsed,
    )


# ---------------------------------------------------------------------------
# Protocol-Aware Integrated Gradients
# ---------------------------------------------------------------------------

def pa_explain_ig(
    model: torch.nn.Module,
    X_explain: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    dataset_name: str,
    device: torch.device,
    config,
    model_name: str = "DNN",
    checkpoint_dir=None,
    feature_names=None,
    scaler=None,
    path_tap=None,
) -> ExplanationResult:
    """Protocol-Aware Integrated Gradients.

    ``path_tap`` receives the integration-path points in RAW units when set.
    Those points are where this method evaluates the model, so a harness that
    scores query validity for perturbation methods has to be handed them
    explicitly; a gradient method has no perturbation neighborhood to observe.
    """
    from pa_xai import ProtocolAwareIG
    from pa_xai.core.alignment import tcp_label_value_for
    from pa_xai.core.schemas import TCP_PROTOCOL_INT

    schema = _aligned_schema(dataset_name, feature_names)
    n = len(X_explain)
    logger.info(f"  PA-IG on {n} samples for {model_name}")

    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    base_model.eval()

    # scaler lets the explainer round-trip the protocol column to RAW units so the
    # baseline-hardening (baseline == instance on protocol-impossible coords) picks
    # the correct impossible-index set; tcp_label_value=0 for string-encoded.
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    # The integration path is projected onto the feasible set at every step, so
    # the model is evaluated only at points that could occur in real traffic. A
    # straight line between two feasible endpoints preserves linear and convex
    # constraints but not derived ones (a rate is a quotient, a length variance a
    # square), which leaves 99.7% of its evaluation points infeasible. The cost
    # is that completeness becomes an empirical bound rather than an identity.
    explainer = ProtocolAwareIG(
        schema, base_model, X_train,
        path_mode=getattr(config, "ig_path_mode", "manifold"),
        scaler=scaler,
        tcp_label_value=tcp_label_value,
    )

    # Resume from checkpoint
    n_features = X_explain.shape[1]
    ckpt_path: Path | None = None
    if checkpoint_dir is not None:
        ckpt_path = Path(checkpoint_dir) / f"ig_{dataset_name}_{model_name.lower()}.npz"
    attributions, done, remaining = _load_checkpoint(ckpt_path, n, n_features)

    if not remaining:
        logger.info(f"  All {n} samples already checkpointed — skipping")
        if ckpt_path is not None:
            ckpt_path.unlink(missing_ok=True)
        return ExplanationResult(
            attributions=attributions, method_name="IG", model_name=model_name,
            time_per_sample_ms=0.0, total_time_s=0.0,
        )

    total_cpus = _allocated_cpus()
    frac = getattr(config, "cpu_fraction", 0.9)
    n_jobs = max(1, min(int(total_cpus * frac), 8))

    baselines = np.zeros_like(attributions)
    path_batches: list[np.ndarray] = []

    def _explain_one(i):
        row = X_explain[i].astype(np.float32)
        result = explainer.explain_instance(row, n_steps=config.ig_n_steps)
        pts = None
        if path_tap is not None:
            # The points this method evaluates the model at. Computed here but
            # handed to the tap in the PARENT, because the tap's reservoir is
            # not safe to fill from several workers at once.
            pts = explainer.path_points(
                row, int(result.predicted_class), config.ig_n_steps)
        return i, result.attributions, result.baseline_used, pts

    start = time.time()
    with _disable_cudnn_for_rnn(base_model):
        with Parallel(n_jobs=n_jobs, backend="threading", verbose=1) as parallel:
            for batch_off in range(0, len(remaining), CHECKPOINT_BATCH_SIZE):
                batch = remaining[batch_off : batch_off + CHECKPOINT_BATCH_SIZE]
                batch_results = parallel(delayed(_explain_one)(i) for i in batch)

                for idx, attrs, base, pts in batch_results:
                    attributions[idx] = attrs
                    if base is not None:
                        baselines[idx] = np.asarray(base, dtype=attributions.dtype)
                    if pts is not None:
                        path_batches.append(pts)
                    done[idx] = True
                if path_tap is not None and path_batches:
                    path_tap(np.vstack(path_batches))
                    path_batches.clear()

                _save_checkpoint(ckpt_path, attributions, done)
                logger.info(f"  Checkpoint saved: {int(done.sum())}/{n} complete")

    elapsed = time.time() - start

    if ckpt_path is not None and ckpt_path.exists():
        ckpt_path.unlink()

    return ExplanationResult(
        attributions=attributions,
        method_name="IG",
        model_name=model_name,
        time_per_sample_ms=(elapsed / n) * 1000,
        total_time_s=elapsed,
        references=baselines,
    )


# ---------------------------------------------------------------------------
# Protocol-Aware DeepLIFT
# ---------------------------------------------------------------------------

def pa_explain_deeplift(
    model: torch.nn.Module,
    X_explain: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    dataset_name: str,
    device: torch.device,
    config,
    model_name: str = "DNN",
    checkpoint_dir=None,
    feature_names=None,
    scaler=None,
) -> ExplanationResult:
    """Protocol-Aware DeepLIFT."""
    from pa_xai import ProtocolAwareDeepLIFT
    from pa_xai.core.alignment import tcp_label_value_for
    from pa_xai.core.schemas import TCP_PROTOCOL_INT

    schema = _aligned_schema(dataset_name, feature_names)
    n = len(X_explain)
    logger.info(f"  PA-DeepLIFT on {n} samples for {model_name}")

    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    base_model.eval()

    # scaler round-trips protocol to RAW units for baseline-hardening (see PA-IG).
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    explainer = ProtocolAwareDeepLIFT(
        schema, base_model, X_train,
        scaler=scaler,
        tcp_label_value=tcp_label_value,
    )

    # Resume from checkpoint
    n_features = X_explain.shape[1]
    ckpt_path: Path | None = None
    if checkpoint_dir is not None:
        ckpt_path = Path(checkpoint_dir) / f"deeplift_{dataset_name}_{model_name.lower()}.npz"
    attributions, done, remaining = _load_checkpoint(ckpt_path, n, n_features)

    if not remaining:
        logger.info(f"  All {n} samples already checkpointed — skipping")
        if ckpt_path is not None:
            ckpt_path.unlink(missing_ok=True)
        return ExplanationResult(
            attributions=attributions, method_name="DeepLIFT", model_name=model_name,
            time_per_sample_ms=0.0, total_time_s=0.0,
        )

    total_cpus = _allocated_cpus()
    frac = getattr(config, "cpu_fraction", 0.9)
    n_jobs = max(1, min(int(total_cpus * frac), 8))

    baselines = np.zeros_like(attributions)

    def _explain_one(i):
        result = explainer.explain_instance(
            X_explain[i].astype(np.float32),
        )
        return i, result.attributions, result.baseline_used

    start = time.time()
    with _disable_cudnn_for_rnn(base_model):
        with Parallel(n_jobs=n_jobs, backend="threading", verbose=1) as parallel:
            for batch_off in range(0, len(remaining), CHECKPOINT_BATCH_SIZE):
                batch = remaining[batch_off : batch_off + CHECKPOINT_BATCH_SIZE]
                batch_results = parallel(delayed(_explain_one)(i) for i in batch)

                for idx, attrs, base in batch_results:
                    attributions[idx] = attrs
                    if base is not None:
                        baselines[idx] = np.asarray(base, dtype=attributions.dtype)
                    done[idx] = True

                _save_checkpoint(ckpt_path, attributions, done)
                logger.info(f"  Checkpoint saved: {int(done.sum())}/{n} complete")

    elapsed = time.time() - start

    if ckpt_path is not None and ckpt_path.exists():
        ckpt_path.unlink()

    return ExplanationResult(
        attributions=attributions,
        method_name="DeepLIFT",
        model_name=model_name,
        time_per_sample_ms=(elapsed / n) * 1000,
        total_time_s=elapsed,
        references=baselines,
    )


# ---------------------------------------------------------------------------
# Protocol-Aware Occlusion (perturbation-based)
# ---------------------------------------------------------------------------

def pa_explain_occlusion(
    predict_fn,
    X_explain: np.ndarray,
    dataset_name: str,
    model_name: str,
    config,
    feature_names=None,
    scaler=None,
) -> ExplanationResult:
    """Protocol-Aware feature occlusion.

    Occluded vectors are projected through the shared constraint projector so
    occlusion is scored only over protocol-valid network states.  The scaler is
    threaded through so that projection happens in RAW units (occluded inputs
    arrive MinMax-scaled).
    """
    from pa_xai.occlusion import ProtocolAwareOcclusion

    schema = _aligned_schema(dataset_name, feature_names)
    n = len(X_explain)
    logger.info(f"  PA-Occlusion on {n} samples for {model_name}")

    explainer = ProtocolAwareOcclusion(schema, predict_fn, scaler=scaler)

    start = time.time()
    attributions = explainer.explain_batch(X_explain)
    elapsed = time.time() - start

    return ExplanationResult(
        attributions=attributions,
        method_name="Occlusion",
        model_name=model_name,
        time_per_sample_ms=(elapsed / n) * 1000,
        total_time_s=elapsed,
    )


# ---------------------------------------------------------------------------
# Protocol-Aware Gradient x Input
# ---------------------------------------------------------------------------

def pa_explain_gradient_input(
    model: torch.nn.Module,
    X_explain: np.ndarray,
    X_train: np.ndarray,
    dataset_name: str,
    device: torch.device,
    config,
    model_name: str = "DNN",
    feature_names=None,
    scaler=None,
) -> ExplanationResult:
    """Protocol-Aware Gradient x Input.

    Uses the PA-IG protocol-valid, per-class decision-boundary prototype as the
    attribution reference instead of a raw-zero baseline.
    """
    from pa_xai.gradient_input import ProtocolAwareGradientInput
    from pa_xai.core.alignment import tcp_label_value_for
    from pa_xai.core.schemas import TCP_PROTOCOL_INT

    schema = _aligned_schema(dataset_name, feature_names)
    n = len(X_explain)
    logger.info(f"  PA-GradInput on {n} samples for {model_name}")

    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    base_model.eval()

    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    explainer = ProtocolAwareGradientInput(
        schema, base_model, X_train,
        use_softmax=True, batch_size=config.ig_internal_batch_size,
        scaler=scaler,
        tcp_label_value=tcp_label_value,
    )

    start = time.time()
    with _disable_cudnn_for_rnn(base_model):
        attributions = explainer.explain_batch(X_explain)
    elapsed = time.time() - start

    return ExplanationResult(
        attributions=attributions,
        method_name="GradInput",
        model_name=model_name,
        time_per_sample_ms=(elapsed / n) * 1000,
        total_time_s=elapsed,
    )


# ---------------------------------------------------------------------------
# Orchestrator (mirrors generate_all_explanations)
# ---------------------------------------------------------------------------

def pa_generate_all_explanations(
    dnn_model: torch.nn.Module,
    rf_model,
    dnn_wrapper,
    rf_wrapper,
    dataset,
    device: torch.device,
    config,
    xgb_model=None,
    xgb_wrapper=None,
    checkpoint_dir=None,
) -> tuple[list[ExplanationResult], np.ndarray]:
    """Generate protocol-aware explanations for all applicable models.

    Execution is structured in two phases to maximise hardware utilisation:

      Phase 1 — **DNN SHAP + all LIMEs + tree SHAPs run concurrently.**
                DNN SHAP (DeepExplainer) is GPU-bound; tree SHAPs and tree
                LIMEs are CPU-bound; DNN LIME uses GPU for predict but
                fuzzer/Ridge is CPU.  No resource conflict.
      Phase 2 — DNN IG ‖ DeepLIFT (fast, distributed across available GPUs).
    """
    from explainers import _fix_xgb_base_score

    n = min(config.num_explain_samples, len(dataset.X_test))
    rng = np.random.RandomState(42)
    indices = rng.choice(len(dataset.X_test), size=n, replace=False)
    X_explain = dataset.X_test[indices]

    results: list[ExplanationResult] = []
    ds_name = dataset.dataset_name
    num_gpus = torch.cuda.device_count()

    # ── Pre-clone models for Phase 2 while Phase 1 runs ──────────────
    # Start cloning in a background thread so it overlaps with Phase 1.
    ig_clone = dl_clone = None
    clone_future = None
    if dnn_model is not None and num_gpus >= 2:
        def _pre_clone():
            if num_gpus >= 3:
                return (
                    _clone_model_to_device(dnn_model, torch.device("cuda:1")),
                    _clone_model_to_device(dnn_model, torch.device("cuda:2")),
                )
            else:
                return (
                    None,  # IG reuses dnn_model on GPU 0
                    _clone_model_to_device(dnn_model, torch.device("cuda:1")),
                )
        clone_pool = ThreadPoolExecutor(max_workers=1)
        clone_future = clone_pool.submit(_pre_clone)
        clone_pool.shutdown(wait=False)

    # ── Phase 1: DNN SHAP + All LIMEs + tree SHAPs (concurrent) ────────
    # All loky users share ONE fixed-width process pool (pa_xai.core.parallel);
    # do NOT divide cores across concurrent LIMEs — each LIME/SHAP fans across
    # the full shared pool, and identical kwargs keep loky from ever shutting
    # the singleton down under a sibling thread's in-flight futures.
    if xgb_model is not None:
        _fix_xgb_base_score(xgb_model)

    # 3 LIMEs + DNN SHAP + 2 tree SHAPs (occlusion shares slots after LIMEs finish)
    max_workers = 6
    futures: dict[str, object] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        if dnn_model is not None and dnn_wrapper is not None:
            logger.info("--- DNN PA-Explanations ---")
            futures["PA-SHAP DNN"] = pool.submit(
                pa_explain_shap_dnn,
                dnn_model, X_explain, dataset.X_train, dataset.y_train,
                ds_name, device, config, checkpoint_dir,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )

        if dnn_wrapper is not None:
            futures["PA-LIME DNN"] = pool.submit(
                pa_explain_lime, dnn_wrapper.predict_proba,
                X_explain, dataset.X_train, ds_name, "DNN", config,
                checkpoint_dir,
                None,  # full shared-pool budget; see pa_xai.core.parallel
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            if not os.environ.get("PA_SKIP_OCCL_GRADINPUT"):
                futures["PA-Occlusion DNN"] = pool.submit(
                    pa_explain_occlusion, dnn_wrapper.predict_proba,
                    X_explain, ds_name, "DNN", config,
                    feature_names=dataset.feature_names, scaler=dataset.scaler,
                )

        if rf_model is not None and rf_wrapper is not None:
            logger.info("--- RF PA-Explanations ---")
            futures["PA-SHAP RF"] = pool.submit(
                pa_explain_shap_tree, rf_model, X_explain,
                dataset.X_train, dataset.y_train, ds_name, config, "RF",
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            futures["PA-LIME RF"] = pool.submit(
                pa_explain_lime, rf_wrapper.predict_proba,
                X_explain, dataset.X_train, ds_name, "RF", config,
                checkpoint_dir,
                None,  # full shared-pool budget; see pa_xai.core.parallel
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            if not os.environ.get("PA_SKIP_OCCL_GRADINPUT"):
                futures["PA-Occlusion RF"] = pool.submit(
                    pa_explain_occlusion, rf_wrapper.predict_proba,
                    X_explain, ds_name, "RF", config,
                    feature_names=dataset.feature_names, scaler=dataset.scaler,
                )

        if xgb_model is not None and xgb_wrapper is not None:
            logger.info("--- XGBoost PA-Explanations ---")
            futures["PA-SHAP XGB"] = pool.submit(
                pa_explain_shap_tree, xgb_model, X_explain,
                dataset.X_train, dataset.y_train, ds_name, config, "XGB",
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            futures["PA-LIME XGB"] = pool.submit(
                pa_explain_lime, xgb_wrapper.predict_proba,
                X_explain, dataset.X_train, ds_name, "XGB", config,
                checkpoint_dir,
                None,  # full shared-pool budget; see pa_xai.core.parallel
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            if not os.environ.get("PA_SKIP_OCCL_GRADINPUT"):
                futures["PA-Occlusion XGB"] = pool.submit(
                    pa_explain_occlusion, xgb_wrapper.predict_proba,
                    X_explain, ds_name, "XGB", config,
                    feature_names=dataset.feature_names, scaler=dataset.scaler,
                )

    for name, future in futures.items():
        try:
            results.append(future.result())
        except Exception as e:
            logger.error(f"{name} failed: {e}")

    # ── Phase 2: DNN IG ‖ DeepLIFT (GPU-bound) ──────────────────────
    # Clones were pre-built in background during Phase 1.
    if dnn_model is not None:
        if clone_future is not None:
            ig_clone, dl_clone = clone_future.result()

        if num_gpus >= 3:
            logger.info("  Running PA-IG (GPU 1) || PA-DeepLIFT (GPU 2)")
            with ThreadPoolExecutor(max_workers=2) as pool:
                ig_future = pool.submit(
                    pa_explain_ig, ig_clone, X_explain,
                    dataset.X_train, dataset.y_train,
                    ds_name, torch.device("cuda:1"), config,
                    checkpoint_dir=checkpoint_dir,
                    feature_names=dataset.feature_names, scaler=dataset.scaler,
                )
                dl_future = pool.submit(
                    pa_explain_deeplift, dl_clone, X_explain,
                    dataset.X_train, dataset.y_train,
                    ds_name, torch.device("cuda:2"), config,
                    checkpoint_dir=checkpoint_dir,
                    feature_names=dataset.feature_names, scaler=dataset.scaler,
                )
            try:
                results.append(ig_future.result())
            except Exception as e:
                logger.error(f"PA-IG failed: {e}")
            try:
                results.append(dl_future.result())
            except Exception as e:
                logger.error(f"PA-DeepLIFT failed: {e}")
            del ig_clone, dl_clone
            torch.cuda.empty_cache()

        elif num_gpus >= 2:
            logger.info("  Running PA-IG (GPU 0) || PA-DeepLIFT (GPU 1)")
            with ThreadPoolExecutor(max_workers=2) as pool:
                ig_future = pool.submit(
                    pa_explain_ig, dnn_model, X_explain,
                    dataset.X_train, dataset.y_train,
                    ds_name, device, config,
                    checkpoint_dir=checkpoint_dir,
                    feature_names=dataset.feature_names, scaler=dataset.scaler,
                )
                dl_future = pool.submit(
                    pa_explain_deeplift, dl_clone, X_explain,
                    dataset.X_train, dataset.y_train,
                    ds_name, torch.device("cuda:1"), config,
                    checkpoint_dir=checkpoint_dir,
                    feature_names=dataset.feature_names, scaler=dataset.scaler,
                )
            try:
                results.append(ig_future.result())
            except Exception as e:
                logger.error(f"PA-IG failed: {e}")
            try:
                results.append(dl_future.result())
            except Exception as e:
                logger.error(f"PA-DeepLIFT failed: {e}")
            del dl_clone
            torch.cuda.empty_cache()

        else:
            # 1 GPU or CPU-only: sequential
            for name, fn, args in [
                ("PA-IG DNN", pa_explain_ig, (
                    dnn_model, X_explain, dataset.X_train, dataset.y_train,
                    ds_name, device, config, "DNN", checkpoint_dir,
                    dataset.feature_names, dataset.scaler)),
                ("PA-DeepLIFT DNN", pa_explain_deeplift, (
                    dnn_model, X_explain, dataset.X_train, dataset.y_train,
                    ds_name, device, config, "DNN", checkpoint_dir,
                    dataset.feature_names, dataset.scaler)),
            ]:
                try:
                    results.append(fn(*args))
                except Exception as e:
                    logger.error(f"{name} failed: {e}")

        # PA-Gradient x Input: fast single backward pass on GPU 0.
        if not os.environ.get("PA_SKIP_OCCL_GRADINPUT"):
            try:
                results.append(pa_explain_gradient_input(
                    dnn_model, X_explain, dataset.X_train,
                    ds_name, device, config, "DNN",
                    feature_names=dataset.feature_names, scaler=dataset.scaler,
                ))
            except Exception as e:
                logger.error(f"PA-GradInput DNN failed: {e}")

    logger.info(f"Generated {len(results)} PA explanation sets")
    return results, indices


# ---------------------------------------------------------------------------
# CNN explanations (protocol-aware)
# ---------------------------------------------------------------------------

def pa_generate_cnn_explanations(
    results: list[ExplanationResult],
    flat_model: torch.nn.Module,
    wrapper,
    model_name: str,
    X_explain: np.ndarray,
    dataset,
    device: torch.device,
    config,
    checkpoint_dir=None,
) -> None:
    """Generate protocol-aware explanations for a CNN model."""
    ds_name = dataset.dataset_name
    num_gpus = torch.cuda.device_count()

    if num_gpus >= 3:
        # 3+ GPUs: all 4 methods in parallel, each GPU method on its own GPU.
        gpus = [torch.device(f"cuda:{i}") for i in range(3)]
        shap_clone = _clone_model_to_device(flat_model, gpus[0])
        ig_clone = _clone_model_to_device(flat_model, gpus[1])
        dl_clone = _clone_model_to_device(flat_model, gpus[2])
        logger.info(
            f"  {model_name}: SHAP(GPU 0) || LIME(CPU) "
            f"|| IG(GPU 1) || DeepLIFT(GPU 2)"
        )

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                "PA-SHAP": pool.submit(
                    pa_explain_shap_dnn, shap_clone, X_explain,
                    dataset.X_train, dataset.y_train,
                    ds_name, gpus[0], config, checkpoint_dir,
                    dataset.feature_names, dataset.scaler,
                ),
                "PA-LIME": pool.submit(
                    pa_explain_lime, wrapper.predict_proba,
                    X_explain, dataset.X_train, ds_name, model_name, config,
                    checkpoint_dir,
                    feature_names=dataset.feature_names, scaler=dataset.scaler,
                ),
                "PA-IG": pool.submit(
                    pa_explain_ig, ig_clone, X_explain,
                    dataset.X_train, dataset.y_train,
                    ds_name, gpus[1], config, model_name,
                    checkpoint_dir,
                    dataset.feature_names, dataset.scaler,
                ),
                "PA-DeepLIFT": pool.submit(
                    pa_explain_deeplift, dl_clone, X_explain,
                    dataset.X_train, dataset.y_train,
                    ds_name, gpus[2], config, model_name,
                    checkpoint_dir,
                    dataset.feature_names, dataset.scaler,
                ),
            }

        for name, future in futures.items():
            try:
                r = future.result()
                r.model_name = model_name
                results.append(r)
            except Exception as e:
                logger.warning(f"  {name} failed for {model_name}: {e}")

        del shap_clone, ig_clone, dl_clone
        torch.cuda.empty_cache()

    elif num_gpus >= 2:
        # 2 GPUs: SHAP+LIME sequential, then IG(GPU 0) || DeepLIFT(GPU 1)
        try:
            r = pa_explain_shap_dnn(
                flat_model, X_explain, dataset.X_train, dataset.y_train,
                ds_name, device, config, checkpoint_dir=checkpoint_dir,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            r.model_name = model_name
            results.append(r)
        except Exception as e:
            logger.warning(f"  PA-SHAP failed for {model_name}: {e}")

        try:
            r = pa_explain_lime(
                wrapper.predict_proba, X_explain, dataset.X_train, ds_name, model_name, config,
                checkpoint_dir=checkpoint_dir,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            r.model_name = model_name
            results.append(r)
        except Exception as e:
            logger.warning(f"  PA-LIME failed for {model_name}: {e}")

        gpu1 = torch.device("cuda:1")
        dl_clone = _clone_model_to_device(flat_model, gpu1)
        logger.info(f"  Running PA-IG (GPU 0) || PA-DeepLIFT (GPU 1) for {model_name}")

        with ThreadPoolExecutor(max_workers=2) as pool:
            ig_future = pool.submit(
                pa_explain_ig, flat_model, X_explain,
                dataset.X_train, dataset.y_train,
                ds_name, device, config, model_name,
                checkpoint_dir,
                dataset.feature_names, dataset.scaler,
            )
            dl_future = pool.submit(
                pa_explain_deeplift, dl_clone, X_explain,
                dataset.X_train, dataset.y_train,
                ds_name, gpu1, config, model_name,
                checkpoint_dir,
                dataset.feature_names, dataset.scaler,
            )

        try:
            r = ig_future.result()
            r.model_name = model_name
            results.append(r)
        except Exception as e:
            logger.warning(f"  PA-IG failed for {model_name}: {e}")
        try:
            r = dl_future.result()
            r.model_name = model_name
            results.append(r)
        except Exception as e:
            logger.warning(f"  PA-DeepLIFT failed for {model_name}: {e}")

        del dl_clone
        torch.cuda.empty_cache()

    else:
        # 1 GPU: sequential
        for mname, fn, args in [
            ("PA-SHAP", pa_explain_shap_dnn, (
                flat_model, X_explain, dataset.X_train, dataset.y_train,
                ds_name, device, config, checkpoint_dir,
                dataset.feature_names, dataset.scaler)),
            ("PA-LIME", pa_explain_lime, (
                wrapper.predict_proba, X_explain, dataset.X_train, ds_name, model_name, config,
                checkpoint_dir, None, dataset.feature_names, dataset.scaler)),
            ("PA-IG", pa_explain_ig, (
                flat_model, X_explain, dataset.X_train, dataset.y_train,
                ds_name, device, config, model_name, checkpoint_dir,
                dataset.feature_names, dataset.scaler)),
            ("PA-DeepLIFT", pa_explain_deeplift, (
                flat_model, X_explain, dataset.X_train, dataset.y_train,
                ds_name, device, config, model_name, checkpoint_dir,
                dataset.feature_names, dataset.scaler)),
        ]:
            try:
                r = fn(*args)
                r.model_name = model_name
                results.append(r)
            except Exception as e:
                logger.warning(f"  {mname} failed for {model_name}: {e}")

    # PA-GradInput + PA-Occlusion (added for all GPU-count branches; fast).
    try:
        r = pa_explain_gradient_input(
            flat_model, X_explain, dataset.X_train, ds_name, device, config, model_name,
            feature_names=dataset.feature_names, scaler=dataset.scaler,
        )
        r.model_name = model_name
        results.append(r)
    except Exception as e:
        logger.warning(f"  PA-GradInput failed for {model_name}: {e}")
    try:
        r = pa_explain_occlusion(
            wrapper.predict_proba, X_explain, ds_name, model_name, config,
            feature_names=dataset.feature_names, scaler=dataset.scaler,
        )
        r.model_name = model_name
        results.append(r)
    except Exception as e:
        logger.warning(f"  PA-Occlusion failed for {model_name}: {e}")


# ---------------------------------------------------------------------------
# Make explain function for evaluation (protocol-aware)
# ---------------------------------------------------------------------------

def pa_make_explain_fn(
    method_name: str,
    model_type: str,
    dnn_model,
    wrapper,
    dataset,
    device: torch.device,
    config,
    rf_model=None,
):
    """Create a callable explain function for metric evaluation (PA mode)."""
    ds_name = dataset.dataset_name

    if method_name == "SHAP" and model_type in ("DNN", "CNN-LSTM", "CNN-GRU"):
        def fn(X):
            r = pa_explain_shap_dnn(
                dnn_model, X, dataset.X_train, dataset.y_train,
                ds_name, device, config,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            return r.attributions
    elif method_name == "SHAP" and model_type in ("RF", "XGB"):
        def fn(X):
            r = pa_explain_shap_tree(
                rf_model, X, dataset.X_train, dataset.y_train,
                ds_name, config, model_name=model_type,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            return r.attributions
    elif method_name == "LIME":
        def fn(X):
            r = pa_explain_lime(
                wrapper.predict_proba, X, dataset.X_train, ds_name, model_type, config,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            return r.attributions
    elif method_name == "IG":
        def fn(X):
            r = pa_explain_ig(
                dnn_model, X, dataset.X_train, dataset.y_train,
                ds_name, device, config, model_name=model_type,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            return r.attributions
    elif method_name == "DeepLIFT":
        def fn(X):
            r = pa_explain_deeplift(
                dnn_model, X, dataset.X_train, dataset.y_train,
                ds_name, device, config, model_name=model_type,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            return r.attributions
    elif method_name == "GradInput":
        def fn(X):
            r = pa_explain_gradient_input(
                dnn_model, X, dataset.X_train,
                ds_name, device, config, model_name=model_type,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            return r.attributions
    elif method_name == "Occlusion":
        def fn(X):
            r = pa_explain_occlusion(
                wrapper.predict_proba, X, ds_name, model_type, config,
                feature_names=dataset.feature_names, scaler=dataset.scaler,
            )
            return r.attributions
    else:
        raise ValueError(f"Unknown method: {method_name}")

    return fn
