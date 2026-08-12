"""Protocol-Aware XAI explainers for Experiment 2 robustness evaluation.

Wraps pa_xai explainer classes into the fn(X) -> np.ndarray interface
that robustness.py expects. Each function returns a closure that generates
attributions for a batch of samples.
"""

import copy
import logging
import os

import numpy as np
import torch
from sklearn.utils.parallel import Parallel, delayed

logger = logging.getLogger(__name__)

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

    Mirrors experiments/1/pa_explainers.py: name alignment maps constraints onto
    reordered / one-hot-expanded columns instead of trusting positional index and
    drops constraints whose features are absent from the data.  Falls back to the
    raw built-in schema when feature_names is None.
    """
    schema = _get_schema(dataset_name)
    if feature_names is None:
        return schema
    from pa_xai.core.alignment import align_schema
    return align_schema(schema, feature_names)


def _clone_model(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """Deep-copy a model to avoid Captum hook conflicts."""
    base = model.module if isinstance(model, torch.nn.DataParallel) else model
    cloned = copy.deepcopy(base)
    cloned.to(device)
    cloned.eval()
    return cloned


def make_pa_explain_fn(
    method: str,
    dnn_model: torch.nn.Module,
    dnn_wrapper,
    dataset,
    device: torch.device,
    config,
):
    """Create a PA explain function for robustness evaluation.

    Args:
        method: One of "PA-SHAP", "PA-LIME", "PA-IG", "PA-DeepLIFT".
        dnn_model: Trained DNN (NIDSNet) model.
        dnn_wrapper: DNNWrapper with predict_proba method.
        dataset: DatasetBundle with X_train, y_train, dataset_name.
        device: Torch device.
        config: Experiment2Config (uses config.robustness sub-config).

    Returns:
        callable(X: np.ndarray) -> np.ndarray of shape (n_samples, n_features)

    Raises:
        ValueError: If dataset has no pa_xai schema or method is unknown.
    """
    ds_name = dataset.dataset_name
    if ds_name not in DATASET_SCHEMA_MAP:
        raise ValueError(
            f"No pa_xai schema for '{ds_name}'. Cannot create PA explainer."
        )

    rob_cfg = config.robustness

    if method == "PA-SHAP":
        return _make_pa_shap_fn(
            dnn_model, dataset, device, rob_cfg
        )
    elif method == "PA-LIME":
        return _make_pa_lime_fn(
            dnn_wrapper, dataset, rob_cfg
        )
    elif method == "PA-IG":
        return _make_pa_ig_fn(
            dnn_model, dataset, device, rob_cfg
        )
    elif method == "PA-DeepLIFT":
        return _make_pa_deeplift_fn(
            dnn_model, dataset, device
        )
    else:
        raise ValueError(f"Unknown PA method: {method}")


def _make_pa_shap_fn(dnn_model, dataset, device, rob_cfg):
    from pa_xai import ProtocolAwareSHAP
    from pa_xai.core.alignment import tcp_label_value_for
    from pa_xai.core.schemas import TCP_PROTOCOL_INT

    schema = _aligned_schema(dataset.dataset_name, dataset.feature_names)
    # Clone model to avoid Captum/SHAP hook conflicts with other methods
    base_model = _clone_model(dnn_model, device)

    # X_train / X are MinMax-scaled (model space); pass the scaler so protocol
    # enforcement rounds-trips to RAW units.  tcp_label_value=0 for string-encoded
    # protocols (NSL-KDD), else default 6.
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    explainer = ProtocolAwareSHAP(
        schema, base_model, dataset.X_train, dataset.y_train,
        backend="deep", n_background=rob_cfg.shap_background_samples,
        tcp_label_value=tcp_label_value,
        scaler=dataset.scaler,
    )

    def fn(X: np.ndarray) -> np.ndarray:
        all_attrs = []
        for i in range(len(X)):
            result = explainer.explain_instance(X[i])
            all_attrs.append(result.attributions)
        return np.stack(all_attrs, axis=0)

    return fn


def _make_pa_lime_fn(dnn_wrapper, dataset, rob_cfg):
    from pa_xai import ProtocolAwareLIME

    schema = _get_schema(dataset.dataset_name)
    explainer = ProtocolAwareLIME(schema, X_train=dataset.X_train)

    total_cpus = os.cpu_count() or 1
    n_jobs = max(1, int(total_cpus * 0.9))

    def fn(X: np.ndarray) -> np.ndarray:
        def _explain_one(i):
            r = explainer.explain_instance(
                X[i], dnn_wrapper.predict_proba,
                num_samples=rob_cfg.lime_num_samples,
            )
            return r.attributions

        results = Parallel(n_jobs=n_jobs, backend="threading", verbose=0)(
            delayed(_explain_one)(i) for i in range(len(X))
        )
        return np.stack(results, axis=0)

    return fn


def _make_pa_ig_fn(dnn_model, dataset, device, rob_cfg):
    from pa_xai import ProtocolAwareIG
    from pa_xai.core.alignment import tcp_label_value_for
    from pa_xai.core.schemas import TCP_PROTOCOL_INT

    schema = _aligned_schema(dataset.dataset_name, dataset.feature_names)
    # Clone model to avoid Captum hook conflicts with other methods
    model_clone = _clone_model(dnn_model, device)

    # scaler round-trips the protocol column to RAW units so baseline-hardening
    # picks the correct impossible-index set; tcp_label_value=0 for string schemas.
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    explainer = ProtocolAwareIG(
        schema, model_clone, dataset.X_train,
        scaler=dataset.scaler,
        tcp_label_value=tcp_label_value,
    )

    def fn(X: np.ndarray) -> np.ndarray:
        all_attrs = []
        for i in range(len(X)):
            result = explainer.explain_instance(
                X[i].astype(np.float32),
                n_steps=rob_cfg.ig_n_steps,
            )
            all_attrs.append(result.attributions)
        return np.stack(all_attrs, axis=0)

    return fn


def _make_pa_deeplift_fn(dnn_model, dataset, device):
    from pa_xai import ProtocolAwareDeepLIFT
    from pa_xai.core.alignment import tcp_label_value_for
    from pa_xai.core.schemas import TCP_PROTOCOL_INT

    schema = _aligned_schema(dataset.dataset_name, dataset.feature_names)
    # Clone model to avoid Captum hook conflicts with other methods
    model_clone = _clone_model(dnn_model, device)

    # scaler round-trips the protocol column to RAW units for baseline-hardening;
    # tcp_label_value=0 for string-encoded protocols (NSL-KDD), else default 6.
    tlv = tcp_label_value_for(schema)
    tcp_label_value = TCP_PROTOCOL_INT if tlv is None else tlv
    explainer = ProtocolAwareDeepLIFT(
        schema, model_clone, dataset.X_train,
        scaler=dataset.scaler,
        tcp_label_value=tcp_label_value,
    )

    def fn(X: np.ndarray) -> np.ndarray:
        all_attrs = []
        for i in range(len(X)):
            result = explainer.explain_instance(
                X[i].astype(np.float32),
            )
            all_attrs.append(result.attributions)
        return np.stack(all_attrs, axis=0)

    return fn
