"""Dataset + model loading for experiments/5, reusing exp1 loaders unchanged.

Provides :class:`ModelHandle` (the ``model`` argument every adapter receives) and
``load_bundle`` / ``build_handles`` mirroring ``gen_chilli._build_wrappers`` so the
benchmark runs on the SAME leakage-safe models as the rest of the campaign.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from bench_config import load_exp1_config  # noqa: E402  (adds exp1 to sys.path on import)

# exp1 modules (exp1 dir is on sys.path via config import above).
from data_loader import load_dataset          # noqa: E402
from models import (                           # noqa: E402
    DNNWrapper,
    RFWrapper,
    XGBWrapper,
    load_models,
)

MODEL_RESULT_NAME = {"dnn": "DNN", "rf": "RF", "xgb": "XGB"}


@dataclass
class ModelHandle:
    """What an adapter needs to explain one (dataset, model).

    Attributes:
        name: "DNN" | "RF" | "XGB" | "AE".
        wrapper: object exposing ``predict_proba(X)`` and ``predict(X)`` (None for AE).
        torch_model: base ``nn.Module`` for gradient / AE methods, else None.
        device: torch device for gradient / AE forward passes.
    """

    name: str
    wrapper: object
    torch_model: object
    device: torch.device


def load_bundle(dataset: str):
    """Load a leakage-safe DatasetBundle via the exp1 loader."""
    cfg = load_exp1_config()
    return load_dataset(dataset, cfg.data), cfg


def load_presmote_train(dataset: str, cfg=None) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_train, y_train) with SMOTE DISABLED — the real observed rows only (B3).

    The split/scaler are identical to the SMOTE'd bundle (SMOTE is applied last, appending
    synthetic rows), so this reload yields exactly the pre-SMOTE prefix the augmentation was
    built on.  Used as the TRUSTEE primary distillation pool so its query-validity is fair to
    the method (not depressed by OUR SMOTE artifact).  One extra dataset load per process.
    """
    import copy
    cfg = cfg or load_exp1_config()
    data_cfg = copy.copy(cfg.data)
    data_cfg.apply_smote = False
    b = load_dataset(dataset, data_cfg)
    return np.asarray(b.X_train), np.asarray(b.y_train)


def build_handles(dataset_bundle, cfg, models=("dnn", "rf", "xgb"), device=None) -> dict:
    """Return {ModelHandle.name: ModelHandle} for the requested classifier models."""
    if device is None:
        device = torch.device("cpu")
    want = [m for m in models if m in ("dnn", "rf", "xgb")]
    dnn_model, rf_model, xgb_model, xgb_label_map = load_models(
        cfg.models_dir, dataset_bundle.dataset_name,
        dataset_bundle.X_train.shape[1], dataset_bundle.num_classes,
        cfg.dnn, device, models=want, expected_split_mode=dataset_bundle.split_info.get("split_mode"),
    )
    handles: dict[str, ModelHandle] = {}
    if "dnn" in want and dnn_model is not None:
        handles["DNN"] = ModelHandle(
            "DNN", DNNWrapper(dnn_model, device), dnn_model, device
        )
    if "rf" in want and rf_model is not None:
        handles["RF"] = ModelHandle(
            "RF", RFWrapper(rf_model, num_classes=dataset_bundle.num_classes), None, device
        )
    if "xgb" in want and xgb_model is not None:
        handles["XGB"] = ModelHandle(
            "XGB",
            XGBWrapper(xgb_model, num_classes=dataset_bundle.num_classes,
                       label_map=xgb_label_map),
            None, device,
        )
    return handles
