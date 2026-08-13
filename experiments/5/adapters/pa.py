"""PA-XAI adapters — in-repo "free rows" (spec §2.1).

Thin wrappers over ``experiments/1/pa_explainers.py`` on the benchmark indices.  All four
variants carry ``guarantee="proof"`` (the enforcer's protocol-gated zeroing + the exact-zero
theorem, docs/FULL_PA_GUARANTEE_PLAN.md) and ``provenance="in-repo"``.

QueryTap capture:
  * PA-LIME / PA-SHAP: the batched predict runs in the PARENT process (pa_explainers keeps
    a GPU-backed predict_fn out of the loky shards), so routing ``query_tap`` as the
    predict function captures the actual neighborhoods.
  * PA-IG / PA-DeepLIFT: gradient methods; per-instance integration-path capture needs an
    explainer hook not exposed by the current pa_explainers entry points.  These adapters
    return attributions + the guarantee/impossible-mass cells (structurally exact-zero);
    path-point capture is flagged deferred to the scored run in ``extras``.
"""

from __future__ import annotations

import numpy as np

from bench_config import load_exp1_config
from adapters.base import AdapterOutput

# B5: the PA prereg promises reference-validity ~1.0 from protocol-matched prototypes, but
# pa_explainers does not yet SURFACE the prototype vectors (ExplanationResult carries only
# attributions).  Until that hook lands (deferred, same task as PA-IG/PA-DeepLIFT path
# capture), the reference cell is HONESTLY n/a with this reason — never a silently-empty
# promised cell.  The exact-zero GUARANTEE ("proof") is structural and independent of it.


class PALimeAdapter:
    name = "PA-LIME"
    family = "perturbation"
    supported_models = frozenset({"DNN", "RF", "XGB"})

    def explain(self, model, bundle, indices, seed, query_tap):
        from pa_explainers import pa_explain_lime
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]
        r = pa_explain_lime(
            query_tap, X, bundle.X_train, bundle.dataset_name, model.name, cfg,
            feature_names=list(bundle.feature_names), scaler=bundle.scaler,
        )
        return AdapterOutput(
            attributions=r.attributions, attr_semantics="additive", references=None,
            per_sample_ms=r.time_per_sample_ms, locality="per-flow",
            model_access="black-box", guarantee="proof", provenance="in-repo",
            query_semantics="perturbation",
            extras={"reference_na_reason":
                    "a local surrogate is fitted to a neighborhood and has no reference point"},
        )


class PAShapAdapter:
    name = "PA-SHAP"
    family = "perturbation"
    supported_models = frozenset({"DNN", "RF", "XGB"})

    def explain(self, model, bundle, indices, seed, query_tap):
        from pa_explainers import pa_explain_shap_dnn, pa_explain_shap_tree
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]
        if model.name in ("RF", "XGB"):
            r = pa_explain_shap_tree(
                model.wrapper.model, X, bundle.X_train, bundle.y_train,
                bundle.dataset_name, cfg, model_name=model.name,
                feature_names=list(bundle.feature_names), scaler=bundle.scaler,
            )
            access = "black-box"
        else:
            r = pa_explain_shap_dnn(
                model.torch_model, X, bundle.X_train, bundle.y_train,
                bundle.dataset_name, model.device, cfg,
                feature_names=list(bundle.feature_names), scaler=bundle.scaler,
            )
            access = "gradient"
        return AdapterOutput(
            attributions=r.attributions, attr_semantics="additive",
            references=(bundle.scaler.inverse_transform(
                np.asarray(r.references, dtype=np.float64))
                if r.references is not None else None),
            per_sample_ms=r.time_per_sample_ms, locality="per-flow",
            model_access=access, guarantee="proof", provenance="in-repo",
            query_semantics="none",
            extras={"reference_kind": "enforced per-protocol benign background",
                    "n_reference_rows": (0 if r.references is None else int(len(r.references))),
                    "query_na_reason":
                        "interventional TreeSHAP computes expectations by tree traversal and "
                        "evaluates the model only at the flow and its reference rows; those "
                        "rows are scored under reference validity"},
        )


class PAIGAdapter:
    name = "PA-IG"
    family = "gradient"
    supported_models = frozenset({"DNN"})

    def explain(self, model, bundle, indices, seed, query_tap):
        from pa_explainers import pa_explain_ig
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]
        capture = getattr(query_tap, "capacity", 0) > 1
        r = pa_explain_ig(
            model.torch_model, X, bundle.X_train, bundle.y_train,
            bundle.dataset_name, model.device, cfg, model_name=model.name,
            feature_names=list(bundle.feature_names), scaler=bundle.scaler,
            path_tap=(query_tap.log_raw_points if capture else None),
        )
        return AdapterOutput(
            attributions=r.attributions, attr_semantics="additive",
            references=(bundle.scaler.inverse_transform(
                np.asarray(r.references, dtype=np.float64))
                if r.references is not None else None),
            per_sample_ms=r.time_per_sample_ms, locality="per-flow",
            model_access="gradient", guarantee="proof", provenance="in-repo",
            query_semantics="trajectory",
            extras={"path_mode": getattr(cfg, "ig_path_mode", "manifold"),
                    "path_capture": ("integration-path points, "
                                     f"{getattr(cfg, 'ig_path_mode', 'manifold')} path, "
                                     f"{cfg.ig_n_steps} steps" if capture else "off (latency pass)"),
                    "reference_kind": "protocol-matched decision-boundary prototype"},
        )


class PADeepLiftAdapter:
    name = "PA-DeepLIFT"
    family = "gradient"
    supported_models = frozenset({"DNN"})

    def explain(self, model, bundle, indices, seed, query_tap):
        from pa_explainers import pa_explain_deeplift
        cfg = load_exp1_config().explainer
        X = bundle.X_test[indices]
        r = pa_explain_deeplift(
            model.torch_model, X, bundle.X_train, bundle.y_train,
            bundle.dataset_name, model.device, cfg, model_name=model.name,
            feature_names=list(bundle.feature_names), scaler=bundle.scaler,
        )
        return AdapterOutput(
            attributions=r.attributions, attr_semantics="additive",
            references=(bundle.scaler.inverse_transform(
                np.asarray(r.references, dtype=np.float64))
                if r.references is not None else None),
            per_sample_ms=r.time_per_sample_ms, locality="per-flow",
            model_access="gradient", guarantee="proof", provenance="in-repo",
            query_semantics="none",
            extras={"reference_kind": "protocol-matched decision-boundary prototype",
                    "query_na_reason":
                        "a two-point method evaluates the model only at the flow and its "
                        "reference; there is no trajectory to score"},
        )
