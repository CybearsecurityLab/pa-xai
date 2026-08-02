"""TRUSTEE adapter — global decision-tree surrogate distillation (spec §2.5).

Jacobs et al., CCS'22 (doi 10.1145/3548606.3560609).  Uses the VENDORED trustee core
(``experiments/5/vendor/trustee``; pandas<2 pin relaxed, compat-tested under sklearn 1.8).
A ``ClassificationTrustee`` distils a DecisionTree "student" from the black-box "expert" via
a teacher-student loop on REAL training data pseudo-labeled by the expert.

Native-output mismatch + OUR mapping (disclosed as such, spec §2.5): TRUSTEE has no
per-instance attribution.  The comparable per-instance quantity is the root-to-leaf
decision path of the PRUNED surrogate for flow x (spec §2.5 — top-k pruned DT), via the
stock sklearn API:

    attributions[j] = sum over path nodes splitting on feature j of that node's
                      weighted impurity decrease   (fallback: split count on j)

``attr_semantics="path-count"`` — the scorer treats these as RANK-ONLY (top-10 impossible
rate, path-impossible mass, RRA@15 valid; magnitude-weighted mass + Pearson-faithfulness
printed for context only).

Distillation pool (B3 fairness): TRUSTEE-the-method distills on REAL observed traffic, so the
PRIMARY cell distills on the UN-SMOTE'd real training rows (``real_pool``).  Our default
``bundle.X_train`` is post-SMOTE (synthetic rows appended by ``_apply_smote_batched``); distilling
on it mixes synthetic traffic and depresses query validity — that is OUR pipeline artifact, not
TRUSTEE's.  The runner passes ``real_pool``; the SMOTE-pool run is kept as a disclosed SECONDARY
finding (surrogates distilled on augmented sets inherit the augmentation's invalidity).

Query validity: the distillation queries are REAL flows, so query validity is expected to
TIE the real-data ceiling (§1.5) — pre-registered as a credited tie (the cost is globality,
``locality="global-surrogate"``).  The tap records the pseudo-label queries (real rows).

Latency reported two-part: one-time ``distill_s`` + per-instance path-walk ``per_sample_ms``.
"""

from __future__ import annotations

import time

import numpy as np

from bench_config import load_exp1_config, BenchmarkConfig
from adapters.base import AdapterOutput


class _TappedExpert:
    """Expose ``.predict`` routing the distillation pseudo-label queries through the tap."""

    def __init__(self, wrapper, tap):
        self.wrapper = wrapper
        self.tap = tap

    def predict(self, X):
        arr = X.values if hasattr(X, "values") else np.asarray(X)
        self.tap.log_path_points(arr)          # distill queries = real rows (query validity)
        return self.wrapper.predict(arr)


def path_attributions(dt, X: np.ndarray, n_features: int) -> np.ndarray:
    """OUR per-instance mapping: weighted-impurity-decrease along the decision path.

    Falls back to split-count on a feature when the path's total impurity decrease is 0
    (degenerate/constant paths), so every row gets a defined rank vector.
    """
    tree = dt.tree_
    feat = tree.feature
    imp = tree.impurity
    wns = tree.weighted_n_node_samples
    cl, cr = tree.children_left, tree.children_right
    total_w = wns[0] if wns[0] > 0 else 1.0

    node_ind = dt.decision_path(np.asarray(X, dtype=np.float32))
    attrs = np.zeros((len(X), n_features), dtype=np.float64)
    counts = np.zeros((len(X), n_features), dtype=np.float64)
    for i in range(len(X)):
        nodes = node_ind.indices[node_ind.indptr[i] : node_ind.indptr[i + 1]]
        for node in nodes:
            f = feat[node]
            if f < 0:
                continue  # leaf
            left, right = cl[node], cr[node]
            dec = (wns[node] * imp[node]
                   - wns[left] * imp[left]
                   - wns[right] * imp[right]) / total_w
            attrs[i, f] += max(dec, 0.0)
            counts[i, f] += 1.0
    # fallback for degenerate rows
    zero_rows = attrs.sum(axis=1) == 0
    attrs[zero_rows] = counts[zero_rows]
    return attrs


class TrusteeAdapter:
    name = "TRUSTEE"
    family = "surrogate"
    supported_models = frozenset({"DNN", "RF", "XGB"})

    def explain(self, model, bundle, indices, seed, query_tap, fit_pool_size: int | None = None,
                params=None, real_pool: tuple | None = None):
        import trustee  # vendored
        params = params or BenchmarkConfig().trustee
        _ = load_exp1_config()  # ensures exp1 modules resolvable (parity with other adapters)

        # Distillation pool (B3): PRIMARY = un-SMOTE'd real rows (``real_pool``); fall back to
        # the post-SMOTE bundle.X_train (disclosed SECONDARY / smoke default).
        if real_pool is not None:
            pool_X, pool_y = np.asarray(real_pool[0]), np.asarray(real_pool[1])
            pool_kind = "real-unsmote"
        else:
            pool_X, pool_y = np.asarray(bundle.X_train), np.asarray(bundle.y_train)
            pool_kind = "smote-augmented (secondary/fallback)"
        rng = np.random.default_rng(seed)
        need = fit_pool_size or max(3000, int(np.ceil(params.num_samples / params.train_size)) + 500)
        n_pool = min(len(pool_X), need)
        pool_idx = rng.choice(len(pool_X), size=n_pool, replace=False)
        X_pool = np.asarray(pool_X[pool_idx], dtype=np.float32)
        y_pool = np.asarray(pool_y[pool_idx])

        expert = _TappedExpert(model.wrapper, query_tap)
        t = trustee.ClassificationTrustee(expert=expert)
        np.random.seed(seed)  # trustee uses global np.random internally
        t0 = time.time()
        t.fit(
            X_pool, y_pool,
            top_k=params.top_k, num_iter=params.num_iter,
            num_stability_iter=params.num_stability_iter,
            num_samples=params.num_samples, train_size=params.train_size,
            predict_method_name="predict", optimization="fidelity", verbose=False,
        )
        dt, pruned_dt, agreement, reward = t.explain(top_k=params.top_k)
        distill_s = time.time() - t0

        X = np.asarray(bundle.X_test[indices], dtype=np.float32)
        n_features = bundle.X_train.shape[1]
        t1 = time.time()
        # Spec §2.5: walk the PRUNED surrogate (top-k pruned DT), not the unpruned dt.
        attrs = path_attributions(pruned_dt, X, n_features)
        walk_s = time.time() - t1

        return AdapterOutput(
            attributions=attrs,
            attr_semantics="path-count",
            references=None,               # no reference -> reference validity n/a
            per_sample_ms=(walk_s / len(X)) * 1000.0,
            locality="global-surrogate",
            model_access="black-box",
            guarantee="none",
            provenance="public-code",
            query_semantics="distill",
            extras={
                "fidelity_reward": float(reward),      # weighted F1 student-vs-expert
                "mean_agreement": float(agreement),    # stability across iters
                "distill_s": float(distill_s),         # one-time cost (latency part 1)
                "surrogate_depth": int(dt.get_depth()),
                "surrogate_leaves": int(dt.get_n_leaves()),
                "pruned_depth": int(pruned_dt.get_depth()),
                "pruned_leaves": int(pruned_dt.get_n_leaves()),
                "path_walked": "pruned surrogate (spec §2.5)",
                "distill_pool_kind": pool_kind,
                "n_distill_pool": int(n_pool),
                "mapping": "our-construction: weighted-impurity-decrease along PRUNED decision path",
                "vendored": "trustee-1.1.6 (GPL-3.0), pandas<2 pin relaxed",
            },
        )
