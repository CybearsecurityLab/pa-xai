"""CHILLI baseline: data-context-aware perturbations (Anwar et al., arXiv:2407.07521).

Faithful from-scratch reimplementation of Algorithm 1 + Eq. 2. Deliberately
schema-blind: CHILLI receives NO DatasetSchema / protocol constraints — its only
context is the training data itself. See docs/CHILLI_IMPL_SPEC.md.

The three arms of the paper (LIME / CHILLI / PA-LIME) differ ONLY in the
neighborhood + weighting; the surrogate is the same weighted Ridge(alpha=1.0) so
surrogate capacity never confounds the comparison.
"""

from __future__ import annotations

import atexit
import logging
import os
import tempfile

import numpy as np
from sklearn.linear_model import Ridge

# Reuse the SAME chunked-predict helper the PA-LIME arm uses so batched model
# invocation (GPU launch + transfer bounds) is identical across arms.  This is a
# pure numpy/list helper — it carries no schema or protocol machinery.
from pa_xai.lime.explainer import _predict_chunked
from pa_xai.core.result import ExplanationResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# C2 (EFFICIENCY_PASS §1): module-level pure workers for the two-phase loky
# ``explain_batch``.  These live at module scope (never bound to the explainer
# instance) so a loky worker NEVER re-pickles the 62 MB proximity pool per task;
# the pool is staged once to an ``np.save`` file and memmapped + module-cached by
# path in each worker.  All farmed work is deterministic pure numpy/sklearn — the
# ONLY stochastic ops (``rng.choice``/``rng.uniform``) stay serial in the parent
# (see ``_explain_batch_loky``), so the attribution stack is BIT-IDENTICAL to the
# serial path for any seed (verified: V-B2 ``np.array_equal``).
# ---------------------------------------------------------------------------
_POOL_MMAP_CACHE: dict[str, np.ndarray] = {}
_STAGED_POOL_PATHS: set[str] = set()


def _chilli_proximity(q: np.ndarray, P: np.ndarray, ranges: np.ndarray,
                      sigma: float) -> np.ndarray:
    """Eq. 2 contextual proximity — the SINGLE definition shared by the instance
    method and the loky workers (so both paths compute byte-identical weights)."""
    q = np.asarray(q, dtype=np.float64)
    dbar = np.mean(np.abs(P - q) / ranges, axis=1)
    return np.exp(-(dbar ** 2) / (sigma ** 2))


def _load_pool_mmap(path: str) -> np.ndarray:
    P = _POOL_MMAP_CACHE.get(path)
    if P is None:
        P = np.load(path, mmap_mode="r")  # float64 round-trips bit-exactly
        _POOL_MMAP_CACHE[path] = P
    return P


def _chilli_proximity_shard(pool_path: str, ranges: np.ndarray, sigma: float,
                            X_shard: np.ndarray) -> list[np.ndarray]:
    """Phase A worker: pi_i = proximity(x_i, pool) over the full pool, per row."""
    pool = _load_pool_mmap(pool_path)
    return [_chilli_proximity(X_shard[j], pool, ranges, sigma)
            for j in range(len(X_shard))]


def _fit_chilli_surrogate(Z, weights, raw_preds, num_samples, class_to_explain,
                          ridge_alpha, feature_names) -> ExplanationResult:
    """Module-level weighted-Ridge fit (no pool) — shared by the instance method
    and the Phase-D loky workers."""
    d = Z.shape[1]
    predicted_class = None
    if raw_preds.ndim == 2:
        if class_to_explain is None:
            class_to_explain = int(np.argmax(raw_preds[0]))
        predicted_class = class_to_explain
        y = raw_preds[:, class_to_explain]
    else:
        y = raw_preds
    surrogate = Ridge(alpha=ridge_alpha)
    surrogate.fit(Z, y, sample_weight=weights)
    r_squared = surrogate.score(Z, y, sample_weight=weights)
    local_prediction = float(surrogate.predict(Z[0:1])[0])
    if feature_names is None:
        feature_names = [f"f{i}" for i in range(d)]
    return ExplanationResult(
        feature_names=list(feature_names),
        attributions=surrogate.coef_,
        method="chilli",
        predicted_class=predicted_class,
        num_samples=num_samples,
        r_squared=float(r_squared),
        intercept=float(surrogate.intercept_),
        local_prediction=local_prediction,
    )


def _chilli_fit_shard(ridge_alpha, neigh_list, w_list, raw_list, num_samples,
                      class_to_explain, feature_names) -> list[ExplanationResult]:
    """Phase D worker: fit a shard of surrogates (deterministic)."""
    return [
        _fit_chilli_surrogate(neigh_list[j], w_list[j], raw_list[j], num_samples,
                              class_to_explain, ridge_alpha, feature_names)
        for j in range(len(neigh_list))
    ]


def _cleanup_staged_pools() -> None:
    for p in list(_STAGED_POOL_PATHS):
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass
        except OSError:
            pass
        _STAGED_POOL_PATHS.discard(p)


atexit.register(_cleanup_staged_pools)


class CHILLIExplainer:
    """Data-context-aware LIME variant (Anwar et al., arXiv:2407.07521).

    Perturbations are convex combinations ``z = x + I*(x' - x)`` between the
    explained instance ``x`` and a real training point ``x'`` drawn with
    probability increasing in the contextual proximity ``pi_x(x')`` (Eq. 2).
    Because every ``z`` lies on a segment between two real points, perturbations
    stay inside the per-feature convex hull of the data and preserve feature
    dependencies that are linear along the segment — the paper's core mechanism
    for on-manifold sampling (vs LIME's independent per-feature Gaussian).

    Deliberately schema-blind: the constructor takes training data ONLY. Wiring a
    DatasetSchema / protocol encoding in would make it a PA-CHILLI hybrid, not the
    published CHILLI (see docs/CHILLI_IMPL_SPEC.md §2.5).

    Args:
        X_train: (M, D) training pool in the model's (scaled) space — the SAME
            information budget the LIME statistics and PA fuzzer distributions use.
        sigma: Eq. 2 locality parameter (single hyperparameter).
        ridge_alpha: Ridge regularization for the weighted linear surrogate.
        categorical_features: "auto" (<= max_categorical_unique unique training
            values => categorical), an explicit list of column indices, or None
            (no rounding).
        max_pool: cap on pool rows; subsampled with default_rng(0) when exceeded.
        max_categorical_unique: "auto" discreteness threshold.
        seed: PRNG seed. None => fresh entropy so the stability metric measures
            true sampling variance (same convention as the LIME arm).
    """

    def __init__(
        self,
        X_train: np.ndarray,
        sigma: float = 0.5,
        ridge_alpha: float = 1.0,
        categorical_features: list[int] | str | None = "auto",
        max_pool: int = 100_000,
        max_categorical_unique: int = 32,
        seed: int | None = None,
    ) -> None:
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")

        pool = np.asarray(X_train, dtype=np.float64)
        if pool.ndim != 2:
            raise ValueError(f"X_train must be 2-D (M, D); got shape {pool.shape}")
        if len(pool) > max_pool:
            sub = np.random.default_rng(0).choice(len(pool), max_pool, replace=False)
            pool = pool[sub]
        self.pool = pool

        # Per-feature normalizer for D_i = |Δ| / range (range := 1 where degenerate).
        self.ranges = pool.max(axis=0) - pool.min(axis=0)
        self.ranges[self.ranges == 0] = 1.0

        # Per-feature [min, max] bounds — used by verification (post-rounding Z is
        # within the training pool's per-feature range).
        self.pool_min = pool.min(axis=0)
        self.pool_max = pool.max(axis=0)

        self.sigma = float(sigma)
        self.ridge_alpha = float(ridge_alpha)
        self.max_categorical_unique = int(max_categorical_unique)

        # Categorical columns -> sorted unique observed values for nearest-value
        # rounding.  Schema-blind by design (§6, A7): using the protocol schema to
        # pick categorical columns would leak PA information into CHILLI.
        self.cat_values: dict[int, np.ndarray] = {}
        d = pool.shape[1]
        if categorical_features is None:
            cat_cols: list[int] = []
        elif isinstance(categorical_features, str):
            if categorical_features != "auto":
                raise ValueError(
                    f"categorical_features str must be 'auto', got {categorical_features!r}"
                )
            cat_cols = [
                j for j in range(d)
                if len(np.unique(pool[:, j])) <= self.max_categorical_unique
            ]
        else:
            cat_cols = list(categorical_features)
        for j in cat_cols:
            self.cat_values[j] = np.sort(np.unique(pool[:, j]))

        self.rng = np.random.default_rng(seed)

    # -- Eq. 2 contextual proximity ----------------------------------------
    def _proximity(self, q: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Eq. 2: pi_q(P_j) for each row of P (vectorized).

        dbar_j = mean_i |P[j, i] - q[i]| / ranges[i]
        return exp(-(dbar ** 2) / sigma ** 2)
        """
        return _chilli_proximity(q, P, self.ranges, self.sigma)

    # -- categorical rounding ----------------------------------------------
    @staticmethod
    def _round_to_allowed(values: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        """Round each value to the nearest entry of the sorted 1-D ``allowed``."""
        if len(allowed) == 1:
            return np.full_like(values, allowed[0])
        pos = np.searchsorted(allowed, values)
        pos = np.clip(pos, 1, len(allowed) - 1)
        left = allowed[pos - 1]
        right = allowed[pos]
        nearer_right = np.abs(values - right) <= np.abs(values - left)
        return np.where(nearer_right, right, left)

    # -- Algorithm 1 -------------------------------------------------------
    def generate_neighborhood(
        self,
        x_row: np.ndarray,
        num_samples: int,
        rng=None,
        return_debug: bool = False,
        precomputed_pi: np.ndarray | None = None,
    ):
        """Algorithm 1. Returns (Z, weights).

        Z shape (num_samples, D) with ``Z[0] == x_row`` (query row pinned first —
        SAME convention as DomainConstraintFuzzer.generate, so every downstream
        consumer of row-0-is-the-query keeps working); weights shape (num_samples,)
        = pi_x(z_j) with ``weights[0] == 1.0``.

        When ``return_debug`` is True, also returns ``(idx, I)`` — the sampled
        endpoint indices and interpolation coefficients (V1 hull check).
        """
        rng = self.rng if rng is None else rng
        x_row = np.asarray(x_row, dtype=np.float64)
        m = len(self.pool)
        n_pert = num_samples - 1

        # 1-2. Proximity-weighted endpoint selection distribution (Alg. 1 lines 1-4).
        # ``precomputed_pi`` (C2) lets the two-phase loky path supply pi computed in
        # a worker; it is byte-identical to this call (same _chilli_proximity, same
        # float64 pool), so the rng draws below are unchanged.
        pi = self._proximity(x_row, self.pool) if precomputed_pi is None else precomputed_pi
        s = pi.sum()
        if np.isfinite(s) and s > 0:
            probs = pi / s
        else:
            probs = np.full(m, 1.0 / m)

        if n_pert > 0:
            idx = rng.choice(m, size=n_pert, replace=True, p=probs)
            # 3a. ONE shared I per perturbation, applied to every feature (Alg. 1
            # lines 6-9) — per-feature I would destroy dependency preservation.
            I = rng.uniform(0.0, 1.0, size=(n_pert, 1))
            Z1 = x_row + I * (self.pool[idx] - x_row)
            # 3d. Categorical features -> nearest observed value.
            for j, allowed in self.cat_values.items():
                Z1[:, j] = self._round_to_allowed(Z1[:, j], allowed)
            Z = np.vstack([x_row[None, :], Z1])
        else:
            idx = np.empty(0, dtype=np.intp)
            I = np.empty((0, 1))
            Z = x_row[None, :].copy()

        w = self._proximity(x_row, Z)  # w[0] = exp(0) = 1

        if return_debug:
            return Z, w, idx, I
        return Z, w

    # -- surrogate ---------------------------------------------------------
    def _fit_surrogate(
        self,
        Z: np.ndarray,
        weights: np.ndarray,
        raw_preds: np.ndarray,
        num_samples: int,
        class_to_explain: int | None,
        feature_names: list[str] | None = None,
    ) -> ExplanationResult:
        """Fit the weighted Ridge surrogate on (Z, y, weights).

        Full-matrix fit ALWAYS — CHILLI has no schema and does NO impossible-index
        masking (that is exactly the PA machinery CHILLI must not have). Weights
        come from Eq. 2 (computed in generate_neighborhood), NOT LIME's Euclidean
        RBF — do NOT recompute distances here.
        """
        return _fit_chilli_surrogate(
            Z, weights, raw_preds, num_samples, class_to_explain,
            self.ridge_alpha, feature_names,
        )

    def explain_instance(
        self,
        x_row: np.ndarray,
        predict_fn,
        num_samples: int = 2000,
        class_to_explain: int | None = None,
        feature_names: list[str] | None = None,
    ) -> ExplanationResult:
        """Explain a single instance: generate -> predict -> weighted Ridge."""
        Z, w = self.generate_neighborhood(x_row, num_samples)
        raw_preds = predict_fn(Z)
        return self._fit_surrogate(
            Z, w, raw_preds, num_samples, class_to_explain, feature_names,
        )

    def _staged_pool_path(self) -> str:
        """Stage ``self.pool`` to an ``np.save`` file ONCE so loky workers memmap it
        by path instead of re-pickling 62 MB per task.  float64 round-trips exactly,
        so the memmapped pool is byte-identical to ``self.pool``."""
        p = getattr(self, "_pool_path", None)
        if p is not None and os.path.exists(p):
            return p
        scratch = os.environ.get("PA_XAI_SCRATCH")
        fd, path = tempfile.mkstemp(
            suffix="_chilli_pool.npy", dir=scratch if scratch else None
        )
        os.close(fd)
        np.save(path, self.pool)  # suffix ends in .npy -> np.save writes exactly here
        self._pool_path = path
        _STAGED_POOL_PATHS.add(path)
        return path

    def explain_batch(
        self,
        X_rows: np.ndarray,
        predict_fn,
        num_samples: int = 2000,
        class_to_explain: int | None = None,
        predict_batch_size: int | None = 32768,
        feature_names: list[str] | None = None,
        n_jobs: int | None = None,
    ) -> list[ExplanationResult]:
        """Explain K instances with a SINGLE chunked predict_fn call.

        With ``n_jobs`` > 1 the two deterministic hot phases — the O(M*D)
        proximity over the 100k pool and the weighted-Ridge fits — run across loky
        worker processes (C2), while EVERY ``rng`` draw stays serial in this parent
        process, so the attribution stack is bit-identical to the serial path for
        any seed.  ``n_jobs`` None/<=1 keeps the original serial path unchanged.
        Returns one ExplanationResult per input row, in input order.
        """
        X_rows = np.asarray(X_rows)
        k = len(X_rows)

        if n_jobs and n_jobs > 1 and k > 1:
            import pickle
            from joblib.externals.loky.process_executor import (
                BrokenProcessPool,
                TerminatedWorkerError,
            )
            try:
                return self._explain_batch_loky(
                    X_rows, predict_fn, num_samples, class_to_explain,
                    predict_batch_size, feature_names, n_jobs,
                )
            except (pickle.PicklingError, BrokenProcessPool,
                    TerminatedWorkerError, ImportError, OSError, TypeError) as exc:
                logger.warning(
                    "CHILLI loky path failed (%s: %s); falling back to serial.",
                    type(exc).__name__, exc,
                )
                # fall through to the serial path (byte-identical result)

        neighborhoods, weights = [], []
        for i in range(k):
            Z_i, w_i = self.generate_neighborhood(X_rows[i], num_samples)
            neighborhoods.append(Z_i)
            weights.append(w_i)

        stacked = np.concatenate(neighborhoods, axis=0)
        raw_all = _predict_chunked(predict_fn, stacked, predict_batch_size)

        results = []
        for i in range(k):
            raw = raw_all[i * num_samples:(i + 1) * num_samples]
            results.append(self._fit_surrogate(
                neighborhoods[i], weights[i], raw, num_samples,
                class_to_explain, feature_names,
            ))
        return results

    def _explain_batch_loky(
        self,
        X_rows: np.ndarray,
        predict_fn,
        num_samples: int,
        class_to_explain: int | None,
        predict_batch_size: int | None,
        feature_names: list[str] | None,
        n_jobs: int,
    ) -> list[ExplanationResult]:
        """Two-phase batched CHILLI on the shared loky pool (C2, bit-identical).

        Phase A (parallel): pi_i = proximity(x_i, pool) over the 100k pool.
        Phase B (parent, SERIAL): endpoint draws + neighborhood build — the ONLY
          rng-consuming step, in input order, reusing ``generate_neighborhood``
          verbatim with the worker-computed pi (identical draw stream to serial).
        Phase C (parent): a SINGLE chunked predict (predict_fn never pickled).
        Phase D (parallel): weighted-Ridge surrogate fits.
        """
        from pa_xai.core.parallel import get_pa_executor

        k = len(X_rows)
        pool_path = self._staged_pool_path()
        ex = get_pa_executor()
        n_shards = min(n_jobs, k)
        shards = [s for s in np.array_split(np.arange(k), n_shards) if len(s)]

        # Phase A: parallel proximity over the full pool (workers memmap the pool).
        piA_futs = [
            ex.submit(_chilli_proximity_shard, pool_path, self.ranges, self.sigma,
                      X_rows[s])
            for s in shards
        ]
        shard_pi = [f.result() for f in piA_futs]
        pi_list = [pi for shard in shard_pi for pi in shard]  # input order

        # Phase B: SERIAL in the parent — reuse generate_neighborhood verbatim so
        # the rng.choice/rng.uniform stream is byte-identical to the serial path.
        neighborhoods, weights = [], []
        for i in range(k):
            Z_i, w_i = self.generate_neighborhood(
                X_rows[i], num_samples, precomputed_pi=pi_list[i],
            )
            neighborhoods.append(Z_i)
            weights.append(w_i)

        # Phase C: single batched predict in the PARENT (predict_fn never pickled).
        stacked = np.concatenate(neighborhoods, axis=0)
        raw_all = _predict_chunked(predict_fn, stacked, predict_batch_size)

        # Phase D: parallel surrogate fits (slice prediction views in the parent).
        fit_futs = []
        for s in shards:
            neigh_list = [neighborhoods[i] for i in s]
            w_list = [weights[i] for i in s]
            raw_list = [raw_all[i * num_samples:(i + 1) * num_samples] for i in s]
            fit_futs.append(ex.submit(
                _chilli_fit_shard, self.ridge_alpha, neigh_list, w_list, raw_list,
                num_samples, class_to_explain, feature_names,
            ))
        return [r for f in fit_futs for r in f.result()]


def select_chilli_sigma(
    X_train: np.ndarray,
    X_probe: np.ndarray,
    predict_fn,
    grid=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0),
    num_samples: int = 2000,
    seed: int = 42,
) -> tuple[float, dict]:
    """Select sigma by best mean weighted proxy R^2 on the probe instances.

    Implements the paper's own "proxy model with the lowest error is selected"
    (§2.4) + §5.4 empirical sigma exploration, in CHILLI's favor. R^2 is the
    complement of the paper's proxy-error criterion. Deterministic: a fixed seed
    for the explainer rng so the sweep compares sigmas, not sampling noise.

    Returns (best_sigma, {sigma: mean_r2}).
    """
    probe = np.asarray(X_probe)
    scores: dict[float, float] = {}
    for sigma in grid:
        explainer = CHILLIExplainer(X_train, sigma=float(sigma), seed=seed)
        results = explainer.explain_batch(probe, predict_fn, num_samples=num_samples)
        r2s = [
            r.r_squared for r in results
            if r.r_squared is not None and np.isfinite(r.r_squared)
        ]
        scores[float(sigma)] = float(np.mean(r2s)) if r2s else float("-inf")
    best = max(scores, key=scores.get)
    return best, scores
