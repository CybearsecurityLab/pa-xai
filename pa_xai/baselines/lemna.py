"""LEMNA (Guo et al., CCS 2018) for tabular NIDS flow features.

LEMNA explains a security classifier by fitting a *mixture regression model with
a fused lasso penalty* to a locally perturbed sample set, rather than the single
locally linear surrogate LIME uses.  The mixture captures a piecewise-linear
local boundary and the fused lasso couples adjacent features, both of which the
paper motivates by the observation that generic perturbation-based explainers
misbehave on security data.

Two implementation notes, stated because they bear on what the benchmark
measures:

* **The neighborhood is reproduced exactly.**  The released reference code
  (``lemna/code/lemna_beta.py`` in the authors' repository) builds each perturbed
  row by drawing a size $s$ uniformly from $[1, d-1]$, choosing $s$ features
  without replacement, and setting them to zero.  That masking scheme, not a
  Gaussian cloud, is what this class generates, and it is what the query-validity
  measurement scores.  It matters for the result: masking to zero preserves
  integrality and non-negativity, which independent Gaussian noise destroys.
* **The penalty weights are re-tuned, not copied.**  The reference reads
  coefficients at ``lambda = sqrt(n log p)`` with no l1 term, a value that suits
  its token-valued design matrix (1..257) and not min-max-scaled flow features,
  so the weights here are set for this scale and reported in the run's extras.
* **The estimator is reimplemented.**  The reference implementation calls R's
  ``genlasso::fusedlasso1d`` through rpy2 under Python 2.7.  This is a NumPy
  reimplementation of the same objective (ADMM for the fused lasso, EM for the
  mixture), so results are equivalent in formulation but not bit-identical to the
  authors' code.  The released beta script fits a single fused-lasso component;
  the paper's method, implemented here, fits a mixture.

LEMNA receives no protocol schema.  It is a domain-blind baseline.
"""

from __future__ import annotations

import numpy as np


def _soft_threshold(x: np.ndarray, t: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def fused_lasso(
    X: np.ndarray,
    y: np.ndarray,
    lam_fused: float = 0.1,
    lam_l1: float = 0.01,
    rho: float = 1.0,
    n_iter: int = 60,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Minimise ``0.5||W(y - Xb)||^2 + lam_l1||b||_1 + lam_fused||Db||_1`` by ADMM.

    ``D`` is the first-difference operator, which is what makes this the *fused*
    lasso: it penalises differences between adjacent coefficients, coupling
    neighbouring features instead of treating them independently.

    Args:
        X: (n, d) design matrix of perturbed samples.
        y: (n,) model responses.
        lam_fused: weight on the adjacent-difference penalty.
        lam_l1: weight on the sparsity penalty.
        rho: ADMM step size.
        n_iter: iterations; the objective is convex, so this is a budget not a
            convergence criterion.
        weights: optional (n,) sample weights.

    Returns:
        (d,) coefficient vector.
    """
    n, d = X.shape
    if weights is not None:
        w = np.sqrt(np.maximum(weights, 0.0))[:, None]
        X = X * w
        y = y * w[:, 0]

    # Both penalties go into the SPLIT variable. Soft-thresholding ``b`` straight
    # after the exact ridge update is not a valid prox step for the composite
    # objective: it converges, but to the wrong fixed point (measured 27% to 49%
    # above the true optimum at the default penalties, and over 380% at larger
    # ones, unchanged by iteration count). Stacking the identity under the
    # difference operator and thresholding each block at its own penalty solves
    # the objective this function documents.
    D = np.zeros((max(d - 1, 1), d))
    for j in range(d - 1):
        D[j, j] = -1.0
        D[j, j + 1] = 1.0
    D_aug = np.vstack([D, np.eye(d)])
    thresholds = np.concatenate([
        np.full(D.shape[0], lam_fused),
        np.full(d, lam_l1),
    ]) / max(rho, 1e-12)

    XtX = X.T @ X
    Xty = X.T @ y
    A = XtX + rho * (D_aug.T @ D_aug) + 1e-6 * np.eye(d)
    try:
        A_inv = np.linalg.inv(A)
    except np.linalg.LinAlgError:  # pragma: no cover - guarded by the ridge term
        A_inv = np.linalg.pinv(A)

    b = np.zeros(d)
    z = np.zeros(D_aug.shape[0])
    u = np.zeros(D_aug.shape[0])
    for _ in range(n_iter):
        b = A_inv @ (Xty + rho * (D_aug.T @ (z - u)))
        Db = D_aug @ b
        z = _soft_threshold(Db + u, thresholds)
        u = u + Db - z
    return b


class LemnaExplainer:
    """Mixture regression with fused lasso, over a zero-masking neighborhood.

    Args:
        predict_fn: maps (n, d) to (n, n_classes) probabilities.
        n_samples: perturbed samples per explained instance.
        n_components: mixture components (K in the paper).
        lam_fused / lam_l1: fused and sparsity penalties.
        n_em_iter: EM iterations for the mixture.
        seed: base seed; each instance derives its own stream.
    """

    def __init__(
        self,
        predict_fn,
        n_samples: int = 500,
        n_components: int = 3,
        lam_fused: float = 0.1,
        lam_l1: float = 0.01,
        n_em_iter: int = 8,
        seed: int = 0,
    ) -> None:
        self.predict_fn = predict_fn
        self.n_samples = n_samples
        self.n_components = n_components
        self.lam_fused = lam_fused
        self.lam_l1 = lam_l1
        self.n_em_iter = n_em_iter
        self.seed = seed

    def _neighborhood(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The reference masking scheme: zero a random-sized random subset.

        Row 0 is the unperturbed instance, matching the reference code, which
        keeps the original sample in the fitted set.
        """
        d = x.shape[0]
        out = np.tile(x, (self.n_samples, 1))
        # [1, d-1], as the reference does: an all-zero row can never occur there,
        # and allowing one would depress measured validity by about 1/d of the
        # rows for reasons that have nothing to do with the method.
        sizes = rng.integers(1, max(d, 2), size=self.n_samples)
        # Vectorised: rank uniforms per row and mask the lowest `size` ranks,
        # which draws the same distinct-subset-without-replacement as a per-row
        # choice at a fraction of the cost.
        ranks = rng.random((self.n_samples, d)).argsort(axis=1)
        masked = ranks < sizes[:, None]
        masked[0] = False           # row 0 stays the unperturbed instance
        out[masked] = 0.0
        return out

    def instance_seed(self, x: np.ndarray) -> int:
        """Deterministic per-instance stream, so a neighborhood is reproducible.

        Exposed rather than inlined because the neighborhood and the fit must be
        able to derive the SAME stream when they are called separately, which the
        diagnostic and any parallel runner do.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        return int(self.seed + int(np.abs(x).sum() * 1e3) % 10_000)

    def explain_instance(self, x: np.ndarray, target: int, query_tap=None) -> np.ndarray:
        """Return a (d,) attribution vector for ``x`` and class ``target``."""
        x = np.asarray(x, dtype=np.float64).ravel()
        inst_seed = self.instance_seed(x)
        Z = self._neighborhood(x, np.random.default_rng(inst_seed))

        predict = query_tap if query_tap is not None else self.predict_fn
        y = np.asarray(predict(Z.astype(np.float32)))[:, target].astype(np.float64)

        return self._fit(Z, y, seed=inst_seed)

    def _fit(self, Z: np.ndarray, y: np.ndarray, seed: int | None = None) -> np.ndarray:
        """Fit the mixture to a given neighborhood and response.

        Separated from :meth:`explain_instance` so the neighborhood can be built
        once and the fit reused: the diagnostic re-fits the same instance on a
        modified neighborhood, and a parallel runner farms fits across instances
        after collecting responses in one batch.
        """
        rng = np.random.default_rng(self.seed if seed is None else seed)
        n = Z.shape[0]
        resp = rng.dirichlet(np.ones(self.n_components), size=n)
        betas = np.zeros((self.n_components, Z.shape[1]))
        sigmas = np.ones(self.n_components)
        pis = np.full(self.n_components, 1.0 / self.n_components)

        for _ in range(self.n_em_iter):
            for k in range(self.n_components):
                betas[k] = fused_lasso(
                    Z, y, lam_fused=self.lam_fused, lam_l1=self.lam_l1,
                    weights=resp[:, k],
                )
                r = y - Z @ betas[k]
                wk = resp[:, k].sum()
                sigmas[k] = np.sqrt(max((resp[:, k] * r**2).sum() / max(wk, 1e-9), 1e-12))
                pis[k] = wk / n
            logp = np.empty((n, self.n_components))
            for k in range(self.n_components):
                r = y - Z @ betas[k]
                logp[:, k] = (
                    np.log(max(pis[k], 1e-12))
                    - np.log(sigmas[k])
                    - 0.5 * (r / sigmas[k]) ** 2
                )
            logp -= logp.max(axis=1, keepdims=True)
            pmat = np.exp(logp)
            resp = pmat / np.maximum(pmat.sum(axis=1, keepdims=True), 1e-12)

        # The paper explains an instance with the component that best accounts for
        # it, which is the mixture's whole point: a single global surrogate would
        # average across a piecewise-linear boundary.
        k_star = int(np.argmax(resp[0]))
        return betas[k_star]
