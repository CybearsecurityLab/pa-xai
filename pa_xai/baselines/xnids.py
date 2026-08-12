"""xNIDS (Wei et al., USENIX Security 2023) for tabular NIDS flow features.

xNIDS explains a deep-learning NIDS by approximating its decision locally with a
*sparse group lasso*, over a neighborhood built from the historical inputs the
detector consumed.  Grouping the coefficients is what lets it respect the
dependency structure of NIDS inputs rather than treating features as free.

One scoping point has to be stated plainly, because it bounds what this
benchmark can say about the method. xNIDS is built for detectors whose input is a
*sequence* of historical records (its released code targets Kitsune and a
history-augmented KDD model), and its ``search_proper_input`` step walks backwards
through that history to find the shortest prefix that reproduces the current
score. The classifiers in this benchmark consume a single flow feature vector and
keep no history, so that step is a no-op and the method reduces to its
single-record case: weighted zero-restore sampling around the one available
record, followed by the same sparse-group-lasso fit. We therefore evaluate xNIDS
outside the sequential setting it was designed for, and report it as a
positioning reference rather than a like-for-like comparison.

The sampling scheme is reproduced from the released implementation
(``Scripts/explanation.py``): each perturbed row starts as zeros and a random
subset of features is restored from the source record, with the subset size set
by a distance weight. Like LEMNA, and unlike Gaussian LIME, this is a masking
scheme, which is what the query-validity measurement scores.

xNIDS receives feature groups but no protocol schema: the groups carry dependency
structure, not realizability.
"""

from __future__ import annotations

import numpy as np


class XnidsExplainer:
    """Weighted zero-restore sampling plus a sparse-group-lasso local model.

    Args:
        predict_fn: maps (n, d) to (n, n_classes) probabilities.
        group_index: per-feature group label, length d. Groups are what make the
            penalty a *group* lasso, so they carry the dependency structure the
            method is built around; labels need not be contiguous in feature
            order, because constraint families are not.
        n_samples: perturbed samples per explained instance.
        cross_validate: select ``lambda1`` and ``alpha`` per instance by 5-fold
            cross-validation over the reference's grids, then fit on a 70% split,
            as the released code does. This is the faithful setting and it
            dominates the method's cost (35 fits x 5 folds per instance), which is
            a property of the published pipeline rather than of this port. With it
            off, ``lam`` and ``alpha`` are used directly.
        lam: penalty weight as a FRACTION of the smallest penalty that zeroes
            every coefficient. The reference passes an absolute lambda tuned for
            its own feature and response scale; on min-max-scaled flow features
            with a probability response that same absolute value drives the fit
            to the all-zero solution, which would report as "no attribution
            anywhere" and, downstream, as a vacuous zero impossible mass. Scaling
            by the data-dependent maximum keeps the penalty at the intended
            strength on any scale.
        alpha: mixing between the group and the sparsity penalty.
        seed: base seed.
    """

    def __init__(
        self,
        predict_fn,
        group_index: np.ndarray,
        n_samples: int = 500,
        lam: float = 0.01,
        alpha: float = 0.5,
        cross_validate: bool = True,
        seed: int = 0,
    ) -> None:
        self.cross_validate = cross_validate
        self.predict_fn = predict_fn
        self.group_index = np.asarray(group_index)
        self.n_samples = n_samples
        self.lam = lam
        self.alpha = alpha
        self.seed = seed
        # Steps down the penalty path the last fit required; 0 means the
        # cross-validated penalty was usable as selected.
        self.last_stepdowns = 0

    def _neighborhood(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Zeros with a random restored subset, per the released sampler.

        With no history the distance is 1, giving weight 1/2 and a restored
        subset of about d/8, which is the single-record case of the reference
        implementation.
        """
        d = x.shape[0]
        weight = 1.0 / 2.0  # distance / (distance + 1) at distance 1
        n_selected = max(int(weight * d / 4.0), 1)
        # Vectorised: an argsort of uniforms picks n_selected distinct columns per
        # row without a Python loop. The reference does NOT include the
        # unperturbed record in the fitted set, so no row is exempted here.
        out = np.zeros((self.n_samples, d), dtype=np.float64)
        keep = rng.random((self.n_samples, d)).argsort(axis=1) < n_selected
        out[keep] = np.broadcast_to(x, (self.n_samples, d))[keep]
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
        """Fit the sparse group lasso to a given neighborhood and response.

        ``seed`` is accepted for signature symmetry with the other baselines; the
        sparse-group-lasso fit is deterministic given (Z, y).
        """
        del seed
        group_index = self.group_index

        # lambda_max: the smallest penalty at which the all-zero solution is
        # optimal. Anything at or above it returns no explanation at all.
        yc = y - y.mean()
        lam_max = float(np.max(np.abs(Z.T @ yc)) / max(len(y), 1))

        try:
            import asgl
        except ImportError as exc:  # pragma: no cover - dependency is pinned
            raise RuntimeError(f"xNIDS requires the asgl solver: {exc}") from exc

        def _fit_once(lam1, alpha, Xtr, ytr):
            m = asgl.Regressor(model="lm", penalization="sgl", lambda1=lam1,
                               alpha=alpha, fit_intercept=True)
            m.fit(X=Xtr, y=ytr, group_index=group_index)
            return m

        if self.cross_validate:
            # The reference's grid SHAPE, verbatim in log-spacing and point count
            # (lambda1 = 10 ** arange(-3, 1.01, 0.6), alpha = arange(0, 1, 0.2)),
            # selected by 5-fold cross-validation on the quantile error at
            # tau = 0.5, which for a mean model is the absolute error. asgl 2.2
            # removed the CV helper the reference calls, so the same protocol is
            # run directly against Regressor.
            #
            # The grid is anchored to lambda_max rather than used as absolute
            # values. The reference's absolute grid is tuned to its own feature
            # and response scale; on min-max features with a probability response
            # lambda_max can fall BELOW the grid's smallest point, in which case
            # every candidate zeroes the fit. Anchoring keeps the search at the
            # intended penalty strengths on any scale, which is how the standard
            # lasso path is parameterised.
            lam_grid = (lam_max * 10.0 ** np.arange(-3, 0.01, 0.6)).tolist()
            alpha_grid = np.arange(0, 1, 0.2).tolist()
            rng_cv = np.random.default_rng(42)
            folds = rng_cv.permutation(len(y)) % 5
            best, best_err = (self.lam * lam_max, self.alpha), np.inf
            for lam1 in lam_grid:
                for alpha in alpha_grid:
                    errs, degenerate = [], False
                    for f in range(5):
                        tr, te = folds != f, folds == f
                        if tr.sum() < 2 or te.sum() < 1:
                            continue
                        try:
                            m = _fit_once(lam1, alpha, Z[tr], y[tr])
                            # A candidate that explains nothing must not be
                            # selectable. On a near-constant response the
                            # all-zero model attains the LOWEST absolute error,
                            # so scoring alone would actively prefer it.
                            if not np.any(np.abs(np.asarray(m.coef_).ravel()) > 0):
                                degenerate = True
                                break
                            errs.append(float(np.mean(np.abs(y[te] - m.predict(Z[te])))))
                        except (ValueError, RuntimeError):
                            errs.append(np.inf)
                    if degenerate or not errs:
                        continue
                    if np.mean(errs) < best_err:
                        best_err, best = float(np.mean(errs)), (lam1, alpha)
            lam_abs, alpha_sel = best
        else:
            lam_abs = self.lam * lam_max if lam_max > 0 else self.lam
            alpha_sel = self.alpha

        # The reference fits the final model on a 70% split, not on all rows.
        n = len(y)
        perm = np.random.default_rng(1).permutation(n)
        train = perm[: max(int(0.7 * n), 2)]
        # Cross-validation scores on folds, but the final model is fitted on a
        # different 70% split, so a penalty that was non-degenerate during
        # selection can still zero out here. Step down the penalty path instead
        # of discarding the instance; this is a move along the same lasso path
        # the reference searches, not a change of estimator.
        # The step-down is FLOORED at a fixed fraction of lambda_max rather than
        # allowed to run to zero. Without a floor it would reach an effectively
        # unpenalised least-squares fit, which on a locally flat response returns
        # a dense fit of noise and reports it as an explanation. Refusing to
        # explain is the correct outcome there.
        lam_floor = lam_max * 1e-3
        coef = None
        for attempt in range(6):
            lam_try = max(lam_abs * (0.1 ** attempt), lam_floor)
            try:
                model = _fit_once(lam_try, alpha_sel, Z[train], y[train])
            except (ValueError, RuntimeError) as exc:
                raise RuntimeError(f"xNIDS sparse-group-lasso fit failed: {exc}") from exc
            candidate = np.asarray(model.coef_).ravel()
            if candidate.shape[0] != Z.shape[1]:
                raise RuntimeError(
                    f"asgl returned {candidate.shape[0]} coefficients for "
                    f"{Z.shape[1]} features; truncating would silently misalign them"
                )
            if np.any(np.abs(candidate) > 0):
                coef = candidate
                # How far down the path this instance needed to go. A run where
                # this is routinely non-zero is a run whose penalty selection is
                # not working, which the caller must be able to see rather than
                # infer from the attributions.
                self.last_stepdowns = attempt
                break
            if lam_try <= lam_floor:
                break

        if coef is None:
            # An all-zero fit is not an explanation. Downstream it would read as
            # zero mass on protocol-impossible features, which is the same number
            # a real guarantee produces and must never be confused with one.
            raise RuntimeError(
                f"xNIDS returned an all-zero fit at every penalty down to the "
                f"floor {lam_floor:.3g} (lambda_max={lam_max:.3g}): the response "
                "carries no recoverable local signal for this instance."
            )
        return coef
