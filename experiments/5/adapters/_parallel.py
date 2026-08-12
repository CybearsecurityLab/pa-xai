"""Run a per-instance baseline across cores without disturbing what is measured.

The masking baselines explain one flow at a time, and each explanation is an
independent fit, so the loop is embarrassingly parallel. Two things make a naive
``Parallel(explain_instance)`` wrong here, and both are why this helper exists:

* **The query tap is single-process mutable state.** It reservoir-samples every
  row a method feeds the model, and query validity is scored on what it captured.
  A worker process would fill its own copy and the parent's would stay empty.
* **Latency must stay honest.** The benchmark re-times each adapter serially in
  its own pass, so parallelising the scored pass cannot flatter the reported
  per-sample cost. It also must not change any number.

So the work is split by phase: neighborhoods are built and pushed through the tap
in the parent (which also batches the model calls into one large forward pass per
instance), and only the fits, which touch neither the tap nor the model, are
farmed out. The fits are deterministic given ``(Z, y, seed)``, so the result is
identical to the serial path.
"""

from __future__ import annotations

import os

import numpy as np


def _worker_count(n_items: int) -> int:
    """Workers to use, honouring the campaign's core budget."""
    env = os.environ.get("PA_LOKY_MAX_WORKERS")
    if env:
        try:
            budget = int(env)
        except ValueError:
            budget = 0
        if budget > 0:
            return max(1, min(budget, n_items))
    return max(1, min((os.cpu_count() or 4) - 2, n_items))


def explain_batch_parallel(explainer, X, targets, query_tap, min_serial_seconds: float = 10.0):
    """Explain every row of ``X``, fitting across processes.

    Args:
        explainer: object exposing ``instance_seed``, ``_neighborhood`` and
            ``_fit(Z, y, seed=...)``.
        X: (n, d) instances to explain.
        targets: (n,) class index per instance.
        query_tap: the harness tap, or None. Called in the PARENT only.
        min_serial_seconds: parallelise only when the estimated serial fit time
            exceeds this. Process start-up is fixed and the fits are not: a cheap
            fit farmed across workers is slower than doing it here (measured 0.2x
            on a 24-instance toy), while an expensive one gains most of the core
            count. The first fit is timed and used to decide, so the threshold
            adapts to the method and sample budget rather than guessing from the
            instance count.

    Returns:
        (n, d) attributions, identical to the serial path.
    """
    n, d = X.shape
    predict = query_tap if query_tap is not None else explainer.predict_fn

    # Phase 1 (parent): neighborhoods and responses, so the tap sees everything.
    prepared = []
    for i in range(n):
        x = np.asarray(X[i], dtype=np.float64).ravel()
        seed = explainer.instance_seed(x)
        Z = explainer._neighborhood(x, np.random.default_rng(seed))
        y = np.asarray(predict(Z.astype(np.float32)))[:, int(targets[i])].astype(np.float64)
        prepared.append((Z, y, seed))

    # Phase 2: the fits, which depend only on (Z, y, seed). Time the first one
    # here; it is work that has to happen either way, so measuring costs nothing.
    import time

    t0 = time.perf_counter()
    first = explainer._fit(prepared[0][0], prepared[0][1], seed=prepared[0][2])
    per_fit = time.perf_counter() - t0
    rest = prepared[1:]
    if not rest:
        return first[None, :]

    if per_fit * len(rest) < min_serial_seconds:
        return np.vstack([first] + [explainer._fit(Z, y, seed=s) for Z, y, s in rest])

    try:
        from joblib import Parallel, delayed
    except ImportError:  # pragma: no cover - joblib ships with the project
        return np.vstack([first] + [explainer._fit(Z, y, seed=s) for Z, y, s in rest])

    n_jobs = _worker_count(len(rest))
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(explainer._fit)(Z, y, seed=s) for Z, y, s in rest
    )
    return np.vstack([first] + list(results))
