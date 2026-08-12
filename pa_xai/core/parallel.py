"""Process-wide shared loky executor for all PA explainers.

kwargs must be byte-identical across every call site or loky shuts down the
singleton mid-flight; see docs/PA_LIME_LOKY_RACE_FIX_PLAN.md.

``joblib.externals.loky.get_reusable_executor`` returns a process-wide
singleton whose reuse check compares the requested kwargs (including the
``initializer`` function object, by identity) against the live executor's.
Any mismatch triggers ``shutdown(wait=True)`` of the singleton every other
thread is still holding, so a SHAP-tree call with no initializer racing three
LIME calls with an initializer would kill the LIME executors mid-flight
(``cannot schedule new futures after shutdown``).  Routing every caller
through :func:`get_pa_executor` — identical initializer, identical timeout,
constant ``max_workers`` — makes each ``get_reusable_executor`` call a pure
no-op reuse, so the shutdown path is unreachable.
"""

from __future__ import annotations

import os

_POOL_WIDTH: int | None = None  # frozen on first use; NEVER changes within a process
_LOKY_TIMEOUT = 300  # keep workers warm across checkpoint batches


def _pa_loky_worker_init() -> None:
    """loky worker initializer: harden import resolution.

    All objects un-pickled in PA workers resolve inside the installed
    ``pa_xai`` package, but callers (exp2/exp4 mains) prepend experiment dirs to
    ``sys.path``; evict any experiment-local modules a reused worker might have
    cached so a stale ``config``/``models`` can never shadow an import.

    Shared by BOTH PA-LIME and PA-SHAP so every ``get_reusable_executor`` call
    passes the SAME initializer object (loky compares it by identity).  Popping
    experiment-local names is harmless/idempotent for SHAP workers.
    """
    import sys
    for mod in ("config", "models", "data_loader", "explainers", "pa_explainers"):
        sys.modules.pop(mod, None)


def _pool_width() -> int:
    """Fixed loky pool width for this process.

    Resolution order: PA_LOKY_MAX_WORKERS env (explicit override) ->
    NCPUS/PBS_NCPUS -> sched_getaffinity, scaled by 0.9 (mirrors
    config.cpu_fraction default) to leave headroom for the parent's
    predict/checkpoint threads.  Cached forever: a constant width is what
    guarantees loky never resizes or recreates the singleton.
    """
    global _POOL_WIDTH
    if _POOL_WIDTH is None:
        env = os.environ.get("PA_LOKY_MAX_WORKERS")
        if env and env.isdigit() and int(env) > 0:
            _POOL_WIDTH = int(env)
        else:
            ncpus = os.environ.get("NCPUS") or os.environ.get("PBS_NCPUS")
            if ncpus and ncpus.isdigit():
                total = int(ncpus)
            else:
                try:
                    total = len(os.sched_getaffinity(0))
                except AttributeError:
                    total = os.cpu_count() or 1
            _POOL_WIDTH = max(1, int(total * 0.9))
    return _POOL_WIDTH


def get_pa_executor():
    """The ONE way PA explainers obtain the loky executor.

    Deliberately takes NO parameters: identical kwargs (incl. the same
    initializer function object) + constant max_workers make
    get_reusable_executor a pure no-op reuse, so the singleton is never
    shut down under a sibling thread's in-flight futures.
    """
    from joblib.externals.loky import get_reusable_executor
    return get_reusable_executor(
        max_workers=_pool_width(),
        timeout=_LOKY_TIMEOUT,
        initializer=_pa_loky_worker_init,
        initargs=(),
    )
