"""Backend selection for the constraint hot path.

Two implementations of the same three kernels exist: the NumPy code in
``constraints.py`` / ``validity.py`` / ``lime/fuzzer.py``, and a compiled Rust
extension.  The NumPy implementation is the **reference**: the parity suite
compares the compiled backend against it on every shipped schema, and if the two
ever disagree the NumPy answer is right by definition.  It is therefore never
deleted, and it is what runs unless the compiled backend is explicitly selected.

Selection is via the ``PA_XAI_BACKEND`` environment variable:

* ``numpy`` (default) - the reference implementation.
* ``rust``            - the compiled extension; raises if it is not installed,
                        so a run that asks for it never silently gets something
                        else.
* ``auto``            - the compiled extension when importable, else NumPy.

Compiled objects are cached in module-level side tables rather than as
attributes on the objects they describe, because they are not picklable and the
deployed PA-LIME path ships its fuzzer to loky worker processes.  See the comment
above ``_COMPILED``.
"""

from __future__ import annotations

import os
import weakref

_VALID_BACKENDS = ("numpy", "rust", "auto")

# The compiled kernels parallelise over rows with rayon, whose global pool
# defaults to one thread per core.  PA-LIME already fans out across loky worker
# PROCESSES, so on a 64-core box with 56 workers the default would ask for
# 56 x 64 threads and spend its time in the scheduler.  Rayon reads this variable
# when it first builds the pool, so it has to be set before the first call.
#
# A single thread still beats NumPy comfortably (measured 0.91 ms against 2.5 ms
# for enforce), so capping costs almost nothing and avoids the oversubscription.
# An explicit RAYON_NUM_THREADS always wins.
if "RAYON_NUM_THREADS" not in os.environ and os.environ.get("PA_LOKY_MAX_WORKERS"):
    os.environ["RAYON_NUM_THREADS"] = "2"

try:  # pragma: no cover - presence depends on whether the wheel is installed
    import pa_xai_rs as _rs
except ImportError:
    _rs = None


class BackendUnavailableError(RuntimeError):
    """Raised when ``PA_XAI_BACKEND=rust`` but the extension is not importable."""


def rust_available() -> bool:
    """Whether the compiled extension is importable."""
    return _rs is not None


def backend_name() -> str:
    """Resolve the active backend name to either ``"numpy"`` or ``"rust"``.

    Raises:
        ValueError: if ``PA_XAI_BACKEND`` holds an unrecognised value.
        BackendUnavailableError: if ``rust`` was requested but is not installed.
    """
    requested = os.environ.get("PA_XAI_BACKEND", "numpy").strip().lower()
    if requested not in _VALID_BACKENDS:
        raise ValueError(
            f"PA_XAI_BACKEND must be one of {_VALID_BACKENDS!r}, got {requested!r}"
        )
    if requested == "rust":
        if _rs is None:
            raise BackendUnavailableError(
                "PA_XAI_BACKEND=rust but the pa_xai_rs extension is not installed. "
                "Build it with: uv run maturin build --release -m rust/pa_xai_rs/Cargo.toml"
            )
        return "rust"
    if requested == "auto":
        return "rust" if _rs is not None else "numpy"
    return "numpy"


def use_rust() -> bool:
    """Whether the compiled backend should handle this call."""
    return backend_name() == "rust"


def rust_module():
    """The compiled extension module.

    Raises:
        BackendUnavailableError: if it is not installed.
    """
    if _rs is None:
        raise BackendUnavailableError("the pa_xai_rs extension is not installed")
    return _rs


# Compiled objects live in module-level side tables, NEVER as attributes on the
# objects they belong to.  This is not a style preference: the compiled types are
# not picklable, and PA-LIME ships its fuzzer (schema included) to loky worker
# processes.  An attribute cache means the first parent-side call to any compiled
# kernel silently makes the fuzzer unpicklable, and cloudpickle then raises
# TypeError, which is not the failure the explainer's threading fallback catches.
# The result would be a crashed run rather than a slow one.
#
# Keyed by id() with a finalizer rather than a WeakKeyDictionary, because
# DatasetSchema is a dataclass with ``eq=True`` and therefore unhashable.  The
# finalizer drops the entry when the owner dies, so a recycled id cannot return
# another object's cached value.
_COMPILED: dict[int, object] = {}


def _cached(owner, build):
    key = id(owner)
    hit = _COMPILED.get(key)
    if hit is not None:
        return hit
    value = build()
    _COMPILED[key] = value
    try:
        weakref.finalize(owner, _COMPILED.pop, key, None)
    except TypeError:  # pragma: no cover - objects that cannot be weak-referenced
        _COMPILED.pop(key, None)
        return value
    return value


def compiled_schema(schema):
    """Compiled counterpart of ``schema``, built once and cached off to the side.

    The cache is keyed by the schema OBJECT rather than its name, because
    ``align_schema`` produces a distinct schema per bundle column layout and two
    alignments of the same named schema are not interchangeable.
    """
    return _cached(schema, lambda: rust_module().Schema.from_dict(schema.index_dict()))


def sampling_tables(fuzzer, build):
    """Compiled sampling pools for ``fuzzer``, built once and cached off to the side.

    ``build`` is a zero-argument callable returning the tables.  Same rationale as
    :func:`compiled_schema`: these must not become fuzzer attributes or the fuzzer
    stops being picklable and the loky path dies.
    """
    return _cached(fuzzer, build)


def invalidate(owner) -> None:
    """Drop any compiled object cached for ``owner``.

    Call when the underlying data changes (a refitted fuzzer, a re-aligned
    schema), so nothing keeps sampling from stale pools.
    """
    _COMPILED.pop(id(owner), None)
