"""Shared results-root resolver for the exp1-downstream / analysis scripts (P0.2).

Every exp1-downstream script hard-coded ``RESULTS = experiments/1/results``. A scored wave
run must instead read/write the clean attributions under ``experiments/1/results/leakage_safe``
without editing any script. Set ``PA_EXP1_RESULTS_ROOT`` (e.g.
``experiments/1/results/leakage_safe``) to redirect the whole run.

AIRTIGHT DEFAULT: when the env var is unset (or empty), each caller passes its own legacy
default so behavior is byte-identical to before — an unset env can never change where legacy
runs read or write. When the env var is set, it wins for every script, so a wave cannot
silently score legacy attributions from one script that was missed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ENV_VAR = "PA_EXP1_RESULTS_ROOT"
EXP3_ENV_VAR = "PA_EXP3_RESULTS_ROOT"


def results_root(default: str | Path = "experiments/1/results") -> Path:
    """Return the exp1 results root.

    ``PA_EXP1_RESULTS_ROOT`` overrides ``default`` when set to a non-empty value; otherwise
    the caller's legacy ``default`` is returned unchanged (preserving each script's original
    path representation).
    """
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env)
    return Path(default)


def exp3_results_root(default: str | Path = "experiments/3/results") -> Path:
    """Return the exp3 results root that matches the active exp1 campaign (F2).

    The RRA scripts read exp3 attributions / explain_indices / explain_labels. Those indices
    are split-specific: applied to a different-split bundle they are index-misaligned (they
    point into a different partition of X_test), which is silent garbage, not mere
    contamination. Route the read through the env so a leakage_safe wave reads the CLEAN exp3
    output instead of the legacy tree.

    Resolution (byte-identical to legacy when both env vars are unset):
      * ``PA_EXP3_RESULTS_ROOT`` set -> use it verbatim.
      * else ``PA_EXP1_RESULTS_ROOT`` set to a campaign subdir (leaf != "results", e.g.
        ``experiments/1/results/leakage_safe``) -> mirror that campaign leaf under ``default``
        (e.g. ``experiments/3/results/leakage_safe``), preserving ``default``'s path form.
      * else -> legacy ``default``.
    """
    env = os.environ.get(EXP3_ENV_VAR)
    if env:
        return Path(env)
    exp1 = os.environ.get(ENV_VAR)
    if exp1:
        leaf = Path(exp1).name
        if leaf and leaf != "results":
            return Path(default) / leaf
    return Path(default)


def assert_exp3_split_matches(exp3_root: str | Path, dataset: str, bundle_split_mode) -> None:
    """Raise unless the exp3 attribution source was generated under the bundle's split (F2).

    exp3 stamps its per-dataset models dir (``<exp3_root>/models/<dataset>/split_meta.json``)
    with the split it ran under. RRA reads explain_indices/labels + attributions from
    ``exp3_root``; a split mismatch means those indices reference a DIFFERENT partition of
    X_test than the bundle just loaded -> index misalignment. Fail loud so a premature RRA
    (before a clean leakage_safe exp3 exists) RAISES instead of writing misaligned rows as a
    clean scored number. ``bundle_split_mode`` = ``bundle.split_info.get("split_mode")``.
    """
    meta_path = Path(exp3_root) / "models" / dataset / "split_meta.json"
    if not meta_path.exists():
        raise ValueError(
            f"RRA requires a leakage_safe exp3 bundle, but the exp3 source at {exp3_root} "
            f"carries no split provenance ({meta_path} missing). Run exp3 under the matching "
            f"results root first (e.g. --output-dir experiments/3/results/leakage_safe, or set "
            f"PA_EXP3_RESULTS_ROOT) before running RRA."
        )
    recorded = json.loads(meta_path.read_text()).get("split_mode")
    if recorded != bundle_split_mode:
        raise ValueError(
            f"RRA split-brain: exp3 attributions at {exp3_root} were generated under split "
            f"'{recorded}' but the loaded bundle uses '{bundle_split_mode}'. exp3 "
            f"explain_indices are index-misaligned with a different-split X_test. Point at the "
            f"exp3 root matching this bundle (leakage_safe) or regenerate exp3."
        )
