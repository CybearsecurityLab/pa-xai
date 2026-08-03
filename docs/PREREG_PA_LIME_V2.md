# Pre-registration — PA-LIME v2 (the d_eff kernel-width 2×2)

**Status: FROZEN.** This document is committed on its own so its git hash is the
pre-registration receipt. It freezes, *before any arm is run*, the full 2×2, the
metrics, and the decision rule. The commit of this file predates the runs; the
runs may not add, drop, or re-tune any arm. Source of record:
`docs/NDSS_NOVELTY_ANGLES.md` §3.4 and `docs/SCORED_WAVE_PLAN.md` (P0 item 3 /
P0.5).

## Mechanistic hypothesis (frozen before running)

On a UDP flow, ~62 of ~78 coordinates are protocol-pinned constants and
contribute nothing to neighborhood distances. LIME's default kernel width
`0.75·√d` calibrates to distance concentration in `d` dimensions; with only
`d_eff ≈ 16` varying dimensions the deployed width is too wide by
`√(d/d_eff) ≈ 2.2×`, flattening the proximity weights `π_i` toward uniform and
delocalizing the surrogate. This is a concrete, checkable mechanism for both the
conceded LIME RRA regression (0.333 → 0.167) and PA-LIME's low protocol-valid
faithfulness. The fix `σ = 0.75·√d_eff`, with **`d_eff = d − |I_P|` computed
per flow** (`I_P` = the protocol-impossible / pinned coordinate set from the
shared `impossible_indices_for` authority), is derived from the width formula's
own logic — **not** selected by scanning for RRA improvement.

The two arm components were each motivated *before* seeing RRA: the width from
the calibration argument above; the projection-only neighborhood from strategy
Angle 2's existing E3 isolation.

## The frozen 2×2

| Arm | Neighborhood | Kernel width |
|-----|--------------|--------------|
| **A** (deployed PA-LIME) | fuzzer (resampling) | `0.75√d` |
| **B** | projection-only | `0.75√d` |
| **C** | fuzzer (resampling) | `0.75√d_eff` |
| **D** | projection-only | `0.75√d_eff` |

- **Neighborhood — fuzzer**: the deployed conditioned-marginal-sampling cloud
  (`DomainConstraintFuzzer.generate`): protocol resampled from the training
  distribution, discrete features resampled per protocol group, continuous
  features Gaussian-perturbed, then per-group constraint enforcement. Mixed
  protocol.
- **Neighborhood — projection-only**: the same continuous Gaussian perturbation,
  but the protocol column and discrete features are **pinned** to the explained
  flow (no resampling); every row is projected back onto that single protocol's
  valid manifold `M_P` by the `ConstraintEnforcer`
  (`DomainConstraintFuzzer.generate_projection`).
- **Kernel width — `d`**: `kernel_width = 0.75·√d` (deployed default).
- **Kernel width — `d_eff`**: `kernel_width = 0.75·√(d − |I_P|)`, guarded so
  `d_eff ≥ 1`, `|I_P|` per flow.

Implementation: `pa_xai/lime/explainer.py` (`width_basis ∈ {"d","d_eff"}`,
`neighborhood ∈ {"fuzzer","projection"}` on `explain_instance` / `explain_batch`
/ `_fit_surrogate`) and `pa_xai/lime/fuzzer.py`
(`neighborhood_mode` + `generate_projection`). Arm selection is exposed by
`experiments/1/pa_lime_v2_runner.py` (`ARMS`, `--neighborhood`/`--width-basis`
/`--arm`). Arm A with the fuzzer neighborhood is bit-identical to deployed
PA-LIME (verified: `experiments/1/test_pa_lime_v2.py`, `np.array_equal`).

## Metrics (recorded for ALL four arms)

Same 346 LOIC-UDP flows, paired across arms (Wilcoxon signed-rank, bootstrap CIs):

1. **RRA@15** — rank-recovery accuracy at k = 15 (primary; std baseline = 0.333).
2. **Protocol-valid faithfulness** — local surrogate fidelity on the
   protocol-valid manifold.
3. **Jaccard stability** — top-k set stability across seeds.
4. **Impossible mass** — **must remain exactly 0** for every arm (guaranteed by
   the valid-subspace fit dropping `I_P` columns before the Ridge; the pinned
   set is `I_P` for both neighborhoods).
5. **EPV** — plus the 200-anchor overlap / EPV numbers **for the chosen arm
   only**.

## Decision rule (FROZEN NOW — verbatim from §3.4)

> If any arm ≥ std's 0.333 with non-overlapping CI, the paper recommends that arm
> for the analyst-facing use case and reports the full 2×2; if all arms regress,
> the paper states the regression is fundamental to constraining LIME's surrogate
> on mismatched flows and prints the 2×2 as evidence the obvious repairs fail.
> **No arms beyond these four.**

Both outcomes are reportable and were committed to before running. Any objective,
regularizer, arm, or width chosen *after* observing the results to reverse a null
is post-hoc method fitting and is forbidden by this pre-registration.
